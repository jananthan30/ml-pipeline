"""Which study decides about a call, over a grid of folder layouts and commands with known answers.

Run:  python3 -m unittest tests/test_study_resolution.py
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hooks"))
import guard_training as hook  # noqa: E402

FIT = "clf.fit(X_train, y_train)"
# Each command with the folders whose code it trains with. "." is the session folder.
COMMANDS = [
    (f"python -c '{FIT}'", ["."]),
    ("python train.py", ["."]),
    ("python train.py --baseline {b}/ml_pipeline/metrics.json", ["."]),
    ("cp {b}/ml_pipeline/guard.py . && python train.py", ["."]),
    ("cat {b}/ml_pipeline/PIPELINE.md; python train.py", ["."]),
    (f"(cd {{b}} && ls) && python -c '{FIT}'", ["."]),
    (f"cd {{b}} && ls && cd - && python -c '{FIT}'", ["."]),
    ("source {b}/env.sh && python train.py", ["."]),
    ("cd {a} && python train.py", ["a"]),
    (f"mkdir -p x; cd {{a}} && python -c '{FIT}'", ["a"]),
    ("python {a}/train.py", ["a"]),
    ("python {a}/train.py --baseline {b}/ml_pipeline/metrics.json", ["a"]),
    ("cd {a} && python train.py --baseline ../{b}/ml_pipeline/metrics.json", ["a"]),
    ("python {a}/ml_pipeline/03_model.py", ["a"]),
    ("bash {a}/go.sh", ["a"]),
    ("python {b}/plot.py && python {a}/train.py", ["a"]),
    ("python {a}/train.py && python {b}/train.py", ["a", "b"]),
    ("cd {a} && python train.py && cd ../{b} && python train.py", ["a", "b"]),
    (f"cd {{a}} && python -c '{FIT}' && cd .. && python {{b}}/train.py", ["a", "b"]),
    (f"echo '{FIT}' > {{a}}/new.py && python train.py", ["."]),
]


class Resolution(unittest.TestCase):
    """approved[x] is None when folder x holds no study, else whether its Gate B is approved."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for name in (".", "a", "b"):
            folder = self.root / name
            folder.mkdir(exist_ok=True)
            (folder / "train.py").write_text(FIT)
            (folder / "plot.py").write_text("print(1)")
            (folder / "env.sh").write_text("export A=1\n")
            (folder / "go.sh").write_text(f"python {folder}/train.py\n")

    def arrange(self, approved):
        for name, state in approved.items():
            study = self.root / name / "ml_pipeline"
            if state is None:
                continue
            study.mkdir()
            gates = {"A": {}, "B": {}} if state else {"A": {}}
            (study / "PIPELINE.md").write_text("".join(f"- Gate {g}: approved 2027-01-01\n" for g in gates))
            (study / ".approvals.json").write_text(json.dumps({"version": 1, "gates": gates, "overrides": {}}))
            (study / "03_model.py").write_text(FIT)
        hook.studies_below.cache_clear()

    def clear(self):
        for name in (".", "a", "b"):
            study = self.root / name / "ml_pipeline"
            if study.is_dir():
                for file in study.iterdir():
                    file.unlink()
                study.rmdir()

    def decide(self, command):
        out, payload = io.StringIO(), json.dumps({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(self.root)})
        with mock.patch.dict(os.environ), mock.patch.object(sys, "stdin", io.StringIO(payload)), contextlib.redirect_stdout(out):
            for name in ("ML_PIPELINE_ENFORCE", "ML_PIPELINE_FILE", "ML_PIPELINE_REQUIRE_USER_APPROVAL"):
                os.environ.pop(name, None)
            hook.main()
        return "deny" if json.loads(out.getvalue()).get("hookSpecificOutput") else "allow"

    def expected(self, approved, places):
        """Allowed when every folder that trains is covered by an approved study."""
        for place in places:
            own = approved["." if place == "." else place]
            state = own if own is not None else approved["."]
            if state is None and place == ".":  # above its studies, the session needs all of them approved
                below = [approved[x] for x in "ab" if approved[x] is not None]
                state = bool(below) and all(below)
            if not state:
                return "deny"
        return "allow"

    def test_grid(self):
        checked = 0
        for states in itertools.product((None, False, True), repeat=3):
            approved = dict(zip((".", "a", "b"), states))
            if all(state is None for state in states):
                continue  # a project that never opted in
            self.arrange(approved)
            for template, places in COMMANDS:
                command = template.format(a="a", b="b")
                if "ml_pipeline/03" in command and approved["a"] is None:
                    continue
                # From above, a script outside every study belongs to the session, which its studies cover.
                known = ["." if approved[p] is None and approved["."] is None and f"cd {p}" not in command and f"cd ../{p}" not in command
                         else p for p in places]
                with self.subTest(approved=approved, command=command):
                    self.assertEqual(self.decide(command), self.expected(approved, known))
                checked += 1
            self.clear()
        self.assertGreater(checked, 450)


if __name__ == "__main__":
    unittest.main()
