"""Which study decides about a call.

Two checks: a grid of folder layouts and commands with known answers, and random commands whose answer comes
from bash itself, run with a stand-in for python that logs where it was started.

Run:  python3 -m unittest tests/test_study_resolution.py
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import random
import shutil
import subprocess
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
    (f"pushd {{b}} && ls && popd && python -c '{FIT}'", ["."]),
    ("pushd {b} && ls && popd && python train.py", ["."]),
    ("pushd {a} && python train.py && popd", ["a"]),
    ("source .venv/bin/activate && cd {a} && python train.py", ["a"]),
    (f"source .venv/bin/activate && cd {{a}} && python -c '{FIT}'", ["a"]),
    (f"conda activate ml && cd {{a}} && python - <<'EOF'\n{FIT}\nEOF", ["a"]),
    ("uv pip install shap && cd {a} && python train.py", ["a"]),
    ("SEED=1 nohup python {a}/train.py > log.txt 2>&1 &", ["a"]),
    ("bash -c 'cd {a} && python train.py'", ["a"]),
    ("bash -c 'cd {b} && ls' && python train.py", ["."]),
    ("cd {b} | cat; python train.py", ["."]),
]
SHELL = shutil.which("bash")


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

    def arrange(self, approved, code=FIT, needs="B"):
        for name, state in approved.items():
            study = self.root / name / "ml_pipeline"
            if state is None:
                continue
            study.mkdir()
            gates = {g: {} for g in "ABC"[: "ABC".index(needs) + bool(state)]}
            (study / "PIPELINE.md").write_text("".join(f"- Gate {g}: approved 2027-01-01\n" for g in gates))
            (study / ".approvals.json").write_text(json.dumps({"version": 1, "gates": gates, "overrides": {}}))
            (study / "03_model.py").write_text(code)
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
            hook.studies_below.cache_clear()
            approved = dict(zip((".", "a", "b"), states))
            if all(state is None for state in states):
                continue  # a project that never opted in
            self.arrange(approved)
            for template, places in COMMANDS:
                command = template.format(a="a", b="b")
                if "ml_pipeline/03" in command and approved["a"] is None:
                    continue
                # From above, a script outside every study belongs to the session, which its studies cover.
                entered = [p for p in places if any(f"{move} {p}" in command for move in ("cd", "cd ..", "pushd")) or f"cd ../{p}" in command]
                known = ["." if approved[p] is None and approved["."] is None and p not in entered else p for p in places]
                with self.subTest(approved=approved, command=command):
                    self.assertEqual(self.decide(command), self.expected(approved, known))
                checked += 1
            self.clear()
        self.assertGreater(checked, 700)

    def random_command(self, rng, depth=2):
        """Shell text built from steps that succeed in every layout folder."""
        steps = []
        for _ in range(rng.randint(1, 5)):
            place = str(self.root / rng.choice((".", "a", "b")))
            choices = [f"cd {place}", f"pushd {place}", "popd", "cd -", "ls", "true", "source env.sh", f"source {place}/env.sh", "python train.py",
                       "python train.py", f"python {place}/train.py", f"python -c '{FIT}'", f"X=1 python -c '{FIT}'", f"ls {place}/train.py",
                       f"python plot.py --data {place}/train.csv", "cat train.py | wc -l", f"cd {place} | cat", "cp train.py copy.txt",
                       f"python - <<'EOF'\n{FIT}\nEOF\n"]
            if depth:
                inner = self.random_command(rng, depth - 1)
                choices += [f"( {inner}\n)"] * 2  # with a space, since (( starts arithmetic
                if "'" not in inner:
                    choices += [f"bash -c '{inner}'"] * 2
            steps.append(rng.choice(choices))
        text = steps[0]
        for step in steps[1:]:
            text += ("" if text.endswith("\n") else rng.choice((" ; ", "\n", " ; "))) + step
        return text

    def trained_by_bash(self, command):
        """(folder whose code trains, folder it was started in) for each training run of the real shell."""
        log = self.root / "log.jsonl"
        log.write_text("")
        env = {"PATH": f"{self.root / 'bin'}:/usr/bin:/bin", "LOG": str(log), "HOME": str(self.root)}
        subprocess.run([SHELL, "-c", command], cwd=self.root, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=False)
        places = set()
        for line in log.read_text().splitlines():
            folder, first = line.split("|")[:2]
            started = Path(folder).resolve()
            if first in ("-c", "-"):
                places.add((started, started))
            elif first.endswith("train.py"):
                places.add(((started / first).resolve().parent, started))
        return places

    @unittest.skipUnless(SHELL, "needs bash")
    def test_random_commands_agree_with_bash(self):
        (self.root / "bin").mkdir()
        stand_in = self.root / "bin" / "python"
        stand_in.write_text('#!/bin/sh\necho "$PWD|$1" >> "$LOG"\n')
        stand_in.chmod(0o755)
        rng, trained = random.Random(int(os.environ.get("SEED", 20261228))), 0
        layouts = [dict(zip((".", "a", "b"), s)) for s in itertools.product((None, False, True), repeat=3) if any(x is not None for x in s)]
        for i in range(int(os.environ.get("RANDOM_COMMANDS", 260))):
            approved, command = rng.choice(layouts), self.random_command(rng)
            self.arrange(approved)
            names = {self.root: ".", self.root / "a": "a", self.root / "b": "b"}
            places = self.trained_by_bash(command)
            trained += bool(places)
            want = "allow"
            for place, started in places:
                covered = next((approved[names[x]] for x in (place, self.root, started) if approved[names[x]] is not None), None)
                if covered is None:  # only a session above its studies is covered by them
                    covered = started == self.root and all(approved[x] for x in "ab" if approved[x] is not None)
                want = want if covered else "deny"
            with self.subTest(i=i, approved=approved, command=command):
                self.assertEqual(self.decide(command), want)
            self.clear()
        self.assertGreater(trained, 120)


if __name__ == "__main__":
    unittest.main()
