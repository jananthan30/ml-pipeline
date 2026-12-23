"""Offline controller rehearsals. The responses and score receipts are fixtures, not ML results."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import mlpipeline_agent as agent
import mlpipeline_codex as codex


def idea(target):
    return dict(hypothesis="Entity overlap may inflate scores", evidence="Recurring IDs in profile",
                check="Count shared group IDs", target_step=target)


def review(decision="PASS", target=None):
    return dict(decision=decision, reason="Inspected the synthetic fixture", insight=idea(target) if target else None)


class Scripted:
    """Write the same artifact types as an actor without reading data or running a model."""
    def __init__(self):
        self.steps = []
        self.reviews = {}
        self.values = iter([0.6, 0.55, 0.65, 0.7])
        self.test_calls = 0

    def __call__(self, project, role, context, timeout):
        root = project / "ml_pipeline"
        step = context["step"]
        if role == "reviewer":
            replies = self.reviews.get(step, [])
            return replies.pop(0) if replies else review()
        self.steps.append(step)
        ledger = root / "PIPELINE.md"

        def write(name, data):
            (root / name).write_text(json.dumps(data))

        def log(line):
            with ledger.open("a") as stream:
                stream.write(line + "\n")

        def fig(num, suffix):
            name = f"{num:02d}_{suffix}.png"
            (root / "figures").mkdir(exist_ok=True)
            (root / "figures" / name).write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 1100)
            log(f"- Figure {name}: Fixture.")

        if step in agent.GATES:
            (root / agent.checks.NOTEBOOKS[step]).write_text("import marimo\napp = marimo.App()\n")
        if step == 1:
            write("data_profile.json", dict(shape=dict(n_rows=30), target=dict(name="y"), time_col=None,
                                            group_col="id", traits=dict(has_datetime=False, imbalanced=False),
                                            leakage_suspects=[dict(column="label_copy")]))
        if step == 2:
            fig(1, "a")
            fig(2, "b")
            fig(2, "c")
        if step == 3:
            write("contract.json", dict(target="y", unit="entity", horizon="one day",
                                        available_information="past only", metric="auc", direction="max",
                                        time_col=None, group_col="id", leakage_resolutions={"label_copy": "excluded"}))
        if step == 4:
            fig(4, "d")
        if step == 6:
            write(agent.GUARD, dict(n_train=20, n_val=5, n_test=5, target="y", group_col="id",
                                    time_col=None, train_fingerprint="train", val_fingerprint="val",
                                    test_fingerprint="test", test_touches=0))
        if step == 8:
            if context.get("selection") == "uncertainty":
                write("selection.json", dict(scheme="group", train_order="ordered",
                      train_fingerprint="train", val_fingerprint="val", shift={"x": .1},
                      blocks=[i % 3 for i in range(20)]))
            log("Model rationale:\n- traits: small\n- baseline: dummy and simple\n- candidates: trees\n"
                "- ruled out: large nets\n- metric: auc")
        if step == 9:
            write("baseline.json", dict(split="validation", metric="auc", dummy=0.5, simple=0.53))
        if step == 12:
            fig(12, "e")
            value = next(self.values)
            record = dict(split="validation", metric="auc", score=value, description="fixture")
            if context.get("selection") == "uncertainty":
                record.update(fold_scores=[value]*3, selection_hash=agent.digest(root/"selection.json"))
            write("validation.json", record)
            (root / "candidate.bin").write_text(f"fixture {value}")
        if step == 13:
            fig(13, "f")
            (root / "errors.md").write_text("Validation review")
        if step == 14:
            self.test_calls += 1
            state = agent.read(root, agent.GUARD)
            write(agent.GUARD, dict(state, test_touches=1))
            write(agent.RECEIPT, dict(test_fingerprint="test", metric="auc", score=0.4))
            log("- Step 14 final test: auc=0.4")
        if step == 16:
            (root / "monitoring.md").write_text("Monitoring fixture")
        return dict(status="DONE", summary="Fixture completed", evidence="PIPELINE.md",
                    insight=idea(6) if step == 1 else None,
                    resolutions=[dict(id=item["id"], outcome="rejected", evidence="zero shared IDs")
                                 for item in context["due_insights"]])


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "ml_pipeline"
        self.fake = Scripted()

    def drive(self, run, backend=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return agent.drive(self.root, run, backend or self.fake)

    def test_insight_from_any_stage_and_future_study(self):
        self.fake.reviews = {1: [review(target=6)], 16: [review(target=4)]}
        run = self.drive(agent.start(self.root, "Fixture", "autonomous"))
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(run["calls"], 32)
        self.assertEqual(list(run["gates"]), list("ABCD"))
        self.assertEqual(run["insights"][0]["resolved_at"], 6)
        self.assertEqual(run["insights"][1]["status"], "future")
        self.assertEqual(self.fake.steps, list(range(1, 17)))
        self.assertIn("zero shared IDs", (self.root / "REPORT.md").read_text())
        self.assertEqual(self.fake.test_calls, 1)

    def test_rewind_from_error_analysis_invalidates_gates(self):
        self.fake.reviews = {13: [review("REVISE", 6)]}
        run = self.drive(agent.start(self.root, "Fixture", "autonomous"))
        self.assertEqual(run["status"], "complete", run["reason"])
        rewind = next(e for e in run["history"] if e["kind"] == "rewind")
        self.assertEqual(rewind["invalidated"], ["B", "C"])
        self.assertEqual(self.fake.steps, list(range(1, 14)) + list(range(6, 17)))
        self.assertEqual(run["best"]["score"], 0.55)  # scores before the new split are ineligible
        self.assertEqual(self.fake.test_calls, 1)

    def test_plateau_retains_best_and_rejects_post_test_rewind(self):
        self.fake.reviews = {12: [review("EXPERIMENT", 10)] * 2, 15: [review("REVISE", 6)]}
        run = self.drive(agent.start(self.root, "Fixture", "autonomous", patience=1))
        self.assertEqual(run["status"], "blocked")
        self.assertIn("after freeze", run["reason"])
        self.assertEqual(run["best"]["score"], 0.6)
        self.assertEqual(len(run["experiments"]), 2)
        self.assertEqual((self.root / run["best"]["path"]).read_text(), "fixture 0.6")
        self.assertEqual(self.fake.test_calls, 1)

    def test_supervised_resume_and_modified_artifacts(self):
        run = self.drive(agent.start(self.root, "Fixture", "supervised"))
        self.assertEqual(run["status"], "waiting")
        with self.assertRaises(ValueError):
            agent.resume(self.root, run, approval="B")
        agent.resume(self.root, run, approval="A")
        run = self.drive(agent.read(self.root, agent.WORKFLOW))
        self.assertEqual(run["step"], 8)
        (self.root / "01_eda.py").write_text("mutated")
        with self.assertRaisesRegex(ValueError, "Gate A evidence changed"):
            agent.resume(self.root, run, approval="B")

    def test_supervised_requires_all_four(self):
        run = agent.start(self.root, "Fixture", "supervised")
        for gate in "ABCD":
            self.drive(run)
            self.assertEqual(run["status"], "waiting", run["reason"])
            agent.resume(self.root, run, approval=gate)
        self.assertEqual(run["status"], "complete")
        self.assertEqual(self.fake.test_calls, 1)

    def test_broken_review_and_invalid_idea_fail_closed(self):
        self.fake.reviews = {1: [dict(decision="PASS", reason="ok", insight={})]}
        run = self.drive(agent.start(self.root, "Fixture", "autonomous"))
        self.assertEqual(run["status"], "blocked")
        self.assertEqual(run["gates"], {})
        self.assertEqual(self.fake.steps, [1])

    def test_bad_contract_bounded_repair_never_advances(self):
        def bad(project, role, payload, timeout):
            reply = self.fake(project, role, payload, timeout)
            if role == "scientist" and payload["step"] == 3:
                path = self.root / "contract.json"
                data = json.loads(path.read_text())
                data["leakage_resolutions"] = {}
                path.write_text(json.dumps(data))
            return reply
        run = self.drive(agent.start(self.root, "Fixture", "autonomous"), bad)
        self.assertEqual(run["status"], "blocked")
        self.assertIn("unresolved leakage suspect", run["reason"])
        self.assertEqual(self.fake.steps.count(3), 4)
        self.assertEqual(run["gates"], {})

    def test_interrupted_final_step_never_retries_scoring(self):
        def failed(project, role, payload, timeout):
            result = self.fake(project, role, payload, timeout)
            if role == "scientist" and payload["step"] == 14:
                raise TimeoutError("interrupted after write")
            return result
        run = self.drive(agent.start(self.root, "Fixture", "autonomous"), failed)
        self.assertEqual(run["status"], "blocked")
        agent.resume(self.root, run, feedback="review interruption")
        self.drive(run)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(self.fake.test_calls, 1)

    def test_incomplete_reservation_is_never_retried(self):
        def interrupted(project, role, payload, timeout):
            result = self.fake(project, role, payload, timeout)
            if role == "scientist" and payload["step"] == 14:
                (self.root / agent.RECEIPT).write_text('{"test_fingerprint": "test"}')
                raise TimeoutError("interrupted before scoring")
            return result
        run = self.drive(agent.start(self.root, "Fixture", "autonomous"), interrupted)
        agent.resume(self.root, run, feedback="review interruption")
        self.drive(run)
        self.assertEqual(run["status"], "blocked")
        self.assertIn("incomplete final test receipt", run["reason"])
        self.assertEqual(self.fake.test_calls, 1)

    def test_budget_persists_and_start_cannot_overwrite(self):
        run = self.drive(agent.start(self.root, "Fixture", "autonomous", max_calls=2))
        self.assertEqual(run["status"], "blocked")
        self.assertEqual(run["calls"], 2)
        with self.assertRaises(ValueError):
            agent.start(self.root, "Other study", "autonomous")

    def test_codex_transport_with_local_executable(self):
        command = self.root.parent / "codex"
        # An interpreter path containing spaces can bypass this stub and invoke the real CLI.
        command.write_text("""#!/usr/bin/env python3
import json, sys, pathlib
args = sys.argv
prompt = sys.stdin.read()
schema = json.loads(pathlib.Path(args[args.index('--output-schema')+1]).read_text())
mode = args[args.index('--sandbox')+1]
assert '--ephemeral' in args and 'Do not deploy' not in args
assert 'test topic' in prompt
assert ('status' in schema['required']) == (mode == 'workspace-write')
if 'winner' in schema['required'] or 'target_step' in schema['required']:
    assert pathlib.Path.cwd().resolve() != pathlib.Path(__file__).resolve().parent
pathlib.Path(args[args.index('--output-last-message')+1]).write_text(json.dumps(dict(mode=mode)))
""")
        command.chmod(0o755)
        with patch.dict(os.environ, PATH=str(self.root.parent) + os.pathsep + os.environ["PATH"]):
            for role, mode in (("scientist", "workspace-write"), ("reviewer", "read-only"), ("planner", "read-only"),
                               ("challenger", "read-only"), ("judge", "read-only")):
                result = codex.invoke(self.root.parent, role, {"objective": "test topic"}, 10)
                self.assertEqual(result, dict(mode=mode))
