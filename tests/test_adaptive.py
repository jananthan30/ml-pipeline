"""Controller-level checks for preallocated trials, reference fits and objective review."""
import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from test_agent import Scripted, agent
import mlpipeline_adaptive as adaptive
import mlpipeline_memory as memory


def slots(codes=("B0", "K1", "P1")):
    return {name: adaptive.proposal(c, "Compare errors", "MAE")
            for name, c in zip(agent.SLOTS, codes)}


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "ml_pipeline"
        self.archive = self.root.parent / "records.sqlite"
        self.fake = Scripted()

    def test_reserve_only_a_missing_supported_family(self):
        prior = dict(priors={"boost": dict(forest=dict(count=4, relative_loss=-.12))})
        plan = slots()
        result = adaptive.allocate(plan, prior)
        self.assertEqual(result["alternative"]["action"], "F1")
        self.assertEqual(plan["alternative"]["action"], "P1")
        self.assertEqual(adaptive.allocate(result, prior), result)
        prior["priors"]["boost"]["forest"]["relative_loss"] = .1
        self.assertEqual(adaptive.allocate(plan, prior), plan)
        self.assertEqual(adaptive.allocate(plan, {"priors": {}}), plan)
        with self.assertRaises(ValueError):
            adaptive.allocate(slots(("B1", "K1", "F2")), prior)

    def test_errors_trigger_distinct_unused_experiments(self):
        trials = [dict(recipe=c, score=1., training_mae=.8, low_bias=.1, high_bias=-1.1)
                  for c in ("B0", "K2", "F1")]
        self.assertEqual(adaptive.correction(trials, "upper")["action"], "F3")
        self.assertEqual(adaptive.correction(trials, "lower")["action"], "B2")
        trials[0]["training_mae"] = .59
        self.assertEqual(adaptive.correction(trials, "both")["action"], "P2")
        trials[0]["low_bias"] = float("nan")
        with self.assertRaises(ValueError):
            adaptive.correction(trials, "lower")

    def test_metric_and_budget_requirements(self):
        for kw in (dict(experiments=3), dict(experiments=4, challenger=True)):
            with self.assertRaises(ValueError):
                self.start(**kw)
        run = self.start(experiments=4)
        self.drive(run, self.fake)
        self.assertIn("minimized MAE", run["reason"])
        self.assertEqual(self.fake.test_calls, 0)
        self.assertFalse(self.archive.exists())

    def start(self, **kw):
        return agent.start(self.root, "fixture", "autonomous", strategy="adaptive",
                           memory_path=self.archive, dataset_id="new", **kw)

    def drive(self, run, backend):
        with contextlib.redirect_stdout(io.StringIO()):
            agent.drive(self.root, run, backend)

    def backend(self, project, role, payload, timeout):
        if role == "auditor":
            self.assertEqual(list(payload), ["contract"])
            return dict(risk="Large misses", diagnostic="Check upper quartile", focus="upper")
        if role == "planner":
            self.assertIsNone(payload["transfer"])
            return slots()
        step = payload["step"]
        if role == "reviewer" and step == 3:
            self.assertEqual(payload["objective_review"]["focus"], "upper")
        result = self.fake(project, role, payload, timeout)
        paths = {3: "contract.json", 9: "baseline.json", 12: "validation.json", 14: agent.RECEIPT}
        if role != "scientist" or step not in paths:
            return result
        item = dict(agent.read(self.root, paths[step]), metric="mae")
        if step == 3:
            item.update(direction="min", feature_count=6)
        if step == 9:
            item.update(simple=.4, dummy=.7)
            for name in adaptive.BASELINES:
                (self.root / (name + ".bin")).write_text(name)
            if payload["selection"] == "uncertainty":
                item.update(fold_scores={"simple": [.4]*3, "dummy": [.7]*3},
                            selection_hash=agent.digest(self.root / "selection.json"))
        if step == 12:
            req = payload["search"]["required"]
            item.update(family=req["family"], recipe=req["action"],
                        training_mae=.5, low_bias=.1, high_bias=-1.)
        (self.root / paths[step]).write_text(json.dumps(item))
        return result

    def test_managed_run_records_a_baseline_winner_and_audit(self):
        run = self.start(experiments=4, selection="uncertainty", patience=1)
        self.drive(run, self.backend)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(set(run["gates"]), set("ABCD"))
        self.assertEqual(len(run["prior"]), 16)
        self.assertEqual(self.fake.test_calls, 1)
        self.assertEqual([r["recipe"] for r in run["experiments"]], ["B0", "K1", "F1", "F3"])
        self.assertEqual(run["best"]["path"], "simple.bin")
        self.assertIn("simple.bin", run["frozen"]["files"])
        with contextlib.closing(sqlite3.connect(self.archive)) as db:
            saved = json.loads(db.execute("SELECT payload FROM studies").fetchone()[0])
        self.assertEqual(saved["selected_recipe"], "simple")
        self.assertEqual(saved["objective_review"]["focus"], "upper")
        self.assertEqual(saved["version"], "0.9.0")
        self.assertIn("Targeted experiment", (self.root/"REPORT.md").read_text())

    def test_changed_reference_is_blocked_before_scoring(self):
        def backend(project, role, payload, timeout):
            result = self.backend(project, role, payload, timeout)
            if role == "scientist" and payload["step"] == 10:
                (self.root / "dummy.bin").write_text("changed")
            return result
        run = self.start(experiments=4)
        self.drive(run, backend)
        self.assertIn("baseline evidence changed", run["reason"])
        self.assertEqual(self.fake.test_calls, 0)
        self.assertFalse(self.archive.exists())

    def test_invalid_recipe_and_rewind(self):
        def backend(project, role, payload, timeout):
            result = self.backend(project, role, payload, timeout)
            if role == "scientist" and payload["step"] == 12:
                d = agent.read(self.root, "validation.json")
                (self.root / "validation.json").write_text(json.dumps(dict(d, recipe="B1")))
            return result
        run = self.start(experiments=4)
        self.drive(run, backend)
        self.assertIn("incorrect adaptive recipe", run["reason"])
        self.assertFalse(run["experiments"])
        agent.rewind(run, 3, "change horizon")
        self.assertFalse({"audit", "references", "initial_plan", "plan", "meta"} & run.keys())
