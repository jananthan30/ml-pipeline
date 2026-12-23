"""Regression tests for score direction, leakage boundaries, resume and blind alternatives."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from test_agent import Scripted, agent, idea, review
from mlpipeline_selection import rank, verify_plan


class Selection(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name) / "ml_pipeline"
        self.fake = Scripted()

    def execute(self, backend=None, **options):
        run = agent.start(self.root, "Test", "autonomous", **options)
        with contextlib.redirect_stdout(io.StringIO()):
            return agent.drive(self.root, run, backend or self.fake)

    def test_direction_penalty_and_shift_threshold(self):
        for direction, sign in (("min", 1), ("max", -1)):
            r = rank(1., [0., 1., 2.], direction, 1.)
            self.assertAlmostEqual(r["selection_score"], 1 + sign*.125/3**.5)
            self.assertEqual(r["validation_weight"], .5)
            r = rank(2., [1., 1., 1.], direction, 1.0001)
            self.assertEqual(r["selection_score"], 1.75)

    def test_fold_evidence_is_mandatory_and_finite(self):
        for folds in [None, [], [1., 2.], [1, False, 2], [1, 2, float("inf")]]:
            with self.assertRaises(ValueError):
                rank(.9, folds, "max", .5)

    def test_lower_raw_score_can_win_and_be_frozen(self):
        self.fake.reviews[12] = [review("EXPERIMENT", 10), review()]
        def backend(project, role, data, timeout):
            work = self.fake(project, role, data, timeout)
            if role == "scientist" and data["step"] == 12:
                result = agent.read(self.root, "validation.json")
                result["fold_scores"] = [.8]*3 if data["experiments"] else [.2]*3
                (self.root/"validation.json").write_text(json.dumps(result))
            return work
        run = self.execute(backend, selection="uncertainty")
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(run["best"]["score"], .55)
        self.assertAlmostEqual(run["best"]["selection_score"], .675)
        self.assertIn("retained/2.bin", run["frozen"]["files"])
        self.assertEqual(self.fake.test_calls, 1)

    def test_validation_only_and_pre_upgrade_state(self):
        run = self.execute(selection="validation")
        self.assertEqual(run["status"], "complete")
        self.assertFalse((self.root/"selection.json").exists())
        run.pop("selection")
        run.pop("challenger")
        self.assertEqual(agent.context(run)["selection"], "validation")
        self.assertFalse(agent.context(run)["challenger"])

    def test_wrong_fold_receipt_is_rejected_before_scoring(self):
        def tamper(project, role, data, timeout):
            work = self.fake(project, role, data, timeout)
            if role == "scientist" and data["step"] == 12:
                result = agent.read(self.root, "validation.json")
                result["selection_hash"] = "some-other-preparation"
                (self.root/"validation.json").write_text(json.dumps(result))
            return work
        self.fake.values = iter([.6]*15)
        run = self.execute(tamper, selection="uncertainty")
        self.assertEqual(run["status"], "blocked")
        self.assertNotIn("C", run["gates"])
        self.assertFalse(run["experiments"])
        self.assertEqual(self.fake.test_calls, 0)

    def test_challenger_blindness_and_adoption(self):
        original = review("EXPERIMENT", 10)
        original["insight"]["hypothesis"] = "private original suggestion"
        self.fake.reviews[12] = [original, review()]
        alternative = dict(idea(10), hypothesis="alternative model")
        roles = []
        def backend(project, role, data, timeout):
            roles.append(role)
            if role == "challenger":
                self.assertNotIn("private original", json.dumps(data))
                self.assertNotIn("previous_decisions", data)
                return alternative
            if role == "judge":
                return dict(winner="AB"[data["options"].index(alternative)], reason="Test scaling")
            if role == "scientist" and data["step"] == 10 and data["experiments"]:
                self.assertEqual(data["due_insights"][0]["hypothesis"], "alternative model")
            return self.fake(project, role, data, timeout)
        run = self.execute(backend, challenger=True, experiments=2)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(roles.count("challenger"), 1)
        self.assertEqual(roles.count("judge"), 1)
        self.assertTrue(next(e for e in run["history"] if e["kind"] == "challenge")["adopted"])

    def test_no_extra_calls_when_off_or_converged(self):
        self.fake.reviews[12] = [review("EXPERIMENT", 10), review()]
        run = self.execute(experiments=2)
        self.assertEqual(run["calls"], 38)
        self.assertEqual(run["status"], "complete")

    def test_existing_defaults_and_frozen_plan(self):
        default = agent.start(self.root, "test", "autonomous")
        self.assertEqual(default["selection"], "validation")
        self.assertFalse(default["challenger"])

    def test_mutated_plan_blocks_resume(self):
        run = agent.start(self.root, "test", "supervised", selection="uncertainty")
        with contextlib.redirect_stdout(io.StringIO()):
            agent.drive(self.root, run, self.fake)
            agent.resume(self.root, run, approval="A")
            agent.drive(self.root, run, self.fake)
            agent.resume(self.root, run, approval="B")
        plan = agent.read(self.root, "selection.json")
        plan["shift"]["x"] = 5
        (self.root/"selection.json").write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "Gate B evidence changed"):
            agent.resume(self.root, run)

    def test_challenger_cannot_exceed_trial_cap(self):
        self.fake.reviews[12] = [review("EXPERIMENT", 10)] * 2
        def backend(project, role, data, timeout):
            if role == "challenger":
                return idea(10)
            return self.fake(project, role, data, timeout)
        run = self.execute(backend, challenger=True, experiments=2)
        self.assertEqual(run["calls"], 39)
        self.assertEqual(len(run["experiments"]), 2)
        self.assertEqual(run["status"], "complete")


class Folds(unittest.TestCase):
    def setUp(self):
        try:
            import pandas as pd
            import mlpipeline_guard as guard
        except ImportError:
            self.skipTest("guard dependencies unavailable")
        self.guard = guard
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frame = pd.DataFrame(dict(x=range(60), t=range(60), g=[i//3 for i in range(60)],
                                       y=[0, 1]*30)).sample(frac=1, random_state=6)

    def test_group_time_and_stratified_plans(self):
        for time, group, strat, kind in [(None, "g", False, "group"), ("t", "g", False, "rolling"),
                                          (None, None, True, "stratified"), (None, None, False, "random")]:
            train, val, test = self.guard.split(self.frame, target="y", time_col=time, group_col=group,
                                                state_dir=self.root)
            self.guard.selection_plan(train, val, numeric_features=["x"], stratify=strat, state_dir=self.root)
            self.assertEqual(verify_plan(self.root)["scheme"], kind)
            folds = list(self.guard.selection_folds(train, state_dir=self.root))
            self.assertEqual(len(folds), 3)
            for fit, held in folds:
                self.assertFalse(set(fit.x) & set(held.x))
                self.assertFalse(set(held.x) & set(test.x))
                if time:
                    self.assertLess(fit.t.max(), held.t.min())
                if group:
                    self.assertFalse(set(fit.g) & set(held.g))
                if strat:
                    self.assertEqual(held.y.nunique(), 2)

    def test_reject_foreign_frames_and_reordered_rows(self):
        train, val, test = self.guard.split(self.frame, target="y", state_dir=self.root)
        for a, b, features in [(test, val, ["x"]), (train, test, ["x"]), (train, val, ["y"])]:
            with self.assertRaises(self.guard.LeakageError):
                self.guard.selection_plan(a, b, numeric_features=features, state_dir=self.root)
        self.guard.selection_plan(train, val, numeric_features=["x"], state_dir=self.root)
        with self.assertRaises(self.guard.LeakageError):
            list(self.guard.selection_folds(train.iloc[::-1], state_dir=self.root))
