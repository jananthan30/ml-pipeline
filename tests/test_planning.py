"""Offline simulation with the real controller, verifier, state persistence and gate transitions."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from test_agent import Scripted, agent, review
from mlpipeline_planning import SLOTS, validate_plan


def plan():
    return {slot: dict(family=family, action=f"Run {family}", hypothesis=f"Try {family}",
                       check="Compare validation score") for slot, family in
            zip(SLOTS, ["linear", "forest", "kernel"])}


class PlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "ml_pipeline"
        self.fake = Scripted()
        self.requests = []

    def backend(self, project, role, payload, timeout):
        self.requests.append((role, payload["step"]))
        if role == "planner":
            self.assertIn("baselines", payload)
            self.assertTrue(payload["search"]["memory"]["insights"])
            return plan()
        result = self.fake(project, role, payload, timeout)
        if role == "scientist" and payload["step"] == 12:
            v = agent.read(self.root, "validation.json")
            slot = payload["search"]["required"]
            v["family"] = slot["family"] if slot else "adaptive"
            (self.root / "validation.json").write_text(json.dumps(v))
        return result

    def study(self, backend=None, **kw):
        run = agent.start(self.root, "Fixture", "autonomous", strategy="planned", **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            return agent.drive(self.root, run, backend or self.backend)

    def test_reserved_exploration_overrides_local_plateau(self):
        run = self.study(patience=1, experiments=3)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(self.requests.count(("planner", 10)), 1)
        self.assertEqual(run["calls"], 45)
        outcomes = [i for i in run["insights"] if i["status"] == "resolved"]
        self.assertEqual(len(outcomes), 2)
        self.assertEqual([i["hypothesis"] for i in outcomes], ["Try forest", "Try kernel"])
        self.assertEqual([t["family"] for t in run["experiments"]], ["linear", "forest", "kernel"])
        self.assertEqual(run["best"]["score"], .65)
        self.assertEqual(self.fake.test_calls, 1)
        self.assertIn("Planned exploration", (self.root / "REPORT.md").read_text())
        self.assertEqual(agent.read(self.root, agent.WORKFLOW)["plan"], plan())

    def test_adaptive_trial_uses_failures_and_remembers_outcomes(self):
        self.fake.reviews[12] = [review(), review(), review("EXPERIMENT", 10), review()]
        run = self.study(experiments=4)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(run["best"]["family"], "adaptive")
        search = agent.context(run)["search"]
        self.assertIsNone(search["required"])
        self.assertFalse(search["memory"]["trials"][1]["improved"])
        self.assertTrue(any(i.get("resolution") for i in search["memory"]["insights"]))

    def test_bad_family_blocks_before_holdout(self):
        def mismatch(project, role, payload, timeout):
            result = self.backend(project, role, payload, timeout)
            if role == "scientist" and payload["step"] == 12:
                data = agent.read(self.root, "validation.json")
                data["family"] = "incorrect"
                (self.root / "validation.json").write_text(json.dumps(data))
            return result
        run = self.study(backend=mismatch)
        self.assertEqual(run["status"], "blocked")
        self.assertFalse(run["experiments"])
        self.assertEqual(self.fake.test_calls, 0)

    def test_preparation_change_invalidates_plan_and_incumbent(self):
        run = agent.start(self.root, "Fixture", "autonomous", strategy="planned")
        run.update(step=12, plan=plan(), plan_start=0, best={"score": .9})
        agent.rewind(run, 6, "overlap")
        self.assertNotIn("plan", run)
        self.assertIsNone(run["best"])
        self.assertIn("invalidate_plan", [e["kind"] for e in run["history"]])

    def test_invalid_plans_and_budgets(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            self.study(experiments=2)
        bad = plan()
        bad["alternative"]["family"] = "  Linear "
        for data in (bad, {"opening": {}}, None):
            with self.assertRaises(ValueError):
                validate_plan(data)

    def test_experiment_preserves_observations_but_new_split_reopens_checks(self):
        run = agent.start(self.root, "Fixture", "autonomous", strategy="planned")
        run.update(step=12, insights=[dict(status="resolved", resolved_at=10,
                                         resolution=dict(outcome="rejected", evidence="validation loss"))])
        agent.rewind(run, 10, "Explore another approach", experiment=True)
        self.assertEqual(run["insights"][0]["resolution"]["outcome"], "rejected")
        agent.rewind(run, 6, "Change split")
        self.assertEqual(run["insights"][0]["status"], "pending")

    def test_planned_uncertainty_challenges_only_adaptive_slot(self):
        self.fake.reviews[12] = [review("EXPERIMENT", 10)]*3 + [review()]
        def backend(project, role, payload, timeout):
            if role == "challenger":
                self.assertEqual(len(payload["trials"]), 2)
                self.assertEqual(len(payload["current"]["fold_scores"]), 3)
                return review("EXPERIMENT", 10)["insight"]
            return self.backend(project, role, payload, timeout)
        run = self.study(backend=backend, experiments=4, selection="uncertainty", challenger=True)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(len(run["experiments"]), 4)
        self.assertEqual(len([e for e in run["history"] if e["kind"] == "challenge"]), 1)
        self.assertEqual(self.fake.test_calls, 1)
