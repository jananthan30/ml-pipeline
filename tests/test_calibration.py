"""Test confidence rules and the controller lifecycle without AI or network access."""
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from test_agent import Scripted, agent
import test_adaptive
import mlpipeline_calibration as calibration


def task(index, alternative=.4, planned=1.1):
    return dict(dataset=f"d{index}", fingerprints=[f"f{index}"], metric="mae", direction="min",
                ratios={"B0": 1., "K2": planned, "F1": alternative})


def decide(rows, primary="K2"):
    trials = [dict(recipe=c, score=1., training_mae=.9, low_bias=0., high_bias=-1.3)
              for c in ("B0", "K1", "P1")]
    return calibration.evaluate(rows, task(99), trials, dict(action=primary, hypothesis="smooth"), "upper")


class ConfidenceTests(unittest.TestCase):
    def test_confidence_and_skeptical_review_both_required(self):
        d = decide([task(i) for i in range(5)])
        self.assertEqual(d["evidence"], "supported")
        self.assertEqual(d["wins"], 5)
        self.assertEqual(d["lower"], .5)
        self.assertFalse(calibration.resolve(d, "K2", "Preserve the plan")["replaced"])
        accepted = calibration.resolve(d, "F1", "All prior pairs favor F1")
        self.assertTrue(accepted["replaced"])
        obs = calibration.observe(accepted, dict(recipe="F1", score=.7))
        self.assertAlmostEqual(obs["error"], -.2)
        with self.assertRaises(ValueError):
            calibration.observe(accepted, dict(recipe="K2", score=.3))

    def test_sparse_and_indirect_aliases_must_abstain(self):
        rows = [task(i) for i in range(6)]
        rows[2]["fingerprints"] += ["f99"]
        rows[3]["fingerprints"] += ["f2"]
        d = decide(rows * 10)
        self.assertEqual(d["paired"], 4)
        self.assertEqual(d["evidence"], "sparse")
        self.assertFalse(calibration.resolve(d, "F1", "Try a forest")["replaced"])
        self.assertEqual(decide([], "F1")["evidence"], "agreement")
        self.assertIsNone(decide([])["forecasts"]["K2"]["expected"])

    def test_uncertainty_and_margin(self):
        self.assertEqual(decide([task(i, .995) for i in range(8)])["evidence"], "weak")
        rows = [task(i) for i in range(4)] + [task(4, 1., .4)]
        self.assertEqual(decide(rows)["evidence"], "weak")
        with self.assertRaises(ValueError):
            decide(rows, "B0")

    def test_forecast_residuals_shrink_and_cannot_use_test(self):
        rows = [dict(task(i, .75), residual={"F1": -.15}, test=10000) for i in range(5)]
        d = decide(rows)
        self.assertAlmostEqual(d["forecasts"]["F1"]["correction"], -.075)
        self.assertAlmostEqual(d["forecasts"]["F1"]["expected"], .175)
        self.assertEqual(d, decide([dict(r, test=0) for r in rows]))
        self.assertEqual(d, decide(rows*4))

    def test_end_to_end_and_new_study_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.root = Path(tmp)/"ml_pipeline"
            archive = Path(tmp)/"studies.sqlite"
            self.fake = Scripted()
            roles = []
            def backend(project, role, payload, timeout):
                roles.append(role)
                if role in ("proposer", "proposal_review"):
                    self.assertNotIn("forecast", payload)
                    self.assertNotIn("K1", payload["available"])
                    return dict(action="K2", hypothesis="Use a smoother kernel")
                if role == "judge":
                    self.assertEqual(len(payload["trials"]), 3)
                    return dict(winner="A", reason="Based on earlier errors")
                return test_adaptive.AdaptiveTests.backend(self, project, role, payload, timeout)

            run = agent.start(self.root, "fixture", "autonomous", strategy="calibrated",
                              dataset_id="new", memory_path=archive)
            with contextlib.redirect_stdout(io.StringIO()):
                agent.drive(self.root, run, backend)
            self.assertEqual(run["status"], "complete", run["reason"])
            self.assertEqual(run["max_experiments"], 4)
            self.assertEqual(self.fake.test_calls, 1)
            self.assertEqual(roles.count("judge"), 1)
            self.assertEqual(run["initial_plan"], run["plan"])
            self.assertEqual(run["experiments"][3]["recipe"], run["forecast"]["choice"]["action"])
            self.assertEqual(run["calibration"]["observed"], 0.)
            with contextlib.closing(sqlite3.connect(archive)) as db:
                record = json.loads(db.execute("SELECT payload FROM studies").fetchone()[0])
            self.assertEqual(record["version"], "1.0.0")
            self.assertEqual(len(run["prior"]), 21)
            rows = calibration.snapshot(archive)
            self.assertEqual(len(rows), 22)
            self.assertNotIn("test", rows[-1])
            self.assertIn(run["calibration"]["recipe"], rows[-1]["residual"])
            self.assertIn("Competing experiments", (self.root/"REPORT.md").read_text())
