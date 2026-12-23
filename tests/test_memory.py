"""Scientific memory lifecycle and leakage controls. No external calls."""
import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from test_agent import Scripted, agent
from test_planning import plan
import mlpipeline_memory as memory


def study(i, loss=.8):
    return dict(dataset=f"d{i}", train=100, features=4, scheme="group",
                metric="mae", direction="min", fingerprints=[f"h{i}"], test=500,
                runs=[[dict(family="boost", score=1), dict(family="forest", score=loss)]])


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.sqlite"
        self.root = self.path.parent / "ml_pipeline"

    def test_same_data_repeat_identity_and_fingerprint(self):
        rows = [memory.summarize(study(i)) for i in range(4)]
        target = study(0)
        target["fingerprints"] = ["h1"]
        model = memory.learn(rows * 4, target)
        self.assertEqual(model["sources"], 2)
        self.assertEqual(model["priors"], {})

    def test_generalization_and_prompts_never_feed_ranker(self):
        r = study(1)
        sanitized = memory.summarize(r)
        r.update(test=.01, insights=["untrusted"], selected=2)
        r["runs"][0][1]["hypothesis"] = "untrusted"
        self.assertEqual(memory.summarize(r), sanitized)
        self.assertNotIn("untrusted", json.dumps(sanitized))

    def test_equal_votes_distance_clipping_and_scale(self):
        rows = [memory.summarize(study(i)) for i in range(2)]
        far = memory.summarize(dict(study(2, 30), scheme="time", train=200))
        model = memory.learn(rows + [far]*8, study(3))
        pair = model["priors"]["boost"]["forest"]
        self.assertAlmostEqual(pair["relative_loss"], (-.4 + .5/4)/2.25)
        self.assertEqual(pair["count"], 3)
        run = dict(meta=model, plan_start=0, experiments=[dict(family="boost", score=4.)])
        result = memory.adjust(run, dict(family="Forest"), dict(selection_score=4.05))
        self.assertAlmostEqual(result["selection_score"], 4.05 + pair["relative_loss"])
        self.assertEqual(memory.adjust(run, dict(family="unknown"), dict(selection_score=4.05))
                         ["selection_score"], 4.05)

    def test_opt_in_and_immutable_snapshot(self):
        with self.assertRaises(ValueError):
            agent.start(self.root, "x", "autonomous", strategy="meta")
        with self.assertRaises(ValueError):
            agent.start(self.root, "x", "autonomous", memory_path=self.path)
        run = agent.start(self.root, "x", "autonomous", strategy="meta",
                          dataset_id="UCI:294", memory_path=self.path)
        self.assertEqual(len(run["prior"]), 12)
        memory.append(self.path, "abc", study(10))
        self.assertEqual(len(memory.snapshot(self.path)), 13)
        self.assertEqual(len(agent.read(self.root, agent.WORKFLOW)["prior"]), 12)
        self.assertFalse(memory.learn(run["prior"], dict(study(12), metric="auc", direction="max"))["priors"])
        with self.assertRaisesRegex(ValueError, "Gate D"):
            memory.commit(self.root, run, {})

    def test_completed_run_records_one_verified_result(self):
        fake = Scripted()
        run = agent.start(self.root, "study", "autonomous", strategy="meta", dataset_id="new",
                          memory_path=self.path, experiments=3, selection="uncertainty")

        def backend(project, role, payload, timeout):
            self.assertFalse(self.path.exists())
            if role == "planner":
                self.assertNotIn("prior", payload)
                self.assertEqual(payload["transfer"]["sources"], 12)
                proposals = plan()
                proposals["opening"]["family"] = "boost"
                return proposals
            out = fake(project, role, payload, timeout)
            if role == "scientist" and payload["step"] in (3, 9, 12, 14):
                name = {3: "contract.json", 9: "baseline.json", 12: "validation.json",
                        14: agent.RECEIPT}[payload["step"]]
                d = dict(agent.read(self.root, name), metric="mae")
                if payload["step"] == 3:
                    d.update(direction="min", feature_count=4)
                if payload["step"] == 12:
                    d.update(family=payload["search"]["required"]["family"])
                (self.root / name).write_text(json.dumps(d))
            return out

        with contextlib.redirect_stdout(io.StringIO()):
            agent.drive(self.root, run, backend)
        self.assertEqual(run["status"], "complete", run["reason"])
        self.assertEqual(fake.test_calls, 1)
        self.assertEqual(run["experiments"][1]["meta_sources"], 11)
        self.assertIn("Scientific memory", (self.root/"REPORT.md").read_text())
        memory.commit(self.root, run, agent.checks.verify_receipt(self.root, run))
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            ((payload,),) = db.execute("SELECT payload FROM studies").fetchall()
        saved = json.loads(payload)
        self.assertEqual(saved["test"], .4)
        self.assertEqual(saved["insights"], run["insights"])
        self.assertEqual(saved["runs"][0], run["experiments"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            memory.append(self.path, run["study_id"], study(1))
