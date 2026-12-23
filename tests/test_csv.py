"""Offline CSV controller tests. The AI decisions here are deliberately scripted."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

import mlpipeline_csv as csv  # noqa: E402  (use the selected controller checkout)
import mlpipeline_gate as gate  # noqa: E402  (use the selected controller checkout)


class CsvTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "data set.csv"
        self.out = self.folder / "data set-study" / "ml_pipeline"
        rng = np.random.default_rng(914)
        x = rng.normal(size=160)
        self.frame = pd.DataFrame(
            dict(
                x=x,
                malic_acid=rng.integers(0, 15, len(x)),
                color=np.where(x > 0, "blue", "red"),
                z=rng.normal(size=len(x)),
                y=(x + rng.normal(size=len(x)) > 0).astype(int),
            )
        )
        self.frame.to_csv(self.path, index=False)

    def args(self, *extra):
        return csv.parse(["run", str(self.path), "--target", "y", *extra])

    def test_no_output_on_invalid_header_or_ambiguous_target(self):
        for header in ("x,y,y", "x,z", "x,,y"):
            self.path.write_text(header + "\n")
            with self.assertRaises(ValueError):
                csv.run_study(self.args())
            self.assertFalse(self.out.parent.exists())

    def test_missing_time_or_duplicate_names_fail_closed(self):
        with self.assertRaises(ValueError):
            csv.load(self.args("--time", "missing"))
        with self.assertRaises(ValueError):
            csv.load(self.args("--drop", "y"))
        self.frame["date"] = self.frame["paid_at"] = "2026-01-01"
        self.frame.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "multiple possible timestamps"):
            csv.load(self.args())

    def test_preserve_existing_project_and_budget(self):
        self.out.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            csv.run_study(self.args())
        with self.assertRaisesRegex(ValueError, "budget"):
            csv.run_study(self.args("--max-calls", "3"))

    def test_contract_groups_repeated_customer_but_not_acid(self):
        self.frame["customer_id"] = np.arange(len(self.frame)) // 2
        self.frame.to_csv(self.path, index=False)
        self.out.mkdir(parents=True)
        study = csv.Study(self.args(), self.out)
        study.inspect_data()
        study.contract()
        self.assertEqual(study.args.group, "customer_id")
        self.assertIn("malic_acid", study.features)
        self.assertNotIn("customer_id", study.features)

    def test_gate_refusal_blocks_fitting_and_escapes_html(self):
        def stop(evidence, actions, timeout):
            return dict(decision="BLOCK", reason="Ambiguous <script>bad()</script>")

        with contextlib.redirect_stdout(io.StringIO()), patch.object(csv.Study, "fit") as fit:
            code = csv.run_study(self.args(), lambda args, root: csv.Study(args, root, stop))
        self.assertEqual(code, 1)
        fit.assert_not_called()
        self.assertEqual(csv.read(self.out, "study.json")["gates"], [])
        self.assertIn("&lt;script&gt;", (self.out / "index.html").read_text())
        self.assertFalse((self.out / ".test_used.json").exists())

    def test_review_runtime_rejects_tool_events(self):
        events = [
            dict(type="item.completed", item=dict(type="command_execution")),
            dict(type="turn.completed"),
        ]
        proc = subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, events)), "")
        with patch.object(gate.subprocess, "run", return_value=proc):
            with self.assertRaisesRegex(ValueError, "unexpected action"):
                gate.review({}, (), 10)

    def test_adaptive_trial_frozen_model_and_single_receipt(self):
        gates = []

        def decide(evidence, actions, timeout):
            gates.append(evidence["gate"])
            return dict(decision=actions[0] if actions else "PASS", reason="Offline gate test")

        before = csv.digest(self.path)
        with contextlib.redirect_stdout(io.StringIO()):
            code = csv.run_study(
                self.args("--experiments", "4"), lambda args, root: csv.Study(args, root, decide)
            )
        summary = csv.read(self.out, "study.json")
        self.assertEqual(code, 0, summary["reason"])
        self.assertEqual(gates, list("ABCCD"))
        self.assertEqual(summary["ai_calls"], 5)
        self.assertEqual(summary["contract"]["group_col"], None)
        self.assertEqual(summary["contract"]["metric"], "average_precision")
        self.assertEqual(summary["validation"][-1]["family"], "shallower boosting")
        self.assertEqual(csv.read(self.out, csv.checks.GUARD)["test_touches"], 1)
        self.assertEqual(summary["holdout"], csv.read(self.out, csv.checks.RECEIPT)["score"])
        self.assertEqual(before, csv.digest(self.path))
        workflow = csv.read(self.out, "workflow.json")
        csv.checks.unchanged(self.out, workflow)
        self.assertEqual(workflow["status"], "complete")
        self.assertEqual(set(workflow["gates"]), set("ABCD"))
        self.assertEqual(summary["selected"], workflow["best"]["family"])
        for name in csv.NOTEBOOKS.values():
            self.assertTrue((self.out / name).is_file())
        self.assertIn("linear", (self.out / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
