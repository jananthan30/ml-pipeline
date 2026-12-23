"""Regression cases for retries, managed gates and mixed split constraints."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "hooks"), str(HERE / "lib")]
import guard_training as hook

try:
    import pandas as pd
    import mlpipeline_guard as guard
except ImportError:
    raise unittest.SkipTest("install the guard test dependencies")


class Guard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.df = pd.DataFrame(dict(t=pd.date_range("2021", periods=30), x=range(30),
                                    group=[i // 3 for i in range(30)], y=[0, 1] * 15))

    def split(self):
        return guard.split(self.df, target="y", time_col="t", group_col="group", state_dir=self.root)

    def test_chronological_and_disjoint(self):
        self.df = self.df.sample(frac=1, random_state=0)
        a, b, c = self.split()
        self.assertLess(a.t.max(), b.t.min())
        self.assertLess(b.t.max(), c.t.min())
        self.assertEqual(sum(map(len, (a, b, c))), 30)
        self.assertEqual(sum(x.group.nunique() for x in (a, b, c)), 10)

    def test_overlapping_entities_refuse_instead_of_silently_using_time(self):
        self.df["group"] = [1, 2, 3] * 10
        with self.assertRaises(guard.TemporalSplitRequired):
            self.split()

    def test_ties_and_missing_groups(self):
        self.df["t"] = pd.Timestamp("2021")
        with self.assertRaises(guard.TemporalSplitRequired):
            self.split()
        self.df["group"] = None
        with self.assertRaises(guard.LeakageError):
            self.split()

    def test_consumed_state_survives_rerun_and_change(self):
        self.split()
        path = self.root / guard.STATE_FILE
        state = json.loads(path.read_text())
        state["test_touches"] = 1
        path.write_text(json.dumps(state))
        self.split()
        self.assertEqual(json.loads(path.read_text())["test_touches"], 1)
        self.df.loc[29, "x"] = 42
        with self.assertRaises(guard.TestSetAlreadyUsed):
            self.split()

    def test_reservation_precedes_user_code_even_on_exception(self):
        _, _, test = self.split()

        def fail(_):
            raise RuntimeError("deliberate callback failure")

        def attempt():
            guard.final_test(fail, test, target="y", state_dir=self.root,
                             pipeline_md=self.root / "PIPELINE.md", metric_fn=None)

        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            attempt()
        self.split()
        with self.assertRaises(guard.TestSetAlreadyUsed):
            attempt()

    def test_managed_holdout_not_returned_or_unlocked_by_markdown(self):
        run = dict(step=6, mode="autonomous", status="running", gates={"A": {}}, frozen=None)
        (self.root / "workflow.json").write_text(json.dumps(run))
        (self.root / "PIPELINE.md").write_text("- Gate C: approved\n")
        self.assertIsNone(self.split()[2])
        run["step"] = 13
        run["gates"].update(B={}, C={})
        (self.root / "workflow.json").write_text(json.dumps(run))
        self.assertIsNone(self.split()[2])
        self.assertFalse(hook.managed_gates(self.root / "workflow.json")["C"])

    def test_empty_model_rationale_rejected(self):
        rationale = "Model rationale:\n" + "\n".join("- " + k + ":  " for k in hook.RATIONALE_BULLETS)
        self.assertEqual(hook.rationale_missing(rationale), list(hook.RATIONALE_BULLETS))
