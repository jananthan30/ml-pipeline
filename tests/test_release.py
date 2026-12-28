import json
import secrets
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import mlpipeline_csv as csv
import mlpipeline_ops as ops
import mlpipeline_search as search


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "tiny.csv"
        rng = np.random.default_rng(302)
        x = rng.normal(size=180)
        self.frame = pd.DataFrame(
            dict(x=x, other=rng.normal(size=180), y=(x + rng.normal(size=180) > 0).astype(int))
        )
        self.frame.to_csv(self.path, index=False)

    def test_blind_reservation(self):
        def inspect(i):
            folder = self.root / str(i)
            folder.mkdir()
            w = csv.Study(csv.parse(["run", str(self.path), "--target", "y"]), folder)
            w.inspect_data()
            w.contract()
            return w

        first = inspect(1)
        _, (_, _, test) = csv.guard.blind_parts(first.source, "y")
        idx = np.random.default_rng(17).permutation(len(self.frame))[: len(test)]
        self.frame.loc[idx, "y"] = np.arange(len(idx)) + 90
        self.frame.to_csv(self.path, index=False)
        second = inspect(2)
        pd.testing.assert_frame_equal(first.raw, second.raw)
        self.assertEqual(first.summary, second.summary)
        self.assertEqual(first.profile, second.profile)
        self.assertEqual(first.metric, "average_precision")
        self.assertEqual(first.features, second.features)

    def test_drift_allows_for_small_batches(self):
        rng = np.random.default_rng(11)
        history = pd.Series(rng.normal(50, 10, 5000)).mask(rng.random(5000) < 0.05)
        ref = ops.describe(history)
        for size, limit in ((1, 0.01), (10, 0.01), (100, 0.01)):
            batches = [history.sample(size, random_state=i) for i in range(400)]
            false_alarms = np.mean([bool(ops.drift("x", b, ref)) for b in batches])
            self.assertLessEqual(false_alarms, limit, size)
        self.assertEqual(ops.drift("x", pd.Series([500.0]), ref), ["x mean shift"])
        complete = ops.describe(history.dropna())
        self.assertEqual(ops.drift("x", pd.Series([np.nan]), complete), ["x missing rate"])
        shifted = history.dropna().sample(100, random_state=1) + 8
        self.assertEqual(ops.drift("x", shifted, ref), ["x mean shift"])
        self.assertEqual(ops.drift("x", pd.Series([50.0] * 50 + [np.nan] * 50), ref), ["x missing rate"])

    def test_no_entity_or_future_in_training_folds(self):
        df = self.frame.assign(subject=np.arange(180) // 4, stamp=np.arange(180) // 2)
        for time, group in [("stamp", None), ("stamp", "subject"), (None, "subject")]:
            w = SimpleNamespace(train=df, args=SimpleNamespace(group=group, time=time))
            folds = list(search.folds(w, 3))
            self.assertEqual(len(folds), 3)
            for i, j in folds:
                a, b = df.iloc[i], df.iloc[j]
                if time:
                    self.assertLess(a.stamp.max(), b.stamp.min())
                if group:
                    self.assertFalse(set(a.subject) & set(b.subject))

    def test_best_fallback_without_optional_engines(self):
        from unittest.mock import patch

        args = csv.parse(["run", str(self.path), "--target", "y", "--mode", "best"])
        w = csv.Study(args, self.root)
        w.inspect_data()
        w.contract()
        w.prepare(4)
        w.train, w.val, _ = w.partition()
        w.prepare(7)
        w.prepare(8)
        with patch.object(search, "engines", return_value=["extra trees"]):
            model, score = w.fit("portfolio")
        info = w.summary["search"]
        self.assertEqual(info["fold_count"], 5)
        self.assertTrue(np.isfinite(score))
        self.assertTrue(np.allclose(model.predict_proba(w.val[w.features]).sum(axis=1), 1))
        self.assertLessEqual(info["calibration"]["scaled_log_loss"], info["calibration"]["oof_log_loss"])

    def test_serve_and_monitor_only_completed_untampered_studies(self):
        args = csv.parse(["run", str(self.path), "--target", "y", "--seconds", "0.001"])

        def review(payload, *_):
            if payload["gate"] == "B":
                data = payload["evidence"]
                self.assertNotIn("shape", data)
                self.assertEqual(data["source_rows"], len(self.frame))
                parts = data["split"]
                self.assertEqual(data["training_profile"]["shape"][0], parts["n_train"])
                self.assertEqual(
                    sum(parts[k] for k in ("n_train", "n_val", "n_test", "duplicates_dropped"))
                    + data["unlabeled_rows_removed"], len(self.frame)
                )
            return {"decision": "PASS", "reason": "Offline integration test"}

        status = csv.run_study(args, lambda a, r: csv.Study(a, r, review))
        root = self.root / "tiny-study" / "ml_pipeline"
        self.assertEqual(status, 0, csv.read(root, "study.json")["reason"])
        rt = ops.Runtime(root)
        self.assertTrue(csv.read(root, "search.json")["stops"])
        self.assertGreater(csv.read(root, "uncertainty.json")["resamples"], 0)
        _, event = rt.evaluate(self.frame.assign(x=9000))
        self.assertIn("x mean shift", event["alerts"])
        self.assertIsNotNone(event["score"])
        with self.assertRaises(ValueError):
            rt.evaluate(self.frame.drop(columns=["x"]))
        with self.assertRaises(ValueError):
            ops.handler(rt, "")
        secret = secrets.token_urlsafe(32)
        with ops.HTTPServer(("127.0.0.1", 0), ops.handler(rt, secret)) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:

                def request(method, path, payload=None, key=""):
                    conn = HTTPConnection(*server.server_address, timeout=10)
                    conn.request(method, path, json.dumps(payload), {"Authorization": "Bearer " + key})
                    result = conn.getresponse()
                    body = json.loads(result.read())
                    conn.close()
                    return result.status, body

                self.assertEqual(request("GET", "/health")[0], 200)
                self.assertEqual(request("POST", "/predict", [])[0], 401)
                self.assertEqual(request("POST", "/predict", [{}], secret)[0], 400)
                response = request("POST", "/predict", [{"x": 1, "other": 0}], secret)
                self.assertEqual(response[0], 200)
                self.assertEqual(len(response[1]["predictions"]), 1)
            finally:
                server.shutdown()
        path = root / csv.read(root, "inference.json")["model"]
        path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            ops.Runtime(root)
