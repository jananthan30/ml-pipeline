"""Inference for trusted local studies, aggregate monitoring and a bounded HTTP adapter."""

import argparse
import hmac
import json
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import mlpipeline_checks as checks
import mlpipeline_guard as guard
import numpy as np
import pandas as pd
from mlpipeline_checks import artifact, digest, read, require
from scipy.stats import binom
from sklearn import metrics


def describe(x):
    if pd.api.types.is_numeric_dtype(x):
        return dict(
            numeric=True, missing=float(x.isna().mean()), mean=float(x.mean()), sd=float(x.std(ddof=0))
        )
    return dict(
        numeric=False,
        missing=float(x.isna().mean()),
        levels=sorted(x.dropna().astype(str).unique().tolist()),
    )


def reference(study):
    inputs = study.train[study.features]
    output = pd.Series(study.predict(study.best, study.train))
    return dict(
        features={k: describe(inputs[k]) for k in inputs},
        prediction=describe(output),
        metric=study.metric,
        target=study.y,
        validation=study.metric_fn(study.val[study.y], study.predict(study.best, study.val)),
        classes=None if study.reg else study.classes.tolist(),
        positive=study.classes.tolist()[study.pos] if study.metric == "average_precision" else None,
        model_sha256=digest(study.retained),
    )


SIGMAS = 4  # sampling error a batch mean may show before a difference counts as drift
RARE = 1e-3  # chance below which a number of missing cells is no accident


def drift(name, x, ref):
    """Compare a batch with training. Small batches vary by chance, so they need a larger difference."""
    alerts = []
    rate, missing = ref["missing"], int(x.isna().sum())
    chance = binom.sf(missing - 1, len(x), rate) if missing > rate * len(x) else binom.cdf(missing, len(x), rate)
    if abs(missing / len(x) - rate) > 0.1 and chance < RARE:
        alerts.append(name + " missing rate")
    if ref["numeric"]:
        seen = max(int(x.notna().sum()), 1)
        if abs(x.mean() - ref["mean"]) > max(ref["sd"] * max(0.5, SIGMAS / np.sqrt(seen)), 1e-12):
            alerts.append(name + " mean shift")
    elif len(x.dropna()) and (~x.dropna().astype(str).isin(ref["levels"])).mean() > 0.05:
        alerts.append(name + " unseen levels")
    return alerts


class Runtime:
    def __init__(self, root):
        run = read(root, "workflow.json")
        require(
            run["status"] == "complete" and set(run["gates"]) == set("ABCD"),
            "only completed studies can serve",
        )
        checks.unchanged(root, run)
        checks.verify_receipt(root, run)
        self.ref = read(root, "reference.json")
        model = artifact(root, run["best"]["path"])
        key = self.ref["model_sha256"]
        require(
            digest(model) == key == run["best"]["digest"] == os.environ.get("ML_MODEL_SHA256", key),
            "model digest mismatch",
        )
        self.model = joblib.load(model)

    def evaluate(self, data):
        ref = self.ref
        y = ref["target"]
        cols = ref["features"]
        require(
            0 < len(data) and data.columns.is_unique and set(data) - {y} == set(cols),
            "expected the exact feature columns and an optional target",
        )
        X = data[list(cols)].copy()
        alerts = []
        for c, r in cols.items():
            if r["numeric"]:
                X[c] = pd.to_numeric(guard.mask_placeholders(X[c]), errors="raise").astype(float)
                require(np.isfinite(X[c].dropna()).all(), "nonfinite numeric input")
            else:
                X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
            alerts += drift(c, X[c], r)
        metric = ref["metric"]
        cls = ref["classes"]
        binary = metric == "average_precision"
        # Studies saved before the scored class was recorded always used the last one.
        positive = (cls[-1] if ref.get("positive") is None else ref["positive"]) if binary else None
        pred = self.model.predict_proba(X)[:, cls.index(positive)] if binary else self.model.predict(X)
        alerts += drift("predictions", pd.Series(pred), ref["prediction"])
        score = None
        if y in data:
            truth = data[y]
            require(not truth.isna().any(), "labels must be complete")
            if cls is not None:
                truth = pd.to_numeric(truth) if isinstance(cls[0], (int, float)) else truth.astype(str)
                require(truth.isin(cls).all(), "unknown label")
            if metric == "mae":
                score = metrics.mean_absolute_error(pd.to_numeric(truth), pred)
            elif metric == "average_precision":
                require(truth.nunique() == 2, "average precision needs both classes")
                score = metrics.average_precision_score(truth == positive, pred)
            else:
                score = metrics.f1_score(truth, pred, labels=cls, average="macro", zero_division=0)
            delta = (score - ref["validation"]) * (1 if metric == "mae" else -1)
            if delta > 0.1 * abs(ref["validation"]):
                alerts.append("quality degradation")
        event = dict(
            time=datetime.now(timezone.utc).isoformat(),
            model=ref["model_sha256"],
            rows=len(X),
            alerts=alerts,
            metric=metric,
            score=None if score is None else float(score),
        )
        return np.asarray(pred).tolist(), event


def handler(runtime, token):
    require(
        len(token) >= 24 and token.isascii(),
        "set ML_PIPELINE_TOKEN to a random ASCII secret of 24+ characters",
    )

    class API(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def log_message(self, *args):
            pass

        def send(self, status, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.send(200, {"ready": True})
            self.send(404, {})

        def do_POST(self):
            if self.path != "/predict":
                return self.send(404, {})
            if not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode()
            ):
                return self.send(401, {})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 1048576:
                    return self.send(413, {})
                records = json.loads(self.rfile.read(n))
                require(isinstance(records, list) and 1 <= len(records) <= 1000, "batch size")
                expected = set(runtime.ref["features"])
                require(
                    all(
                        isinstance(row, dict)
                        and set(row) == expected
                        and all(v is None or isinstance(v, (str, float, int)) for v in row.values())
                        for row in records
                    ),
                    "invalid row",
                )
                predictions, event = runtime.evaluate(pd.DataFrame(records))
            except (TypeError, ValueError, OverflowError, RecursionError):
                return self.send(400, {"error": "check input schema and batch size"})
            print(json.dumps(event), flush=True)
            self.send(200, dict(predictions=predictions, alerts=event["alerts"]))

    return API


def main(argv):
    p = argparse.ArgumentParser(prog="ml-pipeline " + argv[0])
    p.add_argument("study", type=Path)
    if argv[0] == "serve":
        p.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
        p.add_argument("--port", type=int, default=8080)
    else:
        p.add_argument("batch", type=Path)
        p.add_argument("--history", type=Path)
    args = p.parse_args(argv[1:])
    runtime = Runtime(args.study)
    if argv[0] == "serve":
        api = handler(runtime, os.environ.get("ML_PIPELINE_TOKEN", ""))
        with HTTPServer((args.host, args.port), api) as server:
            server.serve_forever()
        return 0
    _, event = runtime.evaluate(pd.read_csv(args.batch, dtype=str))
    line = json.dumps(event, allow_nan=False)
    print(line)
    if args.history:
        with args.history.open("a") as out:
            out.write(line + "\n")
    return 2 if event["alerts"] else 0
