"""Shared, paired evaluation. No access to the source files during phase C."""

import gc
import importlib.util
import os
import threading
import time
import traceback

import joblib
import mlpipeline_csv as csv
import numpy as np
import psutil
from autogluon.tabular import TabularPredictor
from flaml import AutoML
from mlpipeline_csv import digest, guard, read
from mlpipeline_search import engines, tree
from sklearn.base import clone
from sklearn.metrics import accuracy_score

spec = importlib.util.spec_from_file_location("legacy", os.environ["LEGACY"])
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
assert legacy.VERSION == "1.1.0" and len(engines()) == 4
ARMS = ["v1.1", "v1.2", "CatBoost", "LightGBM", "XGBoost", "FLAML", "AutoGluon"]


class External:
    def __init__(self, w, arm):
        self.arm = arm
        self.classes = None if w.reg else w.classes
        self.pre = None
        a, b = w.train, w.val
        X, V = a[w.features], b[w.features]
        y, z = a[w.y], b[w.y]
        if not w.reg:
            y, z = np.searchsorted(w.classes, y), np.searchsorted(w.classes, z)
        if arm == "AutoGluon":
            self.path = str(w.root / "ag")
            self.model = TabularPredictor(
                label=w.y,
                path=self.path,
                verbosity=0,
                problem_type="regression" if w.reg else w.summary["task"],
                eval_metric="f1_macro" if w.metric == "macro_f1" else w.metric,
            )
            self.model.fit(
                train_data=X.assign(**{w.y: y}),
                tuning_data=V.assign(**{w.y: z}),
                hyperparameters={k: {} for k in ("GBM", "CAT", "XGB", "RF")},
                num_cpus=1,
                num_gpus=0,
                time_limit=6,
                fit_strategy="sequential",
                raise_on_no_models_fitted=True,
            )
            self.choice = self.model.model_best
        else:
            self.pre = clone(w.pre).fit(X)
            X, V = self.pre.transform(X), self.pre.transform(V)
            if arm == "FLAML":
                m = AutoML()
                m.fit(
                    X_train=X,
                    y_train=np.asarray(y),
                    X_val=V,
                    y_val=np.asarray(z),
                    eval_method="holdout",
                    task="regression" if w.reg else "classification",
                    metric="ap" if w.metric == "average_precision" else w.metric,
                    time_budget=6,
                    estimator_list=["lgbm", "xgboost", "extra_tree"],
                    n_jobs=1,
                    seed=17,
                    verbose=0,
                    retrain_full=False,
                    log_file_name="",
                )
                self.model = m.model.estimator
                self.choice = m.best_estimator
            else:
                self.model = tree(arm.lower(), w.reg).fit(X, y)
                self.choice = arm

    def predict(self, X):
        if self.pre is not None:
            X = self.pre.transform(X)
        model = self.model if self.model is not None else TabularPredictor.load(self.path, verbosity=0)
        if self.classes is None:
            return np.asarray(model.predict(X)).ravel()
        p = np.asarray(model.predict_proba(X))
        return p[:, 1] if len(self.classes) == 2 else self.classes[p.argmax(axis=1)]


def predict(w, m, x):
    return m.predict(x[w.features]) if isinstance(m, External) else w.predict(m, x)


def train(w, arm):
    if arm.startswith("v"):
        fit = legacy.Study.fit if arm == "v1.1" else csv.Study.fit
        names = ["dummy", "linear", "boosting", "extra trees" if arm == "v1.1" else "portfolio"]
        results = [fit(w, n) for n in names]
        idx = (np.argmin if w.reg else np.argmax)([r[1] for r in results[1:]]) + 1
        model, value = results[idx]
        return model, dict(
            choice=names[idx], validation=value, slots={n: r[1] for n, r in zip(names, results)}
        )
    model = External(w, arm)
    return model, dict(choice=model.choice, validation=w.metric_fn(w.val[w.y], predict(w, model, w.val)))


def measure(w, arm):
    path = w.root / (arm + ".joblib")
    stats = w.root / (arm + ".json")
    if stats.exists() and path.exists():
        record = read(w.root, stats.name)
        if arm == "v1.2":
            w.summary["search"] = read(w.root, "search.json")
        return record
    gc.collect()
    process = psutil.Process()
    mem = [process.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.02):
            mem.append(process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        model, record = train(w, arm)
        record["seconds"] = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    record["peak_rss_mib"] = round(max(mem) / 2**20, 2)
    record["delta_rss_mib"] = round((max(mem) - mem[0]) / 2**20, 2)
    if arm == "AutoGluon":
        model.model = None
    joblib.dump(model, path, compress=1)
    replay = predict(w, joblib.load(path), w.val)
    assert np.isclose(record["validation"], w.metric_fn(w.val[w.y], replay), rtol=1e-5)
    record["sha256"] = digest(path)
    w.write(stats.name, record)
    print(w.root.parent.name, arm, record["choice"], round(record["seconds"], 3), flush=True)
    return record


def phase(w, step):
    if step == 9:
        simple = w.fit("linear")[1]
        dummy = w.fit("dummy")[1]
        w.summary["baseline"] = dict(metric=w.metric, simple=simple, dummy=dummy, split="validation")
        w.write("baseline.json", w.summary["baseline"])
        w.chart(
            9,
            "Validation baselines",
            {"dummy": dummy, "linear": simple},
            "Use the same validation metric and training-only transformations throughout.",
        )
        return str(w.summary["baseline"])
    if step == 10:
        w.summary["arms"] = {}
        for arm in ARMS:
            try:
                w.summary["arms"][arm] = measure(w, arm)
            except Exception:
                traceback.print_exc()
                print("ARM ERROR", w.root.parent.name, arm, flush=True)
        assert len(w.summary["arms"]) == len(ARMS)
        w.chart(
            10,
            "Fit and validation seconds",
            {k: v["seconds"] for k, v in w.summary["arms"].items()},
            "Timings include each method's own search and selection, excluding shared preparation and reporting.",
        )
        return "Trained seven configurations on one training partition."
    if step == 11:
        info = w.summary["search"]
        w.chart(
            11,
            "Completed CV trials",
            {str(i + 1) + " " + v["spec"][0]: v["utility"] for i, v in enumerate(info["trials"])},
            "The portfolio promotes the leading configuration using out-of-fold utility. Higher is better, including negative MAE.",
        )
        return str(info["selected"]) + " chosen by training folds, settings in search.json."
    if step == 12:
        values = {k: v["validation"] for k, v in w.summary["arms"].items()}
        w.write("validation.json", values)
        w.chart(
            12,
            "Validation " + w.metric,
            values,
            "Each method has one validation-selected finalist. The test is still locked.",
        )
        return str(values)
    return finish(w, step)


def finish(w, step):
    arms = w.summary["arms"]
    if step == 13:
        assert digest(w.root / "C.json") == read(w.root, "gate-C.json")["evidence"]
        assert read(w.root, "C.json")["arms"] == arms
        slices = {}
        y = w.val[w.y].to_numpy()
        w.finalists = {}
        for arm in ARMS:
            path = w.root / (arm + ".joblib")
            assert digest(path) == arms[arm]["sha256"]
            m = joblib.load(path)
            if arm == "AutoGluon":
                m.model = TabularPredictor.load(m.path, verbosity=0)
                m.model.persist(models="best")
            p = predict(w, m, w.val)
            assert np.isclose(w.metric_fn(y, p), arms[arm]["validation"], rtol=1e-5)
            w.finalists[arm] = m
            if w.reg:
                high = y >= np.quantile(y, 0.75)
                slices[arm] = float(np.abs(p[high] - y[high]).mean())
            else:
                label = w.classes[(p >= 0.5).astype(int)] if len(w.classes) == 2 else p
                slices[arm] = float(max(np.mean(label[y == c] != c) for c in w.classes))
        w.write("slices.json", slices)
        w.write(
            "frozen.json",
            dict(
                models={k: v["sha256"] for k, v in arms.items()},
                holdout=read(w.root, csv.checks.GUARD)["test_fingerprint"],
                metric=w.metric,
            ),
        )
        w.chart(
            13,
            "Upper-quartile MAE" if w.reg else "Worst class error",
            slices,
            "Validation tail errors identify weaknesses. Models and decisions remain frozen for joint evaluation.",
        )
        return str(slices)
    if step == 14:
        assert digest(w.args.csv) == w.source_hash
        w.clean = csv.load(w.args).dropna(subset=[w.y]).reset_index(drop=True)
        _, _, test = w.partition()
        del w.clean

        def joint(X):
            pred = []
            for k, m in w.finalists.items():
                start = time.perf_counter()
                pred.append(predict(w, m, X))
                arms[k]["predict_ms_1k"] = 1e6 * (time.perf_counter() - start) / len(X)
            return np.column_stack(pred)

        def paired(y, p):
            for i, k in enumerate(ARMS):
                col = p[:, i]
                arms[k]["test"] = w.metric_fn(y, col)
                if not w.reg:
                    labels = w.classes[(col >= 0.5).astype(int)] if len(w.classes) == 2 else col
                    arms[k]["accuracy"] = float(accuracy_score(y, labels))
            w.write("joint-results.json", arms)
            return arms["v1.2"]["test"]

        paired.__name__ = w.metric
        guard.final_test(
            joint, test, target=w.y, metric_fn=paired, state_dir=w.root, pipeline_md=w.logfile
        )
        w.chart(
            14,
            "Locked " + w.metric,
            {k: v["test"] for k, v in arms.items()},
            "One shared test pass for the frozen methods. Test results do not update the selection.",
        )
        return "One joint evaluation, metrics in joint-results.json."
    if step == 15:
        sizes = {k: (w.root / (k + ".joblib")).stat().st_size / 1024 for k in arms}
        sizes["AutoGluon"] += (
            sum(f.stat().st_size for f in (w.root / "ag").rglob("*") if f.is_file()) / 1024
        )
        w.chart(
            15,
            "Local artifact KiB",
            sizes,
            "Reloaded each frozen predictor and verified its validation metric. The AutoGluon size includes its directory.",
        )
        return "Local reload verification complete. No live service deployed."
    values = {k: v["predict_ms_1k"] for k, v in arms.items()}
    w.chart(
        16,
        "Prediction ms per 1,000 rows",
        values,
        "Single batch prediction cost including transforms. Small batches include fixed overhead.",
    )
    text = "Watch distribution shifts and missing inputs, measure labeled performance per batch and investigate sustained degradation before a new study with fresh test data."
    (w.root / "monitoring.md").write_text(text)
    del w.finalists
    return text
