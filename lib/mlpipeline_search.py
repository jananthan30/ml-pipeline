"""Bounded, training-only portfolio. The caller owns the untouched validation set."""

from __future__ import annotations

import importlib
import time

import numpy as np
from sklearn import metrics
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


class Interactions(TransformerMixin, BaseEstimator):
    """At most six numeric pair products, plus missing indicators. Learn schema per fold."""

    def fit(self, X, y=None):
        numeric = X.select_dtypes(include="number")
        self.columns_ = list(numeric.columns[:4])
        self.missing_ = [c for c in X if X[c].isna().any()][:16]
        return self

    def transform(self, X):
        result = X.copy()
        for i, c in enumerate(self.columns_):
            for j, d in enumerate(self.columns_[:i]):
                result[f"__cross_{i}_{j}"] = (X[c] * X[d]).replace([np.inf, -np.inf], np.nan)
        for i, c in enumerate(self.missing_):
            result[f"__missing_{i}"] = X[c].isna().astype(float)
        return result


def folds(w, count):
    df = w.train
    a = w.args
    if a.time:
        t = df[a.time]
        times = np.sort(t.unique())
        if len(times) < 3:
            return
        for left, right in TimeSeriesSplit(n_splits=min(len(times) - 1, count)).split(times):
            use = t.isin(times[left])
            check = t.isin(times[right])
            if a.group:
                use &= ~df[a.group].isin(df.loc[check, a.group])
            yield np.flatnonzero(use), np.flatnonzero(check)
    elif a.group:
        groups = df[a.group]
        if groups.nunique() >= 2:
            yield from GroupKFold(min(count, groups.nunique())).split(df, groups=groups)
    elif w.reg:
        if len(df) >= count:
            yield from KFold(count, shuffle=True, random_state=17).split(df)
    else:
        n = min(count, int(df[w.y].value_counts().min()))
        if n >= 2:
            yield from StratifiedKFold(n, shuffle=True, random_state=17).split(df, df[w.y])


def engines():
    available = ["extra trees"]
    for lib in ("lightgbm", "catboost", "xgboost"):
        try:
            importlib.import_module(lib)
        except (ImportError, OSError):
            continue
        available.append(lib)
    return available


def tree(name, reg, rounds=64, depth=5, threads=1):
    if name == "extra trees":
        cls = ExtraTreesRegressor if reg else ExtraTreesClassifier
        return cls(
            n_estimators=rounds, min_samples_leaf=2 if depth == 5 else 4, random_state=17, n_jobs=threads
        )
    if name == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        cls = CatBoostRegressor if reg else CatBoostClassifier
        return cls(
            iterations=rounds,
            depth=depth,
            learning_rate=0.1,
            thread_count=threads,
            random_seed=17,
            verbose=False,
            allow_writing_files=False,
        )
    kwargs = dict(n_estimators=rounds, max_depth=depth, random_state=17, n_jobs=threads, learning_rate=0.1)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        cls = LGBMRegressor if reg else LGBMClassifier
        return cls(**kwargs, num_leaves=min(31, 2**depth), verbosity=-1, force_col_wise=True)
    from xgboost import XGBClassifier, XGBRegressor

    cls = XGBRegressor if reg else XGBClassifier
    return cls(**kwargs, tree_method="hist")


def temper(p, t):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1) ** (1 / t)
    return p / p.sum(axis=1, keepdims=True)


class Portfolio(BaseEstimator):
    def __init__(self, models, classes, temperature):
        self.models, self.classes, self.temperature = models, classes, temperature
        self.classes_ = classes

    def fit(self, X, y=None):
        raise RuntimeError("Portfolio is frozen. Start a new search to retrain.")

    def predict_proba(self, X):
        return temper(np.mean([m.predict_proba(X) for m in self.models], axis=0), self.temperature)

    def predict(self, X):
        if self.classes is None:
            return np.mean([m.predict(X).reshape(-1) for m in self.models], axis=0)
        return self.classes[self.predict_proba(X).argmax(axis=1)]

    def __sklearn_is_fitted__(self):
        return bool(self.models)


def search(w):
    from mlpipeline_csv import transform

    best = w.args.mode == "best"
    limit = w.args.seconds or (60 if best else 8)
    threads = w.args.threads
    available = engines()
    start = time.monotonic()
    X = w.train[w.features]
    classes = None if w.reg else w.classes
    y = w.train[w.y].to_numpy()
    if not w.reg:
        y = np.searchsorted(classes, y)
    plan = [
        (i, j)
        for i, j in folds(w, 5 if best else 3)
        if len(i) > 1 and (w.reg or (len(np.unique(y[i])) == len(classes) and len(np.unique(y[j])) > 1))
    ]
    stops = []
    log = []
    scores = []

    def pipeline(spec, frame):
        name, rounds, depth, expand = spec
        ops = []
        pre = clone(w.pre)
        if expand:
            op = Interactions().fit(frame)
            new = op.transform(frame)
            pre = transform(new, new.columns)
            ops.append(op)
        return make_pipeline(*ops, pre, tree(name, w.reg, rounds, depth, threads))

    def score(actual, p):
        if w.reg:
            return -metrics.mean_absolute_error(actual, p)
        if len(classes) == 2:
            return metrics.average_precision_score(actual == w.pos, p[:, w.pos])
        return metrics.f1_score(
            actual, p.argmax(axis=1), labels=np.arange(len(classes)), average="macro", zero_division=0
        )

    def trial(spec):
        values = []
        ps = []
        for i, j in plan:
            if time.monotonic() - start >= limit:
                stops.append("time budget")
                return
            m = pipeline(spec, X.iloc[i]).fit(X.iloc[i], y[i])
            p = m.predict(X.iloc[j]).reshape(-1) if w.reg else m.predict_proba(X.iloc[j])
            ps.append(p)
            values.append(float(score(y[j], p)))
            if len(values) >= 2 and len(values) < len(plan) and scores:
                incumbent = max(scores, key=lambda s: s[0])
                if all(v < b for v, b in zip(values, incumbent[3])) and np.mean(values) < np.mean(
                    incumbent[3][: len(values)]
                ) - 0.05 * max(0.1, abs(incumbent[0])):
                    stops.append(f"{spec[0]} stopped after {len(values)} losing folds")
                    return
        pooled = np.concatenate(ps)
        quality = float(score(truth, pooled))
        scores.append((quality, spec, pooled, values))
        log.append(
            dict(
                spec=spec,
                folds=values,
                utility=quality,
                standard_error=float(np.std(values) / np.sqrt(len(values))),
            )
        )

    with threadpool_limits(limits=threads):
        if plan:
            truth = np.concatenate([y[j] for _, j in plan])
            for name in available:
                trial((name, 48, 5, False))
            leaders = sorted(scores, key=lambda t: -t[0])[: 2 if best else 1]
            for _, spec, _, _ in leaders:
                trial((spec[0], 96, 3, True))
                if best:
                    trial((spec[0], 144, 7, False))
        temperature = 1.0
        calibration = {}
        if scores:
            scores.sort(key=lambda t: -t[0])
            quality, spec, p, _ = scores[0]
            chosen = [spec]
            if len(scores) > 1:
                blend = (p + scores[1][2]) / 2
                if score(truth, blend) > quality + 1e-8:
                    chosen.append(scores[1][1])
                    p = blend
            if w.reg:
                calibration["oof_abs_error_p90"] = float(np.quantile(np.abs(truth - p), 0.9))
            else:

                def loss(t):
                    return metrics.log_loss(truth, temper(p, t), labels=np.arange(len(classes)))

                temperature = min([1.0, 0.8, 1.25, 1.6], key=loss)
                calibration = dict(oof_log_loss=loss(1.0), scaled_log_loss=loss(temperature))
        else:
            chosen = [("extra trees", 48, 5, False)]
            stops.append("insufficient folds or time, using fixed trees")
        models = [pipeline(spec, X).fit(X, y) for spec in chosen]
    report = dict(
        mode=w.args.mode,
        engines=available,
        threads=threads,
        search_seconds=limit,
        elapsed=time.monotonic() - start,
        fold_count=len(plan),
        trials=log,
        stops=stops,
        selected=chosen,
        temperature=temperature,
        calibration=calibration,
    )
    return make_pipeline(Portfolio(models, classes, temperature)), report


def uncertainty(w):
    """Validation diagnostics only. The chosen model has already seen selection pressure."""
    y = w.val[w.y].to_numpy()
    p = w.predict(w.best, w.val)
    rng = np.random.default_rng(17)
    values = []
    if not w.args.time:
        if w.args.group:
            groups = list(w.val.groupby(w.args.group).indices.values())
        else:
            groups = None
        for _ in range(200):
            if groups is None:
                idx = rng.integers(0, len(y), len(y))
            else:
                idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            if w.metric == "average_precision" and len(np.unique(y[idx])) < 2:
                continue
            values.append(w.metric_fn(y[idx], p[idx]))
    result = dict(
        split="validation",
        metric=w.metric,
        resamples=len(values),
        interval_95=np.quantile(values, [0.025, 0.975]).tolist() if values else None,
        note="Descriptive after selection. Time splits omit the exchangeable bootstrap.",
    )
    if w.reg:
        result["absolute_error_p90"] = float(np.quantile(abs(y - p), 0.9))
    else:
        prob = w.best.predict_proba(w.val[w.features])
        result["log_loss"] = float(metrics.log_loss(y, prob, labels=w.classes))
        if len(w.classes) == 2:
            result["brier"] = float(metrics.brier_score_loss(y == w.positive, prob[:, w.pos]))
    return result
