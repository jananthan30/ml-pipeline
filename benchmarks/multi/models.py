"""Allow-listed estimators and validation diagnostics."""
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from datasets import chart, get, step, write
from prepare import features, transformer


def estimator(code, width):
    if code == "dummy":
        return DummyRegressor()
    if code == "simple":
        return Ridge(alpha=1.)
    if code.startswith("B"):
        iterations, leaves, size = dict(B0=(100, 15, 20), B1=(180, 15, 8),
                                       B2=(160, 15, 10), B3=(150, 7, 20))[code]
        return HistGradientBoostingRegressor(max_iter=iterations, max_leaf_nodes=leaves,
            min_samples_leaf=size, loss="absolute_error" if code == "B2" else "squared_error",
            learning_rate=.08, l2_regularization=1, early_stopping=False, random_state=42)
    if code.startswith("F"):
        cls = RandomForestRegressor if code == "F3" else ExtraTreesRegressor
        return cls(n_estimators=80, min_samples_leaf=dict(F1=1, F2=4, F3=2)[code],
                   max_features=.8 if code == "F2" else 1., random_state=42, n_jobs=1)
    if code.startswith("K"):
        return TransformedTargetRegressor(regressor=SVR(C=dict(K1=10, K2=3, K3=30)[code],
            gamma=.3 / width if code == "K2" else "scale"), transformer=StandardScaler())
    return make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge(alpha=dict(P1=10, P2=100)[code]))


def development(root):
    target = get(root / "contract.json")["target"]
    def xy(key):
        df = pd.read_pickle(root / f"{key}.pkl")
        return features(df, target), df[target].to_numpy()
    return xy("train"), xy("val")


def score(y, pred):
    e = pred - y
    low, high = np.quantile(y, [.25, .75])
    return dict(mae=float(np.mean(abs(e))), rmse=float(np.sqrt(np.mean(e**2))),
                bias=float(e.mean()), low_bias=float(e[y <= low].mean()), high_bias=float(e[y >= high].mean()))


def fit(root, code, destination=None):
    assert (root / "gate-B.json").exists() and not (root / "gate-C.json").exists()
    (x, y), (vx, vy) = development(root)
    model = make_pipeline(transformer(x), estimator(code, get(root / "prepared.json")["encoded"]))
    start = monotonic()
    model.fit(x, y)
    seconds = monotonic() - start
    pred = model.predict(vx)
    if destination:
        joblib.dump(model, destination, compress=3)
    return dict(validation=score(vy, pred), training_mae=score(y, model.predict(x))["mae"],
                seconds=round(seconds, 5))


def baselines(root):
    refs = {k: fit(root, k)["validation"]["mae"] for k in ("dummy", "simple")}
    chart(root, 9, "Reference validation MAE", refs,
          "Compare each trial against the training mean and a scaled ridge regression. Lower is better.")
    step(root, 9, f"Validation MAE for mean {refs['dummy']:.4f} and ridge {refs['simple']:.4f}.")
    write(root / "baseline.json", dict(**refs, split="validation", metric="mae"))
