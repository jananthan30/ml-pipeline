"""Steps 4–8. The same transformations are part of each serialized estimator."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from datasets import (chart, get, guard, load, log, preview, split_keys, step, table, write)


def features(frame, target):
    x = frame.drop(columns=["group", target], errors="ignore").copy()
    if "year" in x:
        x["year"] = x.year.dt.year
        x["origin"] = x.origin.astype(str)
    return x


def transformer(x):
    cats = x.select_dtypes(exclude="number").columns.tolist()
    nums = x.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)
    ])


def prepare(root):
    assert (root / "gate-A.json").exists()
    name = root.parent.name
    raw = load(root.parents[2], name)
    frame = table(name, raw)
    keys = split_keys(name)
    y = keys["target"]
    assert frame[y].notna().all() and not frame.duplicated().any()
    assert not np.isinf(frame.select_dtypes("number")).any().any()
    chart(root, 4, "Rows retained", {"Raw": len(raw), "After deduplication": len(frame)},
          "One copy per distinct observation remains. Missing numeric predictors use training medians later.")
    step(root, 4, f"Removed {len(raw)-len(frame)} identical records. {len(raw)} → {len(frame)}. "
         "No missing labels or infinite measurements. No outlier filtering.")
    unit = "year" if name == "mpg" else "group"
    chart(root, 5, "Split units", {"Records": len(frame), "Distinct units": frame[unit].nunique()},
          "Keep related observations together. Split keys and vehicle names cannot become identifiers in the model.")
    step(root, 5, f"One record per measurement. {frame[unit].nunique()} distinct split units, no joins. "
         "No units are converted. Origin is a category and vehicle name is excluded where present.")
    train, val, test = guard.split(frame, **keys, state_dir=root, seed=42)
    assert train.equals(preview(name, frame))
    sizes = dict(train=len(train), validation=len(val), test=len(test))
    for label, part in zip(("train", "val", "holdout"), (train, val, test)):
        part.to_pickle(root / f"{label}.pkl")
    del test
    chart(root, 6, "Recorded split", sizes, "Validation selects candidates. The final partition is fingerprinted and sealed.")
    step(root, 6, f"Guard split by {unit}. {sizes}. Training membership matches the EDA preview.")
    x = features(train, y)
    assert set(x) == set(get(root / "contract.json")["available_information"].split(", "))
    chart(root, 7, "Predictor types", {"Numeric": x.select_dtypes("number").shape[1],
                                        "Categorical": x.select_dtypes(exclude="number").shape[1]},
          "Keep measured inputs, convert model year to its numeric value and one-hot encode categories where present.")
    step(root, 7, f"{len(x.columns)} allowed predictors. No test-derived or target-derived input.")
    prep = transformer(x)
    transformed = prep.fit_transform(x)
    assert np.isfinite(transformed).all() and np.isfinite(prep.transform(features(val, y))).all()
    chart(root, 8, "Transformed columns", {"Before": x.shape[1], "After": transformed.shape[1]},
          "A training-only median, scale and category vocabulary produce finite development inputs.")
    step(root, 8, "Verified training-only transformations on development sets. Each fit wraps preprocessing.")
    log(root, f"""
Model rationale:
- traits: small tabular regression, {len(train)} training rows, split by {unit}. Treat ordered scores as numeric where applicable.
- baseline: training mean and L2 regularized linear regression
- candidates: boosted and randomized trees, kernel regression and quadratic ridge for nonlinear effects
- ruled out: neural nets and large searches given sample size, identifiers and row shuffles across groups or years
- metric: MAE in outcome units, also report RMSE and residual bias
""")
    write(root / "prepared.json", dict(sizes=sizes, features=list(x), encoded=transformed.shape[1],
                                       training_units=train[unit].nunique(), validation_units=val[unit].nunique()))
