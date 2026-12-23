"""Pinned public inputs and predeclared split units for the four-policy comparison."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import mlpipeline_guard as guard

SOURCES = {
    "abalone": ("1/abalone", "abalone.data", "rings", "shell rings from measurements before counting",
                "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4"),
    "airfoil": ("291/airfoil+self+noise", "airfoil_self_noise.dat", "sound",
                "scaled sound pressure in dB at a specified frequency before a tunnel measurement",
                "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c"),
    "concrete": ("165/concrete+compressive+strength", "Concrete_Data.xls", "strength",
                 "compressive strength in MPa at a specified age before destructive testing",
                 "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"),
    "mpg": ("9/auto+mpg", "auto-mpg.data", "mpg", "city-cycle miles per gallon of later model years given vehicle specifications",
            "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003"),
    "wine": ("186/wine+quality", "winequality-red.csv", "quality",
             "red wine quality points from laboratory measures before sensory grading",
             "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
}
ARMS = ("original", "execution", "reflection", "planned")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def get(path):
    return json.loads(path.read_text())


def load(base, name):
    slug, member, target, _, checksum = SOURCES[name]
    path = base / "raw" / (slug.split("/")[0] + ".zip")
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected UCI archive for {name}")
    with ZipFile(path) as z:
        stream = io.BytesIO(z.read(member))
    if name == "concrete":
        df = pd.read_excel(stream, engine="xlrd")
        df.columns = "cement slag ash water plasticizer coarse fine age strength".split()
    elif name == "airfoil":
        df = pd.read_csv(stream, sep="\t", names="frequency angle chord velocity thickness sound".split())
    elif name == "mpg":
        df = pd.read_csv(stream, sep=r"\s+", na_values=["?"],
                         names="mpg cylinders displacement power weight acceleration year origin name".split())
        df["year"] = pd.to_datetime(df.year + 1900, format="%Y")
    elif name == "abalone":
        df = pd.read_csv(stream, names="sex length diameter height whole shucked viscera shell rings".split())
    else:
        df = pd.read_csv(stream, sep=";")
    assert df[target].notna().all()
    return df


def table(name, raw):
    target = SOURCES[name][2]
    frame = raw.drop(columns=["name"], errors="ignore").drop_duplicates().reset_index(drop=True)
    if name != "mpg":
        omit = {"airfoil": ["frequency", "thickness"], "concrete": ["age"]}.get(name, [])
        keys = frame.drop(columns=[target, *omit])
        frame["group"] = pd.util.hash_pandas_object(keys, index=False).astype(str)
    return frame


def split_keys(name):
    return dict(time_col="year" if name == "mpg" else None,
                group_col=None if name == "mpg" else "group", target=SOURCES[name][2])


def preview(name, frame):
    # Reproduce only the training membership for inspection. No fitting or holdout analysis.
    n = len(frame)
    k = round(n * .2)
    if name == "mpg":
        idx = guard._time_indices(frame, "year", n-2*k, k, None)[0]
    else:
        idx = guard._group_indices(frame, "group", k, k, np.random.default_rng(42))[0]
    return frame.iloc[np.sort(idx)].reset_index(drop=True)


def log(root, line):
    with (root / "PIPELINE.md").open("a") as stream:
        stream.write(line + "\n")


def step(root, num, message):
    path = root / "PIPELINE.md"
    previous = path.read_text()
    key = f"- [ ] {num:02d}"
    assert key in previous
    path.write_text(previous.replace(key, f"- [x] {num:02d} {message}"))


def chart(root, num, title, items, explanation):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    bars = ax.barh(list(items), list(items.values()), color="#197c73")
    ax.bar_label(bars, fmt="%.4g", padding=3)
    ax.set_xlim(0, max(items.values()) * 1.22 or 1)
    ax.set_title(title)
    guard.fig(num, title, fig, explanation, root)


def inspect(root, name, base):
    raw = load(base, name)
    frame = table(name, raw)
    train = preview(name, frame)
    keys = split_keys(name)
    guard.profile(train, state_dir=root, **keys)
    p = get(root / "data_profile.json")
    target = keys["target"]
    meta = dict(rows=len(raw), columns=len(raw.columns), missing=int(raw.isna().sum().sum()),
                duplicates=int(raw.duplicated().sum()), preview=len(train), usable=len(frame),
                types=raw.dtypes.astype(str).to_dict(), suspects=p["leakage_suspects"])
    write(root / "inspection.json", meta)
    step(root, 1, f"Inspected {len(raw)} × {len(raw.columns)} raw values, {meta['missing']} missing cells, "
         f"{meta['duplicates']} exact duplicates. Training preview {len(train)} rows. Suspects {meta['suspects']}.")
    guard.eda_figures(train.drop(columns="group", errors="ignore"), target=target,
                      time_col=keys["time_col"], state_dir=root)
    corr = train.corr(numeric_only=True)[target].drop(target).dropna().sort_values(key=abs, ascending=False)
    summary = dict(n=len(train), target=target, quantiles=train[target].quantile([.1, .5, .9]).tolist(),
                   correlations=corr.round(3).to_dict(), missing=int(train.isna().sum().sum()))
    write(root / "eda.json", summary)
    step(root, 2, f"Training data only. {corr.index[0]} has correlation {corr.iloc[0]:.3f} with {target}. "
         "Compare regularized linear predictions with a nonlinear response. Inspect both tails for bias.")
    print(name, meta, summary, flush=True)


def define(root, name):
    p = get(root / "data_profile.json")
    assert not p["leakage_suspects"]
    keys = split_keys(name)
    inputs = [c for c in p["columns"] if c not in (keys["target"], "group")]
    contract = dict(**keys, unit=SOURCES[name][3], horizon="before measuring the outcome",
                    available_information=", ".join(inputs), metric="mae", direction="min",
                    leakage_resolutions={}, seed=42)
    write(root / "contract.json", contract)
    chart(root, 3, "Proposed allocation (%)", {"Train": 60, "Validation": 20, "Test": 20},
          "Keep entire groups or model years together. Counts may differ from these target proportions.")
    step(root, 3, f"Predict {contract['unit']}. Minimize absolute error on unseen observations. "
         "See contract.json for allowed inputs and protocol.md for the comparison.")


def gate(root, letter, reason):
    from datetime import date
    import mlpipeline_checks as checks
    num = dict(A=3, B=8, C=12, D=16)[letter]
    ledger = (root / "PIPELINE.md").read_text()
    assert f"Gate {letter}: approved" not in ledger
    assert all(f"- [x] {i:02}" in ledger for i in range(1, num+1))
    earlier = {k: get(root / f"gate-{k}.json") for k in "ABCD" if k < letter}
    if letter in "AB":
        hashes = checks.verify(root, dict(gates=earlier, step=num, frozen=None))
    else:
        for files in earlier.values():
            assert checks.snapshot(root, files) == files
        assert not checks.gate_problems(letter, root, ledger)
        checks.verify_split(root, get(root / "contract.json"), tested=letter == "D")
        hashes = checks.snapshot(root, ["03_model.py", "trials.json", "baseline.json"] if letter == "C"
                                 else ["04_eval.py", "monitoring.md", "results.json", checks.RECEIPT])
    write(root / f"gate-{letter}.json", hashes)
    log(root, f"- Gate {letter}: approved {date.today()} (AI review under delegation). {reason}")
