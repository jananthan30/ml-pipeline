"""Validation-only error review and a single joint evaluation of all four winners."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mlpipeline_checks as checks
from datasets import ARMS, SOURCES, chart, get, guard, step, write
from models import development, score
from prepare import features


def selected(root):
    result = {}
    for arm, row in get(root / "trials.json").items():
        path = root / "arms" / arm / row["best"]["path"]
        assert checks.digest(path) == row["best"]["digest"]
        result[arm] = joblib.load(path)
    return result


def analyze(root):
    assert (root / "gate-C.json").is_file()
    rows = get(root / "trials.json")
    _, (x, y) = development(root)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    report = {}
    for ax, (arm, model) in zip(axes.flat, selected(root).items()):
        pred = model.predict(x)
        metrics = score(y, pred)
        assert abs(metrics["mae"] - rows[arm]["best"]["score"]) < 1e-9
        i = int(np.argmax(abs(pred-y)))
        groups = np.array_split(np.argsort(pred), 8)
        actual = [float(y[j].mean()) for j in groups]
        means = [float(pred[j].mean()) for j in groups]
        ax.plot(means, actual, "o-", color="#007970")
        bounds = [min(means+actual), max(means+actual)]
        ax.plot(bounds, bounds, "--", color="#746e60")
        ax.set_title(arm)
        report[arm] = dict(validation=metrics, worst_observed=float(y[i]), worst_predicted=float(pred[i]),
                           prediction_bins=means, observed_bins=actual)
    fig.supxlabel("Mean prediction by validation bin")
    fig.supylabel("Mean observed outcome")
    guard.fig(13, "calibration", fig,
              "The diagonal indicates agreement in eight prediction bins. Departures indicate systematic errors.", root)
    write(root / "errors.json", report)
    m = report["planned"]["validation"]
    step(root, 13, f"Reloaded the winners and checked worst misses, calibration and tails. Planned bias in low "
         f"and high observed quartiles {m['low_bias']:.3f} and {m['high_bias']:.3f}. "
         "Selection on extreme observed targets can itself exaggerate apparent shrinkage.")
    files = ["contract.json", "trials.json", "errors.json", "04_eval.py", ".guard_state.json",
             "scoring.py", "models.py", "prepare.py", "datasets.py", "guard.py"]
    files.extend(f"arms/{arm}/{row['best']['path']}" for arm, row in rows.items())
    write(root / "freeze.json", checks.snapshot(root, files))


def paired(units):
    counts = units["n"].to_numpy()
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(counts), size=(2000, len(counts)))
    n = counts[idx].sum(axis=1)
    out = {}
    for arm in ARMS[:-1]:
        diff = (units["planned"]-units[arm]).to_numpy()
        draws = diff[idx].sum(axis=1) / n
        out[arm] = dict(delta=float(diff.sum()/counts.sum()), ci=np.quantile(draws, [.025, .975]).tolist())
    return out


def final(root):
    for name in SOURCES:
        study = root.parents[1] / name / "ml_pipeline"
        frozen = get(study / "freeze.json")
        assert checks.snapshot(study, frozen) == frozen
    assert not (root / checks.RECEIPT).exists()
    target = get(root / "contract.json")["target"]
    winners = selected(root)
    unit = "year" if root.parent.name == "mpg" else "group"
    holdout = pd.read_pickle(root / "holdout.pkl")
    def predict(frame):
        x = features(frame, target)
        return np.column_stack([winners[k].predict(x) for k in ARMS])

    def planned_minus_reflection(y, preds):
        assert preds.shape == (len(y), len(ARMS)) and np.isfinite(preds).all()
        test = {a: score(y, preds[:, i]) for i, a in enumerate(ARMS)}
        errors = pd.DataFrame(abs(preds-y[:, None]), columns=ARMS)
        errors["n"] = 1
        units = errors.groupby(holdout[unit].to_numpy(), sort=False).sum().reset_index(drop=True)
        units.to_csv(root / "errors_by_unit.csv", index=False)
        result = dict(test=test, paired=paired(units), n=len(y), units=len(units))
        write(root / "results.json", result)
        return result["paired"]["reflection"]["delta"]

    guard.final_test(predict, holdout, target=target, metric_fn=planned_minus_reflection,
                     state_dir=root, pipeline_md=root/"PIPELINE.md")


def finish(root):
    receipt = get(root / checks.RECEIPT)
    result = get(root / "results.json")
    assert receipt["score"] == result["paired"]["reflection"]["delta"]
    scores = {a: r["mae"] for a, r in result["test"].items()}
    chart(root, 14, "Held-out MAE", scores,
          "All four winners were evaluated together. No candidate changed after the freeze.")
    step(root, 14, f"One joint test across {result['n']} rows in {result['units']} units. "
         + ", ".join(f"{k} {v:.5f}" for k, v in scores.items()) + ".")
    step(root, 15, "Deployment intentionally skipped. No production changes.")
    triggers = {k: round(v["best"]["score"] * 1.2, 5) for k, v in get(root / "trials.json").items()}
    chart(root, 16, "Proposed MAE alerts", triggers,
          "Alert at 120% of each validation error in two consecutive batches. These thresholds are proposals.")
    (root / "monitoring.md").write_text(
        "Check missingness, feature and prediction distributions and outcome ranges by batch. "
        "Review drift if any input missing rate rises by five percentage points or MAE exceeds "
        "120% of the corresponding validation error for two consecutive labeled batches of at least "
        "100 observations. Start again at inspection with new, independent holdout units. "
        "No live monitor or retraining job was started.\n")
    step(root, 16, "Documented input and error alerts. Any retraining needs a new study and independent data.")
    write(root / "done.json", dict(complete=True))
