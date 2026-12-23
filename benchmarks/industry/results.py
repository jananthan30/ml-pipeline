"""Validate one-use receipts and build an aggregate release from completed studies."""

import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from tasks import TASKS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


OUT = Path(__file__).resolve().parent
ROWS = []


def emit():
    for n, (source, target) in TASKS.items():
        root = Path("studies") / n / "ml_pipeline"

        def read(file):
            return json.loads((root / (file + ".json")).read_text())

        s = read("D")
        receipt = read(".test_used")
        split = read(".guard_state")
        arms = s["arms"]
        assert split["test_touches"] == 1
        assert receipt["test_fingerprint"] == split["test_fingerprint"] == read("frozen")["holdout"]
        assert (
            receipt["score"] == arms["v1.2"]["test"] and len(arms) == 7 and read("joint-results") == arms
        )
        assert len(list(root.glob("0[1-4]_*.py"))) == 4
        assert set(range(1, 17)) <= {int(f.name[:2]) for f in (root / "figures").glob("*.png")}
        for stage in "ABC" if "--review" in sys.argv else "ABCD":
            assert read("gate-" + stage)["evidence"] == digest(root / (stage + ".json"))
        assert digest(Path("data") / (n + ".csv")) == s["sha256"]
        assert all(np.isfinite(a["test"]) and a["seconds"] > 0 for a in arms.values())
        if "--review" in sys.argv:
            print(
                n,
                receipt["metric"],
                round(arms["v1.1"]["test"], 5),
                round(receipt["score"], 5),
                split["test_touches"],
            )
            continue
        ROWS.append(
            dict(
                dataset=n,
                source=source,
                target=target,
                metric=receipt["metric"],
                task=s["task"],
                input_sha256=s["sha256"],
                test_fingerprint=receipt["test_fingerprint"],
                touches=split["test_touches"],
                split=s["split"],
                features=s["features"],
                arms=arms,
                search=s["search"],
                baseline=s["baseline"],
                gates={g: read("gate-" + g)["decision"] for g in "ABCD"},
            )
        )
    if "--review" in sys.argv:
        return
    assert len(ROWS) == 30
    rng = np.random.default_rng(17)
    summary = {}

    def interval(x, fn=np.median):
        a = np.asarray(x)
        draws = rng.integers(0, len(a), size=(10000, len(a)))
        return [float(fn(a)), *np.quantile(fn(a[draws], axis=1), [0.025, 0.975]).tolist()]

    for method in ROWS[0]["arms"]:
        A = [row["arms"]["v1.2"] for row in ROWS]
        B = [row["arms"][method] for row in ROWS]
        diff = [
            (a["test"] - b["test"]) * (-1 if row["metric"] == "mae" else 1)
            for a, b, row in zip(A, B, ROWS)
        ]
        signs = np.where(np.abs(diff) <= 1e-8, 0, np.sign(diff))
        record = dict(
            wins=int(sum(signs > 0)),
            ties=int(sum(signs == 0)),
            losses=int(sum(signs < 0)),
            win_share=interval(0.5 + 0.5 * signs, np.mean),
            seconds_median=float(np.median([b["seconds"] for b in B])),
            total_seconds=sum(b["seconds"] for b in B),
            relative_time=interval([a["seconds"] / b["seconds"] for a, b in zip(A, B)]),
            accuracy=interval([b["accuracy"] for b in B if "accuracy" in b], np.mean),
            paired_accuracy=interval(
                [a["accuracy"] - b["accuracy"] for a, b in zip(A, B) if "accuracy" in b], np.mean
            ),
            relative_mae=interval(
                [a["test"] / b["test"] for a, b, r in zip(A, B, ROWS) if r["metric"] == "mae"]
            ),
            by_metric={},
        )
        for m in ("mae", "average_precision", "macro_f1"):
            group = [i for i, r in enumerate(ROWS) if r["metric"] == m]
            record["by_metric"][m] = dict(
                n=len(group), wtl=[int(sum(signs[group] == v)) for v in (1, 0, -1)]
            )
        summary[method] = record
        print(
            method,
            record["wins"],
            record["ties"],
            record["losses"],
            "secs",
            round(record["seconds_median"], 4),
            round(record["total_seconds"], 2),
            "time ratio",
            np.round(record["relative_time"], 2),
            "acc",
            round(record["accuracy"][0], 4),
            "net",
            np.round(record["paired_accuracy"], 4),
        )
    env = {
        k: version(k)
        for k in [
            "marimo",
            "numpy",
            "scipy",
            "pandas",
            "scikit-learn",
            "joblib",
            "catboost",
            "lightgbm",
            "xgboost",
            "flaml",
            "autogluon.tabular",
            "pyarrow",
            "psutil",
            "matplotlib",
            "threadpoolctl",
        ]
    }
    data = dict(
        environment=dict(
            python=platform.python_version(),
            arch=platform.machine(),
            platform=platform.system(),
            versions=env,
        ),
        summary=summary,
        tasks=ROWS,
        gates={g: read("gate-" + g)["reason"] for g in "ABCD"},
    )
    (OUT / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (OUT / "requirements.txt").write_text("".join(f"{k}=={v}\n" for k, v in env.items()))


def page():
    data = json.loads((OUT / "results.json").read_text())
    template = (OUT / "page.html").read_text()
    rendered = template.replace(
        "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )
    (OUT.parent.parent / "docs" / "industry.html").write_text(rendered)


if __name__ == "__main__":
    if "--page" not in sys.argv:
        emit()
    if "--review" not in sys.argv:
        page()
