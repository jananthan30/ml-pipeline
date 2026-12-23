"""Validate the published scorecard with only Python's standard library."""
import csv
import sys
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def verify(data):
    rows = data["arms"]
    assert [row["arm"] for row in rows] == ["original", "execution", "reflection"]
    assert data["counts"] == [10821, 2182, 4376]
    assert sum(row["usage"]["calls"] for row in rows) == 10
    for row in rows:
        trials = row["trials"]
        assert len(trials) == 4
        assert len({json.dumps(t["config"], sort_keys=True) for t in trials}) == 4
        assert trials[0]["validation"] == rows[0]["trials"][0]["validation"]
        best = min(trials, key=lambda t: t["validation"]["mae"])
        assert best["trial"] == row["selected"]
        assert best["validation"]["mae"] == row["validation_mae"]
        assert all(math.isfinite(row["test"][m]) for m in ["mae", "rmse", "peak_mae", "offday_mae"])
        assert row["test"]["rmse"] >= row["test"]["mae"] > 0
    paired = data["paired"]
    point = rows[2]["test"]["mae"] - rows[1]["test"]["mae"]
    assert abs(point - paired["difference"]) < 0.00002
    assert paired["ci95"][0] <= point <= paired["ci95"][1]
    assert paired["replicates"] == 2000 and paired["block_days"] == 7
    with (ROOT / "daily-errors.csv").open() as f:
        days = list(csv.DictReader(f))
    assert len(days) == 184
    hours = [int(d["hours"]) for d in days]
    assert sum(hours) == 4376 and data["guard"]["touches"] == 1
    for row in rows:
        observed = math.fsum(float(d[row["arm"]]) for d in days) / sum(hours)
        assert abs(observed - row["test"]["mae"]) < 0.000006
    if "--interval" in sys.argv:
        import numpy as np
        starts = np.random.default_rng(42).integers(0, len(days)-6, size=(2000, 27))
        ix = (starts[:, :, None]+np.arange(7)).reshape(2000, -1)[:, :len(days)]
        diff = np.array([float(d["reflection"])-float(d["execution"]) for d in days])
        draws = diff[ix].sum(axis=1) / np.asarray(hours)[ix].sum(axis=1)
        interval = np.quantile(draws, [.025, .975])
        assert np.allclose(interval, paired["ci95"], atol=1e-9, rtol=0)
        print("Paired 95% interval", interval)
    print("Scorecard verified: 3 workflows, 12 trials, 1 joint evaluation.")

if __name__ == "__main__":
    verify(json.loads((ROOT / "results.json").read_text()))
