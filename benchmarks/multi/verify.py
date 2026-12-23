"""Recompute metrics and paired intervals without loading models or making AI calls."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ("original", "execution", "reflection", "planned")


def verify():
    report = json.loads((ROOT / "results.json").read_text())
    with (ROOT / "absolute-errors.csv").open() as stream:
        ledger = list(csv.DictReader(stream))
    assert set(report["tasks"]) == {"abalone", "airfoil", "mpg", "wine", "concrete"}
    gains = {arm: [] for arm in ARMS[:-1]}
    changes = calls = reviews = fits = 0
    for name, task in report["tasks"].items():
        final = task["final"]
        assert task["touches"] == 1
        assert task["receipt"]["score"] == final["paired"]["reflection"]["delta"]
        entries = [r for r in ledger if r["dataset"] == name]
        n = len(entries)
        assert [int(r["unit"]) for r in entries] == list(range(final["units"]))
        sizes = np.array([int(r["n"]) for r in entries])
        assert sizes.sum() == task["split"]["sizes"]["test"] == final["n"]
        indices = np.random.default_rng(42).integers(0, n, size=(2000, n))
        errors = {}
        for arm, expected in zip(ARMS, (1, 3, 6, 7)):
            assert task["usage"][arm]["calls"] == expected
            calls += expected
            entry = task["selection"][arm]
            trials = entry["trials"]
            fits += len(trials)
            codes = [r["chosen"]["action"] for r in trials]
            assert len(codes) == len(set(codes)) == 4 and codes[0] == "B0"
            assert trials[0]["validation"] == task["selection"]["original"]["trials"][0]["validation"]
            best = min(range(4), key=lambda i: trials[i]["validation"]["mae"])
            assert entry["best"]["number"] == best+1 and entry["best"]["description"] == codes[best]
            assert entry["best"]["score"] == trials[best]["validation"]["mae"]
            if arm == "planned":
                assert len({report["menu"][k][0] for k in codes[:3]}) == 3
                assert all(i["status"] == "resolved" for i in entry["insights"])
            if arm in ("planned", "reflection"):
                for trial in trials[1:]:
                    reviews += 1
                    changes += trial["proposed"]["action"] != trial["chosen"]["action"]
            errors[arm] = np.array([float(r[arm]) for r in entries])
            assert np.isfinite(errors[arm]).all() and min(errors[arm]) >= 0
            assert abs(errors[arm].sum()/sizes.sum() - final["test"][arm]["mae"]) < 1e-10
        for arm in gains:
            delta = errors["planned"] - errors[arm]
            actual = final["paired"][arm]
            assert abs(delta.sum()/sizes.sum() - actual["delta"]) < 1e-10
            bootstrap = delta[indices].sum(axis=1)/sizes[indices].sum(axis=1)
            np.testing.assert_allclose(np.quantile(bootstrap, [.025, .975]), actual["ci"], atol=1e-10)
            gains[arm].append(-100. * delta.sum()/errors[arm].sum())
    print(f"{fits} candidate fits, {calls} decisions and reviews, {changes}/{reviews} proposals changed.")
    for arm, values in gains.items():
        a = np.array(values)
        print(f"Planned vs {arm}: mean {a.mean():.4f}%, median {np.median(a):.4f}%, "
              f"wins/ties/losses {(a>0).sum()}/{(a==0).sum()}/{(a<0).sum()}")


if __name__ == "__main__":
    verify()
