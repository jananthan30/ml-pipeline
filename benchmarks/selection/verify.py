"""Recompute rankings, errors and intervals from the frozen records without fitting or calling AI."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "lib"))
from mlpipeline_selection import rank  # noqa: E402

POLICIES = ("validation", "uncertainty", "challenge", "plain_challenge")


def verify():
    data = json.loads((ROOT / "results.json").read_text())
    assert set(data["studies"]) == {"cars", "fire", "seoul", "slump"}
    changes = dict(disagree=0, adopt=0, changed_by_selector=0, changed_by_challenger=0)
    calls = 0
    gains, deltas, optional = [], [], []
    for name, study in data["studies"].items():
        groups = study["losses"]
        n = np.array([g["n"] for g in groups])
        sums = np.array([g["sums"] for g in groups])
        assert sums.shape == (study["units"], 3, 4)
        assert n.sum() == study["sizes"]["test"] and study["touches"] == 1
        assert np.isfinite(sums).all() and sums.min() >= 0
        mae = sums.sum(axis=0) / n.sum()
        for i, seed in enumerate(("17", "42", "91")):
            run = study["runs"][seed]
            models = run["models"]
            calls += len(run["calls"])
            assert models["validation"]["path"] == models["uncertainty"]["path"]
            assert models["challenge"]["path"] == models["plain_challenge"]["path"]
            assert models["validation"]["path"][:3] == models["challenge"]["path"][:3]
            assert run["judge"]["action"] in (run["incumbent"], run["blind"]["action"])
            assert models["challenge"]["path"][-1] == run["judge"]["action"]
            changes["disagree"] += run["incumbent"] != run["blind"]["action"]
            changes["adopt"] += run["incumbent"] != run["judge"]["action"]
            changes["changed_by_selector"] += models["validation"]["chosen"] != models["uncertainty"]["chosen"]
            changes["changed_by_challenger"] += models["uncertainty"]["chosen"] != models["challenge"]["chosen"]
            for j, policy in enumerate(POLICIES):
                entry = models[policy]
                path = entry["path"]
                assert len(set(path)) == len(path) == 4 and path[0] == "B0"
                scores = {}
                for code in path:
                    trial = run["diagnostics"][code]
                    raw = trial["validation"]["mae"]
                    adj = rank(raw, trial["inner"], "min", max(study["drift"].values(), default=0.))
                    scores[code] = adj["selection_score"] if policy in ("uncertainty", "challenge") else raw
                best = min(scores, key=scores.get)
                assert best == entry["chosen"] and abs(scores[best] - entry["rank"]) < 1e-9
                np.testing.assert_allclose(mae[i, j], run["metrics"][policy]["mae"], atol=1e-9, rtol=0)
        diff = mae[:, 1] - mae[:, 0]
        deltas.extend(diff)
        np.testing.assert_allclose(diff.mean(), study["receipt"]["score"], atol=1e-9)
        av = mae.mean(axis=0)
        np.testing.assert_allclose(av, [study["summary"]["mean"][p] for p in POLICIES], atol=1e-9)
        gains.append(100 * (1 - av[1] / av[0]))
        optional.append(100 * (1 - av[2] / av[1]))
        rng = np.random.default_rng(42)
        if name == "seoul":
            starts = rng.integers(0, len(n)-6, size=(2000, (len(n)+6)//7))
            ix = (starts[:, :, None] + np.arange(7)).reshape(2000, -1)[:, :len(n)]
        else:
            ix = rng.integers(0, len(n), size=(2000, len(n)))
        paired = (sums[:, :, 1] - sums[:, :, 0]).mean(axis=1)
        ci = np.quantile(paired[ix].sum(axis=1)/n[ix].sum(axis=1), [.025, .975])
        np.testing.assert_allclose(ci, study["summary"]["ci"], atol=1e-9)
        print(name, np.round(av, 4), "interval", np.round(ci, 4))
    out = data["overview"]
    assert calls == out["calls"] and changes == out["changes"]
    np.testing.assert_allclose([np.mean(gains), np.median(gains), np.mean(optional)],
                               [out["mean"], out["median"], out["increment"]], atol=1e-9)
    d = np.asarray(deltas)
    assert [(d < -1e-10).sum(), (abs(d) <= 1e-10).sum(), (d > 1e-10).sum()] == [
        out[k] for k in ("win", "tie", "loss")]
    print(f"Verified 48 selections and test scores across 12 paired runs. Mean reduction {np.mean(gains):.3f}%")


if __name__ == "__main__":
    verify()
