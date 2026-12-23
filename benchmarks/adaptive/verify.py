"""Recompute the frozen allocations, model selections, test MAEs and paired intervals."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "lib"))
import mlpipeline_adaptive as adaptive
import mlpipeline_memory as memory
from mlpipeline_selection import rank


def check_run(run, study, prior):
    models = run["models"]
    plan = run["allocation"]
    assert plan["prior"] == prior
    assert plan["plan"] == adaptive.allocate(plan["initial"], prior)
    assert plan["changed"] == (plan["plan"] != plan["initial"])
    paths = {k: t["path"] for k, t in models.items()}
    original = paths["validation"]
    assert all(paths[k] == original for k in ("meta", "baseline", "uncertainty"))
    assert paths["challenge"] == original[:3] + [run["judge"]["action"]]
    assert run["judge"]["action"] in (original[-1], run["blind"]["action"])
    assert paths["memory"][:3] == paths["adaptive"][:3]
    assert paths["correction"][:3] == original[:3]
    if not plan["changed"]:
        assert paths["memory"] == original
    diagnostics = run["diagnostics"]
    for arm, proposal, field in (("adaptive", "plan", "combined"), ("correction", "initial", "correction")):
        codes = [plan[proposal][s]["action"] for s in ("opening", "explore", "alternative")]
        observations = []
        for c in codes:
            rec = diagnostics[c]
            val = rec["validation"]
            observations.append(dict(recipe=c, score=val["mae"], training_mae=rec["training_mae"],
                                     low_bias=val["low_bias"], high_bias=val["high_bias"]))
        correction = adaptive.correction(observations, study["audit"]["focus"])
        assert correction == run[field] and paths[arm] == codes + [correction["action"]]
    for arm, entry in models.items():
        path = paths[arm]
        assert len(set(path)) == len(path) == 4 and path[0] == "B0"
        scores = {}
        if arm in ("adaptive", "baseline"):
            for b in adaptive.BASELINES:
                scores[b] = study["baselines"][b]
                assert scores[b] == diagnostics[b]["validation"]["mae"]
        for c in path:
            rec = diagnostics[c]
            score = rec["validation"]["mae"]
            if arm in ("uncertainty", "challenge"):
                score = rank(score, rec["inner"], "min", max(study["drift"].values()))["selection_score"]
            elif arm == "meta":
                family = adaptive.MENU[c][0]
                effect = prior["priors"]["boost"].get(family, {}).get("relative_loss", 0)
                score += .25 * diagnostics["B0"]["validation"]["mae"] * effect
            scores[c] = score
        champion = min(scores, key=scores.get)
        assert champion == entry["chosen"] and abs(scores[champion]-entry["rank"]) < 1e-8
        assert entry["digest"] == diagnostics[champion]["digest"]
        assert entry["validation"] == diagnostics[champion]["validation"]["mae"]


def verify():
    data = json.loads((ROOT/"results.json").read_text())
    prior = adaptive.history([memory.summarize(t) for t in json.loads(memory.SEED.read_text())])
    assert data["prior_hash"] == memory.checksum(prior)
    assert len({r["dataset"] for r in prior}) == len(prior) == 16
    assert set(data["studies"]) == {"diamond", "posts", "garment", "news", "turbine"}
    policies = data["policies"]
    assert policies[:2] == ["validation", "adaptive"] and len(set(policies)) == len(policies) == 10
    assert adaptive.MENU == {k: tuple(v) for k, v in data["menu"].items()}
    gains, pairs, summary, runs = [], [], [], []
    for name, study in data["studies"].items():
        q = study["query"]
        assert study["touches"] == 1 and q["fingerprints"][2] == study["receipt"]["test_fingerprint"]
        assert q["train"] == study["sizes"]["train"] and q["features"] == len(study["features"])
        weights = memory.learn(prior, q)
        assert weights["sources"] == 16
        counts = np.array([r["n"] for r in study["losses"]])
        sums = np.array([r["sums"] for r in study["losses"]])
        assert counts.sum() == study["sizes"]["test"] and (counts > 0).all()
        assert sums.shape == (study["units"], 3, 10) and np.isfinite(sums).all() and sums.min() >= 0
        mae = sums.sum(axis=0)/counts.sum()
        for i, seed in enumerate(("17", "42", "91")):
            run = study["runs"][seed]
            runs.append(run)
            check_run(run, study, weights)
            np.testing.assert_allclose(mae[i], [run["metrics"][a]["mae"] for a in policies],
                                       atol=1e-8, rtol=0)
        avg = mae.mean(axis=0)
        summary.append(100*(1-avg/avg[0]))
        gains.append(summary[-1][1])
        pairs.extend(mae[:, 1]-mae[:, 0])
        check = study["summary"]
        np.testing.assert_allclose(avg, [check["mean"][a] for a in policies], atol=1e-8, rtol=0)
        np.testing.assert_allclose(check["gain"], gains[-1], atol=1e-9)
        np.testing.assert_allclose(check["paired"], pairs[-3:], atol=1e-8)
        np.testing.assert_allclose(study["receipt"]["score"], avg[1]-avg[0], atol=1e-8)
        n = len(counts)
        width = 1 if name == "diamond" else max(1, min(7, n//2))
        starts = np.random.default_rng(42).integers(0, n+1-width, size=(2000, (n+width-1)//width))
        idx = (starts[:, :, None]+np.arange(width)).reshape(2000, -1)[:, :n]
        diffs = (sums[:, :, 1]-sums[:, :, 0]).mean(axis=1)
        ci = np.quantile(diffs[idx].sum(axis=1)/counts[idx].sum(axis=1), [.025, .975])
        np.testing.assert_allclose(ci, check["ci"], atol=1e-8)
    out = data["overview"]
    for i, n in enumerate(data["studies"]):
        np.testing.assert_allclose(out["without"][n], np.delete(gains, i).mean(), atol=1e-9)
    np.testing.assert_allclose(np.mean(summary, axis=0), [out["effects"][p] for p in policies], atol=1e-9)
    np.testing.assert_allclose([np.mean(gains), np.median(gains)], [out["mean"], out["median"]], atol=1e-9)
    d = np.array(pairs)
    assert [(d < -1e-10).sum(), (abs(d) <= 1e-10).sum(), (d > 1e-10).sum()] == [
        out[k] for k in ("win", "tie", "loss")]
    assert out["reserved"] == sum(x["allocation"]["changed"] for x in runs)
    assert out["calls"] == sum(len(x["calls"]) for x in runs)
    print(f'Verified 150 selections and scores across 15 paired runs. MAE reduction {out["mean"]:.3f}%')


if __name__ == "__main__":
    verify()
