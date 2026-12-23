"""Recompute the frozen allocations, model selections, test MAEs and paired intervals."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "lib"))
import mlpipeline_adaptive as adaptive
import mlpipeline_memory as memory
import mlpipeline_calibration as calibration
from mlpipeline_selection import rank


def check_run(run, study, prior, records):
    models = run["models"]
    plan = run["allocation"]
    assert plan["prior"] == prior
    assert plan["plan"] == adaptive.allocate(plan["initial"], prior)
    assert plan["changed"] == (plan["plan"] != plan["initial"])
    paths = {k: t["path"] for k, t in models.items()}
    original = paths["validation"]
    assert all(paths[k] == original for k in ("meta", "baseline", "uncertainty"))
    assert paths["adaptive"][:3] == [plan["plan"][s]["action"] for s in ("opening", "explore", "alternative")]
    assert paths["calibrated"][:3] == original[:3] == paths["correction"][:3]
    diagnostics = run["diagnostics"]
    for arm in ("adaptive", "correction"):
        codes = paths[arm][:3]
        trials = [dict(recipe=c, score=diagnostics[c]["validation"]["mae"],
                       low_bias=diagnostics[c]["validation"]["low_bias"],
                       high_bias=diagnostics[c]["validation"]["high_bias"],
                       training_mae=diagnostics[c]["training_mae"]) for c in codes]
        focus = study["audit"]["focus"]
        assert paths[arm][-1] == adaptive.correction(trials, focus)["action"]
    primary = run["calls"]["decisions/planned-4-review.json"]["decision"]
    assert primary["action"] == original[-1]
    forecast = calibration.evaluate(records, study["query"], trials, primary, focus)
    verdict = run["calls"].get("decisions/skeptic.json")
    if verdict is None:
        assert forecast["evidence"] == "agreement"
        verdict = dict(action=primary["action"], reason="The proposals agree.")
    forecast = calibration.resolve(forecast, verdict["action"], verdict["reason"])
    assert forecast == run["forecast"]
    code = forecast["choice"]["action"]
    assert code == paths["calibrated"][-1]
    trial = dict(recipe=code, score=diagnostics[code]["validation"]["mae"])
    assert calibration.observe(forecast, trial) == run["feedback"]
    for arm, entry in models.items():
        path = paths[arm]
        assert len(set(path)) == len(path) == 4 and path[0] == "B0"
        scores = {}
        if arm in ("adaptive", "calibrated", "baseline"):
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
    prior = json.loads(calibration.SEED.read_text())
    assert data["prior_hash"] == memory.checksum(prior)
    assert len({r["dataset"] for r in prior}) == len(prior) == 21
    assert set(data["studies"]) == {"tips", "penguins", "geyser", "flights", "taxis"}
    policies = data["policies"]
    assert policies[:2] == ["validation", "calibrated"] and len(set(policies)) == len(policies) == 8
    assert adaptive.MENU == {k: tuple(v) for k, v in data["menu"].items()}
    gains, pairs, summary, runs = [], [], [], []
    for name, study in data["studies"].items():
        q = study["query"]
        assert study["touches"] == 1 and q["fingerprints"][2] == study["receipt"]["test_fingerprint"]
        assert q["train"] == study["sizes"]["train"] and q["features"] == len(study["features"])
        weights = memory.learn(prior, q)
        assert weights["sources"] == 21
        counts = np.array([r["n"] for r in study["losses"]])
        sums = np.array([r["sums"] for r in study["losses"]])
        assert counts.sum() == study["sizes"]["test"] and (counts > 0).all()
        assert sums.shape == (study["units"], 3, 8) and np.isfinite(sums).all() and sums.min() >= 0
        mae = sums.sum(axis=0)/counts.sum()
        for i, seed in enumerate(("17", "42", "91")):
            run = study["runs"][seed]
            runs.append(run)
            check_run(run, study, weights, prior)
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
        width = 1 if name in ("penguins", "tips") else max(1, min(7, n//2))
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
    assert out["fourth"] == sum(x["forecast"]["replaced"] for x in runs)
    assert out["baseline_wins"] == sum(x["models"]["calibrated"]["chosen"] in adaptive.BASELINES for x in runs)
    errors = [r["feedback"]["error"] for r in runs if r["feedback"]["error"] is not None]
    assert len(errors) == out["eligible"]
    np.testing.assert_allclose(np.mean(np.abs(errors)), out["forecast_mae"])
    assert out["promote"] == (np.mean(gains) > 0 and sum(g > 1e-10 for g in gains) >= 3
                              and min(out["without"].values()) >= 0)
    print(f'Verified 120 selections and scores across 15 paired runs. MAE reduction {out["mean"]:.3f}%')


if __name__ == "__main__":
    verify()
