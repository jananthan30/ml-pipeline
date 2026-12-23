"""The experiment executor has no access to AI-generated code. Each fit uses a menu ID."""
import shutil
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib.pyplot as plt
import numpy as np
import mlpipeline_agent as controller
from datasets import ARMS, chart, get, guard, step, write
from decisions import choose, plans
from menu import MENU
from models import development, fit, score


def attempt(root, arm, index):
    store = root / "arms" / arm
    store.mkdir(parents=True, exist_ok=True)
    state = store / "state.json"
    if state.exists():
        run = get(state)
    else:
        shutil.copyfile(root / "contract.json", store / "contract.json")
        run = dict(step=10, insights=[], experiments=[], best=None, stale=0, max_experiments=4,
                   history=[], trials=[], plan=get(root/"plans.json")["planned"] if arm == "planned" else None)
        if arm == "planned":
            eda = get(root / "eda.json")
            run["step"] = 2
            controller.record_idea(run, dict(hypothesis="A nonlinear model may improve over scaled ridge.",
                evidence=f"Training correlations {eda['correlations']}", check="Compare MAE against ridge.",
                target_step=10), "pending")
    if len(run["trials"]) > index:
        return run
    assert len(run["trials"]) == index and not (store / "in_progress").exists()
    run["step"] = 10 if index == 0 else 11
    decision = choose(root, arm, index, run, run["trials"])
    code = decision["chosen"]["action"]
    marker = store / "in_progress"
    marker.touch(exist_ok=False)
    result = fit(root, code, store / "candidate.bin")
    mae = result["validation"]["mae"]
    previous = run["best"]["score"] if index else get(root / "baseline.json")["simple"]
    write(store / "validation.json", dict(split="validation", metric="mae", score=mae, description=code))
    controller.retain(store, run)
    (store / "candidate.bin").unlink()
    if arm == "planned":
        if index:
            controller.record_idea(run, dict(hypothesis=decision["chosen"]["hypothesis"],
                evidence=decision["observation"], check="Beat the incumbent MAE.", target_step=11), "pending")
        item = run["insights"][-1]
        outcome = "supported" if mae < previous else ("rejected" if mae > previous else "inconclusive")
        item.update(status="resolved", resolved_at=run["step"],
                    resolution=dict(id=item["id"], outcome=outcome, evidence=f"MAE {mae:.5f} vs {previous:.5f}"))
    run["trials"].append(dict(**decision, **result))
    write(state, run)
    marker.unlink()
    print(root.parent.name, arm, index+1, code, round(mae, 5), flush=True)
    return run


def first_trials(root):
    if not (root / "plans.json").exists():
        plans(root)
    scores = {arm: attempt(root, arm, 0)["trials"][0]["validation"]["mae"] for arm in ARMS}
    assert len(set(scores.values())) == 1
    chart(root, 10, "Starting validation MAE", scores, "All four independently fitted starting models agree.")
    step(root, 10, f"Every strategy starts with B0 at validation MAE {scores['planned']:.5f}.")
    write(root / "start.json", scores)


def search(root):
    def finish(arm):
        for i in (1, 2, 3):
            run = attempt(root, arm, i)
        assert len({t["chosen"]["action"] for t in run["trials"]}) == 4
        if arm == "planned":
            assert len({MENU[t["chosen"]["action"]][0] for t in run["trials"][:3]}) == 3
        return dict(trials=run["trials"], best=run["best"], insights=run["insights"], plan=run["plan"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = dict(zip(ARMS, pool.map(finish, ARMS)))
    write(root / "completed.json", rows)


def validate(root):
    rows = get(root / "completed.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, row in rows.items():
        ax.plot([1, 2, 3, 4], [r["validation"]["mae"] for r in row["trials"]], "o-", label=arm)
    ax.set(xticks=[1, 2, 3, 4], xlabel="Trial", ylabel="Validation MAE")
    ax.legend()
    guard.fig(11, "search", fig, "Each line shows all attempts including regressions. Select the lowest point per strategy.", root)
    step(root, 11, "Four distinct candidates per policy. The planned policy explored three different families first.")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    _, (x, y) = development(root)
    refs = get(root / "baseline.json")
    bars = {k: refs[k] for k in ("dummy", "simple")}
    for ax, (arm, row) in zip(axes.flat, rows.items()):
        best = row["best"]
        path = root / "arms" / arm / best["path"]
        assert controller.digest(path) == best["digest"]
        assert best["score"] == min(t["validation"]["mae"] for t in row["trials"])
        pred = joblib.load(path).predict(x)
        assert np.isclose(score(y, pred)["mae"], best["score"], rtol=1e-10)
        ax.scatter(pred, pred-y, s=6, alpha=.45)
        ax.axhline(0, color="black", lw=.8)
        ax.set_title(arm)
        bars[arm] = best["score"]
    fig.supxlabel("Validation prediction")
    fig.supylabel("Predicted minus observed")
    guard.fig(12, "residuals", fig, "Points above zero are overestimates. Clusters can reveal systematic misses.", root)
    chart(root, 12, "Validation MAE", bars, "All winners were reloaded and checked against both references.")
    step(root, 12, "Validation MAE " + ", ".join(f"{k} {v:.5f}" for k, v in bars.items()) + ".")
    write(root / "trials.json", rows)
