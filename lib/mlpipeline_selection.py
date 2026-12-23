"""Compare on a frozen development protocol, always preserving the original metric."""
from __future__ import annotations

import math
from statistics import mean, stdev

from mlpipeline_checks import GUARD, digest, number, read, require, text

PLAN = "selection.json"


def verify_plan(root):
    state = read(root, GUARD)
    plan = read(root, PLAN)
    for split in ("train_fingerprint", "val_fingerprint"):
        require(plan.get(split) == state[split], "selection plan belongs to another split")
    require(text(plan.get("train_order")), "missing training order fingerprint")
    scheme = plan.get("scheme")
    allowed = ({"rolling"} if state["time_col"] is not None else
               {"group"} if state["group_col"] is not None else {"random", "stratified"})
    require(scheme in allowed, "fold scheme conflicts with the split contract")
    blocks = plan.get("blocks")
    require(isinstance(blocks, list) and len(blocks) == state["n_train"]
            and all(type(i) is int for i in blocks)
            and set(blocks) == set(range(4 if scheme == "rolling" else 3)), "invalid fold assignment")
    shift = plan.get("shift")
    require(isinstance(shift, dict) and all(number(v) and v >= 0 for v in shift.values())
            and not set(shift).intersection({state["target"], state["group_col"], state["time_col"]}),
            "invalid selection shift")
    return plan


def rank(score, folds, direction, max_shift):
    require(direction in ("min", "max") and number(score), "invalid validation metric")
    require(isinstance(folds, list) and len(folds) == 3 and all(map(number, folds)),
            "provide three finite training-only fold scores")
    require(number(max_shift) and max_shift >= 0, "invalid feature shift")
    weight = .75 if max_shift > 1 else .5
    average = mean(folds)
    error = stdev(folds) / math.sqrt(len(folds))
    conservative = average + (.25 if direction == "min" else -.25) * error
    selection_score = weight * score + (1 - weight) * conservative
    require(number(selection_score), "non-finite selection score")
    return dict(selection_score=selection_score, fold_scores=folds, fold_mean=average,
                standard_error=error, validation_weight=weight, max_shift=max_shift)


def evidence(root, run, result, direction):
    if run.get("selection", "validation") == "validation":  # Includes pre-0.7 resumptions.
        return {"selection_score": result["score"]}
    plan = verify_plan(root)
    require(result.get("selection_hash") == digest(root / PLAN), "candidate used a different fold plan")
    return rank(result["score"], result.get("fold_scores"), direction,
                max(plan["shift"].values(), default=0.))
