"""Fixed common search space. Codes are identifiers, never executable expressions."""
import json
from pathlib import Path

from mlpipeline_checks import number, read, require, snapshot, text
from mlpipeline_memory import key
from mlpipeline_planning import SLOTS, validate_plan
from mlpipeline_selection import evidence

MENU = {
    "B0": ("boost", "HistGradientBoosting 100 iterations, 15 leaves, minimum leaf 20, squared error"),
    "B1": ("boost", "HistGradientBoosting 180 iterations, 15 leaves, minimum leaf 8, squared error"),
    "B2": ("boost", "HistGradientBoosting 160 iterations, 15 leaves, minimum leaf 10, absolute error"),
    "B3": ("boost", "HistGradientBoosting 150 iterations, 7 leaves, minimum leaf 20, squared error"),
    "F1": ("forest", "ExtraTrees, minimum leaf 1, all features"),
    "F2": ("forest", "ExtraTrees, minimum leaf 4, 80 percent features"),
    "F3": ("forest", "RandomForest, minimum leaf 2, all features"),
    "K1": ("kernel", "RBF SVR C=10, gamma=scale"),
    "K2": ("kernel", "RBF SVR C=3, gamma=0.3 / n_features"),
    "K3": ("kernel", "RBF SVR C=30, gamma=scale"),
    "P1": ("quadratic", "Degree two polynomial features, ridge alpha=10"),
    "P2": ("quadratic", "Degree two polynomial features, ridge alpha=100"),
}

SEED = Path(__file__).with_name("mlpipeline_adaptive_seed.json")
DEFAULTS = {"forest": "F1", "kernel": "K2", "quadratic": "P2"}
BASELINES = ("dummy", "simple")


def history(records):
    """Add public summaries once. Keep archived copies of the same task from adding votes."""
    public = json.loads(SEED.read_text())
    seen = {k for r in records for k in r["fingerprints"]}
    return records + [r for r in public if seen.isdisjoint(r["fingerprints"])]


def audit(value):
    require(value.get("focus") in ("lower", "upper", "both")
            and all(text(value.get(k)) for k in ("risk", "diagnostic")), "invalid objective review")
    return value


def proposal(code, hypothesis, check):
    return dict(family=MENU[code][0], action=code, hypothesis=hypothesis, check=check)


def allocate(plan, prior):
    """Change the third slot only when the strongest supported alternative is missing."""
    validate_plan(plan)
    for name in SLOTS:
        item = plan[name]
        require(item["action"] in MENU and MENU[item["action"]][0] == item["family"],
                "adaptive slot needs a matching recipe and family")
    require(plan["opening"]["action"] == "B0", "adaptive search starts with B0")
    effects = prior["priors"].get("boost", {})
    options = [k for k in DEFAULTS if k in effects and effects[k]["relative_loss"] < 0]
    if not options:
        return plan
    family = min(options, key=lambda k: effects[k]["relative_loss"])
    if family in {plan[s]["family"] for s in SLOTS}:
        return plan
    item = effects[family]
    idea = proposal(DEFAULTS[family],
                    f"Try {family} based on {item['count']} prior datasets "
                    f"with weighted relative MAE {item['relative_loss']:+.1%} against B0.",
                    "Compare validation MAE with the opening and incumbent models.")
    return validate_plan(dict(plan, alternative=idea))


def diagnostic(result):
    require(result["score"] >= 0 and all(number(result.get(k)) for k in
            ("training_mae", "low_bias", "high_bias")) and result["training_mae"] >= 0,
            "supply nonnegative MAEs and finite signed quartile biases")
    return {k: result[k] for k in ("training_mae", "low_bias", "high_bias")}


def correction(trials, focus):
    """Use only observed, current-preparation errors. A bias is prediction minus observed."""
    require(len(trials) == 3 and focus in ("lower", "upper", "both"), "need three trials and a focus")
    champion = min(trials, key=lambda t: t["score"])
    used = {t["recipe"] for t in trials}
    d = diagnostic(champion)
    errors = {"upper": abs(d["high_bias"]), "lower": abs(d["low_bias"])}
    bias = max(errors.values()) if focus == "both" else errors[focus]
    if d["training_mae"] < .6 * champion["score"]:
        choices = ["K2", "P2", "F2", "B3"]
        reason = "Training MAE is below 60% of validation MAE. Test stronger smoothing."
    elif bias > champion["score"]:
        choices = ["F1", "F3", "B1"]
        reason = f"Absolute bias in the audited quartile exceeds MAE ({bias:.5g}). Test local interactions."
    else:
        choices = ["B2"]
        reason = "Test absolute-error boosting against the current MAE."
    recipe = next(c for c in choices + ["B2", "F2", "K2", "P2"] if c not in used)
    if recipe not in choices:
        reason = "The preferred correction was tested. Compare the next unused fallback recipe."
    return proposal(recipe, reason, f"Beat {champion['recipe']} validation MAE {champion['score']:.6g} "
                    f"and report the change in {focus} quartile bias.")


def baselines(root, run):
    """Bind the two existing reference fits to the same local scoring rule as the candidates."""
    data = read(root, "baseline.json")
    require(key(data["metric"]) == "mae" and data["split"] == "validation", "invalid baseline metric")
    files = snapshot(root, ["baseline.json", "dummy.bin", "simple.bin"])
    items = []
    for code in BASELINES:
        score = data[code]
        require(number(score) and score >= 0, "invalid baseline MAE")
        result = dict(score=score, fold_scores=data.get("fold_scores", {}).get(code),
                      selection_hash=data.get("selection_hash"))
        ranking = evidence(root, run, result, "min")
        items.append(dict(number=0, description=code, family="baseline", recipe=code,
                          score=score, path=code+".bin", digest=files[code+".bin"], **ranking))
    return dict(files=files, models=items)


def select(root, baselines, best):
    require(snapshot(root, baselines["files"]) == baselines["files"], "baseline evidence changed")
    return min([*baselines["models"], best], key=lambda t: t["selection_score"])
