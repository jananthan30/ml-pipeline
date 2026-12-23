"""Fresh, bounded AI choices. No raw records or file paths in model inputs."""
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from datasets import get, write
from menu import MENU
from mlpipeline_codex import STRING, choice, obj
from mlpipeline_planning import SLOTS, validate_plan

BRIEF = """You are a decision policy in an approved forecasting benchmark. Only select from the supplied menu.
Return concise JSON. No tools, files, code or outside information. Don't infer test results.
Goal: minimize validation mean absolute error. Each arm independently retains its best of four distinct candidates.
B0 is fixed first. All inputs have training-only scaling and imputation, categories one-hot encoded.
Boosting lr=.08 L2=1. Forests use 80 trees. SVR standardizes the target, epsilon=.1.
Bias means predicted minus observed. low_bias/high_bias use bottom/top validation quartiles of observed targets.
Provide one specific testable hypothesis per decision. Use short sentences and no unsupported conclusions."""
OPTIONS = tuple(k for k in MENU if k != "B0")


def call(root, key, instruction, schema, payload):
    dest = root / "decisions" / (key + ".json")
    dest.parent.mkdir(exist_ok=True)
    prompt = BRIEF + "\n" + instruction + "\n" + json.dumps(dict(
        menu=MENU, task=get(root/"contract.json"), training=get(root/"eda.json"),
        split=get(root/"prepared.json"), evidence=payload), sort_keys=True)
    if dest.exists():
        saved = get(dest)
        if saved["prompt"] != prompt or saved["schema"] != schema:
            raise ValueError("Decision context changed")
        return saved["result"]
    with tempfile.TemporaryDirectory() as temp:
        td = Path(temp)
        write(td/"schema.json", schema)
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
               "-c", 'model_reasoning_effort="low"', "--output-schema", str(td/"schema.json"),
               "--output-last-message", str(td/"last.json"), "-"]
        start = time.monotonic()
        res = subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=td, timeout=180)
        if res.returncode:
            raise RuntimeError(res.stderr[-600:])
        result = get(td / "last.json")
        model = re.search(r"(?m)^model: (.*)", res.stderr)
        tokens = re.search(r"tokens used\s*([0-9,]+)", res.stderr)
        write(dest, dict(prompt=prompt, schema=schema, result=result,
                         seconds=round(time.monotonic()-start, 2),
                         model=model.group(1) if model else None,
                         tokens=int(tokens.group(1).replace(",", "")) if tokens else None))
        print(root.parent.name, key, result, flush=True)
        return result


def candidate(options):
    return obj(action=choice(*options), hypothesis=STRING)


def plans(root):
    """Lock the fixed sequence and the planned exploration families before any candidate scores."""
    fixed = call(root, "original", "Precommit a strong diverse sequence of three distinct choices after B0.",
                 obj(**{k: candidate(OPTIONS) for k in ("second", "third", "fourth")}), {})
    assert len({p["action"] for p in fixed.values()}) == 3
    choices = [k for k in OPTIONS if MENU[k][0] != "boost"]
    proposal = obj(action=choice(*choices), hypothesis=STRING, check=STRING)
    raw = call(root, "planned-plan",
               "Plan two complementary model families after B0. The two choices must be from DIFFERENT "
               "families, one each from any two of forest, kernel and quadratic. Reserve trial four for an "
               "adaptive decision. For each give an observable check against the incumbent.",
               obj(explore=proposal, alternative=proposal), {})
    first = dict(action="B0", hypothesis="Boosted trees capture nonlinear response.",
                 check="Compare validation MAE with scaled ridge.")
    plan = {k: dict(**v, family=MENU[v["action"]][0]) for k, v in dict(opening=first, **raw).items()}
    write(root / "plans.json", dict(original=[first, *[fixed[k] for k in ("second", "third", "fourth")]],
                                    planned=validate_plan(plan)))


def choose(root, arm, index, run, history):
    from mlpipeline_planning import search_context
    plans = get(root / "plans.json")
    if index == 0 or arm == "original":
        return dict(chosen=plans["original"][index])
    available = [k for k in OPTIONS if k not in {r["chosen"]["action"] for r in history}]
    context = dict(baselines=get(root/"baseline.json"),
                   trials=[dict(code=r["chosen"]["action"], validation=r["validation"],
                                training_mae=r["training_mae"]) for r in history])
    extra = ""
    if arm == "planned":
        context["search"] = search_context(run)
        required = context["search"]["required"]
        if required:
            available = [k for k in available if MENU[k][0] == required["family"]]
        extra = (" Consider the plan, retained result and insight memory, including failed attempts. "
                 "Refine the reserved approach if required. If no approach is reserved, adapt freely.")
    question = f"Select trial {index+1} of 4 to improve the best validation MAE. Use one allowed candidate."
    proposed = call(root, f"{arm}-{index+1}-scientist", question + extra, candidate(available), context)
    assert proposed["action"] in available
    if arm == "execution":
        return dict(chosen=proposed)
    review = call(root, f"{arm}-{index+1}-review",
                  "Independently audit this proposal. Keep or replace it, citing a specific diagnostic. " +
                  question + extra, obj(observation=STRING, decision=candidate(available)),
                  dict(**context, proposal=proposed))
    assert review["decision"]["action"] in available
    return dict(proposed=proposed, observation=review["observation"], chosen=review["decision"])
