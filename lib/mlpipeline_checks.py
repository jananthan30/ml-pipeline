"""Evidence checks for the managed ML workflow. Never ask a model to waive these."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

# Both the plugin checkout and the standalone skill installer include the hooks.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hooks"))
from guard_training import analyse, gate_problems, red_flag  # noqa: E402

GATES = {3: "A", 8: "B", 12: "C", 16: "D"}
NOTEBOOKS = {3: "01_eda.py", 8: "02_prep.py", 12: "03_model.py", 16: "04_eval.py"}
GUARD = ".guard_state.json"
RECEIPT = ".test_used.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def artifact(root, name):
    require(text(name) and not Path(name).is_absolute(), "use paths relative to ml_pipeline/")
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file() and path.stat().st_size,
            f"missing, empty or out-of-project evidence: {name}")
    return path


def read(root, name):
    data = json.loads(artifact(root, name).read_text())
    require(isinstance(data, dict), f"{name} must be a JSON object")
    return data


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(root, names):
    result = {}
    for name in names:
        if name == GUARD:
            state = read(root, name)
            # A single test reservation is the only change allowed after review.
            state.pop("test_touches")
            result[name] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        else:
            result[name] = digest(artifact(root, name))
    return result


def unchanged(root, run):
    if run.get("references"):
        files = run["references"]["files"]
        require(snapshot(root, files) == files, "baseline evidence changed")
    for gate, hashes in run["gates"].items():
        require(snapshot(root, hashes) == hashes, f"Gate {gate} evidence changed after review")
    if run["frozen"]:
        require(snapshot(root, run["frozen"]["files"]) == run["frozen"]["files"],
                "frozen solution changed")
    if run["step"] < 14:
        require(not (root / RECEIPT).exists(), "premature holdout access")
    if run.get("receipt_hash"):
        require(digest(artifact(root, RECEIPT)) == run["receipt_hash"], "reviewed test receipt changed")


def verify_contract(root, profile):
    contract = read(root, "contract.json")
    for field in ("target", "unit", "horizon", "available_information", "metric"):
        require(text(contract.get(field)), f"contract needs {field}")
    require(contract["direction"] in ("min", "max"), "invalid metric direction")
    require(contract["target"] == profile["target"]["name"], "target differs from the profile")
    for key in ("time_col", "group_col"):
        require(contract[key] == profile[key], f"resolve {key} in profile and contract")
    if profile["traits"]["has_datetime"]:
        require(text(contract["time_col"]), "a temporal profile requires a time column")
    if profile["traits"]["imbalanced"]:
        require(contract["metric"].lower() not in ("accuracy", "accuracy_score"),
                "accuracy is inappropriate for an imbalanced target")
    for suspect in profile["leakage_suspects"]:
        col = suspect["column"]
        require(text(contract["leakage_resolutions"].get(col)), f"unresolved leakage suspect: {col}")
    return contract


def verify_split(root, contract, tested=False):
    split = read(root, GUARD)
    for field in ("target", "time_col", "group_col"):
        require(split[field] == contract[field], f"split violates {field} contract")
    for part in ("train", "val", "test"):
        require(split[f"n_{part}"] > 0 and text(split[f"{part}_fingerprint"]), f"invalid {part} partition")
    require(split["test_touches"] == int(tested), "unexpected holdout access count")
    return split


def scores(root, filename, contract, fields):
    data = read(root, filename)
    require(data["metric"] == contract["metric"] and data["split"] == "validation",
            "use the contracted metric on validation only")
    for field in fields:
        require(number(data[field]), f"invalid {field} in {filename}")
    return data


def verify_receipt(root, run):
    receipt = read(root, RECEIPT)
    split = read(root, GUARD)
    require(receipt.get("test_fingerprint") == split["test_fingerprint"] == run["frozen"]["holdout"]
            and split["test_touches"] == 1 and number(receipt.get("score")),
            "missing or incomplete final test receipt, holdout cannot be retried")
    require(receipt["metric"] == read(root, "contract.json")["metric"], "final metric changed")
    return receipt


def verify(root, run):
    """Check the current step. Return evidence to bind to a gate decision."""
    step = run["step"]
    unchanged(root, run)
    profile = read(root, "data_profile.json")
    require(profile["shape"]["n_rows"] > 0, "empty dataset")
    if step >= 3:
        contract = verify_contract(root, profile)
    if step >= 6:
        verify_split(root, contract, tested=step >= 14)
    if step == 8 and run.get("selection") == "uncertainty":
        from mlpipeline_selection import verify_plan
        verify_plan(root)
    if step >= 9:
        scores(root, "baseline.json", contract, ("dummy", "simple"))
    if step == 9 and run.get("strategy") in ("adaptive", "calibrated"):
        from mlpipeline_adaptive import baselines
        return baselines(root, run)["files"]
    if step >= 12:
        result = scores(root, "validation.json", contract, ("score",))
        require(text(result["description"]), "describe the evaluated candidate")
        artifact(root, "candidate.bin")
        if run.get("selection") == "uncertainty":
            from mlpipeline_selection import evidence
            evidence(root, run, result, contract["direction"])
    if step >= 14:
        verify_receipt(root, run)
    if step not in GATES:
        return {}
    gate = GATES[step]
    ledger = artifact(root, "PIPELINE.md").read_text()
    problems = gate_problems(gate, root, ledger)
    require(not problems, ", ".join(problems))
    notebook = NOTEBOOKS[step]
    source = artifact(root, notebook).read_text()
    require("marimo.App(" in source, f"{notebook} must be a marimo notebook")
    forbidden = red_flag(source, profile["traits"], set())
    require(not forbidden, forbidden)
    calls = analyse(source)
    require(not calls["fit_on_test"], "fitting on the holdout is prohibited")
    if step <= 12:
        require(not calls["eval_on_test"], "premature holdout evaluation")
    if step <= 8:
        require(not calls["model"], "model training before Gate B")
    if step == 3:
        require(not calls["transformer"], "preprocessing before Gate A")
    names = {3: ["contract.json", "data_profile.json"], 8: [GUARD],
             12: ["baseline.json", "validation.json", "candidate.bin"],
             16: [RECEIPT, "monitoring.md"]}[step]
    if step == 16 and run.get("worker")=="csv":
        names.extend(["reference.json","inference.json","uncertainty.json"])
    if step == 8 and run.get("selection") == "uncertainty":
        names.append("selection.json")
    start = {3: 1, 8: 4, 12: 9, 16: 13}[step]
    for fig in (root / "figures").glob("*.png"):
        if fig.name[:2].isdigit() and start <= int(fig.name[:2]) <= step:
            with fig.open("rb") as image:
                require(image.read(8) == b"\x89PNG\r\n\x1a\n", f"invalid image: {fig.name}")
            names.append(str(fig.relative_to(root)))
    return snapshot(root, [notebook, *names])
