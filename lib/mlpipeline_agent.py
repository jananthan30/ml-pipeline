#!/usr/bin/env python3
"""Run a strictly ordered, resumable ML workflow with independent reflection."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import secrets
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlpipeline_checks as checks
import mlpipeline_adaptive as adaptive
import mlpipeline_calibration as calibration
import mlpipeline_memory as memory
from mlpipeline_checks import GATES, GUARD, RECEIPT, artifact, digest, read, require, snapshot, text
from mlpipeline_codex import invoke
from mlpipeline_selection import evidence
from mlpipeline_planning import SLOTS, search_context, validate_plan

LIB = Path(__file__).resolve().parent
SKILL = LIB.parent / "skills" / "ml-pipeline"
if not SKILL.is_dir():
    SKILL = LIB.parent  # standalone skill installer
WORKFLOW = "workflow.json"
TITLES = ("", "Inspect", "Explore", "Define prediction", "Clean", "Engineer data", "Split",
          "Engineer features", "Preprocess", "Baseline", "Train", "Tune", "Validate",
          "Analyze errors", "Final test", "Document deployment readiness", "Plan monitoring")
RETRIES = {"A": 3, "B": 3, "C": 10, "D": 2}


def save(root, run):
    """The workflow file is authoritative. Replace it only after writing a complete record."""
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as stream:
        json.dump(run, stream, allow_nan=False, indent=2)
        stream.write("\n")
    os.replace(stream.name, root / WORKFLOW)


def start(root, objective, mode, max_calls=120, experiments=None, patience=3, strategy="reflection",
          selection="validation", challenger=False, dataset_id=None, memory_path=None):
    require(text(objective) and mode in ("supervised", "autonomous"), "specify an objective and mode")
    if experiments is None:
        experiments = 4 if strategy == "calibrated" else 10
    require(min(max_calls, experiments, patience) >= 1, "budgets must be positive")
    require(strategy in ("reflection", "planned", "meta", "adaptive", "calibrated"), "unknown search strategy")
    require(selection in ("uncertainty", "validation"), "unknown selection method")
    if strategy in ("adaptive", "calibrated"):
        require(4 <= experiments <= len(adaptive.MENU), "adaptive search needs 4 to 12 trials")
        require(not challenger or experiments > 4, "challenger needs a fifth adaptive slot")
    if challenger:
        require(experiments > (len(SLOTS) if strategy in ("planned", "meta", "adaptive", "calibrated") else 1),
                "challenger needs room for an adaptive experiment")
    if strategy in ("planned", "meta", "adaptive", "calibrated"):
        require(experiments >= len(SLOTS), "planned search requires at least three experiments")
    settings = {}
    if strategy in ("meta", "adaptive", "calibrated"):
        ident = memory.key(dataset_id)
        path = (Path(memory_path).expanduser() if memory_path else root.parent / ".mlpipeline-memory.sqlite").resolve()
        require(not path.is_relative_to(root.resolve()), "keep scientific memory outside ml_pipeline/")
        prior = calibration.snapshot(path) if strategy == "calibrated" else memory.snapshot(path)
        if strategy == "adaptive":
            prior = adaptive.history(prior)
        settings = dict(dataset_id=ident, memory_path=str(path), study_id=secrets.token_hex(16),
                        prior=prior, prior_hash=memory.checksum(prior))
    else:
        require(dataset_id is None and memory_path is None, "memory requires meta, adaptive or calibrated search")
    root.mkdir(exist_ok=True)
    require(not any(root.iterdir()), "use a fresh ml_pipeline/ or resume the existing study")
    shutil.copyfile(LIB / "mlpipeline_guard.py", root / "guard.py")
    (root / "PIPELINE.md").write_text(f"# ML study\n\n{objective}\n\nMode: {mode}\n")
    run = dict(mode=mode, strategy=strategy, objective=objective, selection=selection,
               challenger=challenger, step=1, status="running", gates={}, history=[],
               insights=[], attempts={}, experiments=[], best=None, stale=0, frozen=None, calls=0,
               max_calls=max_calls, max_experiments=experiments, patience=patience, reason="",
               guard_hash=digest(root / "guard.py"), **settings)
    save(root, run)
    return run


def event(run, kind, **details):
    run["history"].append(dict(at=datetime.now(timezone.utc).isoformat(), step=run["step"],
                               kind=kind, **details))


def pause(run, reason):
    run.update(status="blocked", reason=reason)
    event(run, "blocked", reason=reason)


def rewind(run, target, reason, *, experiment=False):
    """Invalidate the affected suffix, keeping the audit trail and global budgets."""
    step = run["step"]
    require(not run["frozen"] and type(target) is int and 1 <= target <= step <= 13,
            "cannot rewind after solution freeze or skip a step")
    phase = next(gate for end, gate in GATES.items() if step <= end)
    retries = run["attempts"].get(phase, 0) + 1
    run["attempts"][phase] = retries
    invalid = [gate for end, gate in GATES.items() if end >= target and gate in run["gates"]]
    for gate in invalid:
        del run["gates"][gate]
    for idea in run["insights"]:
        # Switching candidates on the same preparation keeps previous findings.
        if not experiment and idea.get("resolved_at", 0) >= target:
            idea.pop("resolved_at")
            idea.pop("resolution")
            idea["status"] = "pending"
    if target <= 3:
        run.pop("audit", None)
    if target <= 9:
        run.pop("references", None)
        run.pop("correction", None)
        run.pop("forecast", None)
        run.pop("calibration", None)
        run.pop("initial_plan", None)
    if target <= 9 and run.get("plan"):
        event(run, "invalidate_plan", reason=reason, plan=run.pop("plan"))
        run.pop("plan_start")
        run.pop("meta", None)
    if target <= 12 and not experiment:
        run.update(best=None, stale=0)
    event(run, "rewind", target=target, reason=reason, invalidated=invalid)
    run.update(step=target, reason=reason)
    if retries > RETRIES[phase]:
        pause(run, f"Gate {phase} revision budget exhausted. {reason}")


def idea_valid(idea):
    if idea is None:
        return
    require(isinstance(idea, dict) and all(text(idea.get(k)) for k in ("hypothesis", "evidence", "check"))
            and type(idea.get("target_step")) is int and 1 <= idea["target_step"] <= 13,
            "insights require hypothesis, evidence, a check and a target step from 1 to 13")


def record_idea(run, idea, status):
    if idea is None:
        return
    idea_valid(idea)
    run["insights"].append(dict(**idea, id=len(run["insights"]) + 1, raised_at=run["step"], status=status))


def due(run):
    return [idea for idea in run["insights"]
            if idea["status"] == "pending" and idea["target_step"] == run["step"]]


def resolutions(run, work):
    answers = work["resolutions"]
    require(isinstance(answers, list) and len(answers) == len(due(run)), "resolve each due insight")
    by_id = {}
    for answer in answers:
        require(type(answer["id"]) is int and answer["outcome"] in ("supported", "rejected", "inconclusive")
                and text(answer["evidence"]), "invalid insight resolution")
        by_id[answer["id"]] = answer
    require(set(by_id) == {i["id"] for i in due(run)}, "missing or unexpected resolution ID")
    return by_id


def improves(best, ranking, direction):
    if best is None:
        return True
    previous = best.get("selection_score", best["score"])
    current = ranking["selection_score"]
    return current > previous if direction == "max" else current < previous


def retain(root, run):
    """Keep an immutable copy of the best *valid* proposal on this preparation."""
    require(len(run["experiments"]) < run["max_experiments"], "experiment budget exhausted")
    result = read(root, "validation.json")
    best = run["best"]
    direction = read(root, "contract.json")["direction"]
    ranking = evidence(root, run, result, direction)
    if run.get("strategy") == "meta":
        ranking = memory.adjust(run, result, ranking)
    improved = improves(best, ranking, direction)
    trial = dict(**ranking, score=result["score"], description=result["description"], improved=improved,
                 digest=digest(root / "candidate.bin"), number=len(run["experiments"]) + 1)
    if run.get("strategy") in ("planned", "meta", "adaptive", "calibrated") and run.get("plan"):
        family = result.get("family")
        required = search_context(run)["required"]
        require(text(family) and (not required or required["family"] == family),
                "validation family does not match the requested exploration slot")
        require(all(t["digest"] != trial["digest"] for t in run["experiments"][run["plan_start"]:]),
                "candidate repeats an already tested artifact")
        trial["family"] = family
        if run["strategy"] in ("adaptive", "calibrated"):
            recipe = result.get("recipe")
            require(recipe in adaptive.MENU and adaptive.MENU[recipe][0] == family
                    and (not required or recipe == required["action"]), "incorrect adaptive recipe")
            require(all(t["recipe"] != recipe for t in run["experiments"][run["plan_start"]:]),
                    "adaptive recipe already tested")
            trial.update(recipe=recipe, **adaptive.diagnostic(result))
    run["experiments"].append(trial)
    if improved:
        name = f"retained/{trial['number']}.bin"
        (root / "retained").mkdir(exist_ok=True)
        require((root / "retained").resolve().parent == root.resolve(), "invalid retention path")
        with (root / name).open("xb") as output, (root / "candidate.bin").open("rb") as source:
            shutil.copyfileobj(source, output)
        run.update(best=dict(**trial, path=name), stale=0)
    else:
        run["stale"] += 1


def advance(root, run):
    step = run["step"]
    if step == 13:
        require(not any(i["status"] == "pending" for i in run["insights"]), "unresolved development insights")
        best = run["best"]
        require(digest(artifact(root, best["path"])) == best["digest"], "retained solution changed")
        run["frozen"] = dict(holdout=read(root, GUARD)["test_fingerprint"],
                             metric=read(root, "contract.json")["metric"],
                             files=snapshot(root, [best["path"], "errors.md", "contract.json"]))
        event(run, "freeze", selected=best)
    if step == 16:
        if run.get("strategy") in ("meta", "adaptive", "calibrated"):
            memory.commit(root, run, checks.verify_receipt(root, run))
        run.update(status="complete", reason="Final audit complete. No deployment performed.")
    else:
        run.update(step=step + 1, status="running", reason="")


def decide(root, run, work, review, hashes, answers):
    step = run["step"]
    decision, idea = review["decision"], review["insight"]
    require(text(review["reason"]), "review must cite a reason")
    idea_valid(idea)
    event(run, "review", **review)
    if work["insight"] and work["insight"] != idea and not run["frozen"]:
        record_idea(run, work["insight"], "superseded" if idea else "dismissed")
        run["insights"][-1]["review"] = review["reason"]
    if decision == "ESCALATE":
        record_idea(run, idea, "future" if run["frozen"] else "escalated")
        return pause(run, review["reason"])
    if run["frozen"]:
        record_idea(run, work["insight"], "future")
        if idea != work["insight"]:
            record_idea(run, idea, "future")
        if decision != "PASS":
            return pause(run, "Review requested a change after freeze. Start a separate study.")
    elif decision == "REVISE":
        require(idea is not None and idea["target_step"] <= step, "revision needs a concrete earlier check")
        record_idea(run, idea, "pending")
        return rewind(run, idea["target_step"], review["reason"])
    elif decision == "EXPERIMENT":
        require(step == 12 and idea is not None and idea["target_step"] == 10, "invalid experiment")
    else:
        require(decision == "PASS" and (idea is None or idea["target_step"] > step),
                "PASS can schedule only a later development check")
        record_idea(run, idea, "pending")
    for item in due(run):
        item.update(resolution=answers[item["id"]], resolved_at=step, status="resolved")
    if step == 9 and run.get("strategy") in ("adaptive", "calibrated"):
        run["references"] = adaptive.baselines(root, run)
    if step == 12:
        retain(root, run)
        if run.get("strategy") in ("adaptive", "calibrated"):
            trials = run["experiments"][run["plan_start"]:]
            if len(trials) == 3:
                if run["strategy"] == "calibrated":
                    run["correction"] = run["forecast"]["choice"]
                else:
                    run["correction"] = adaptive.correction(trials, run["audit"]["focus"])
                event(run, "correction", reason=run["correction"]["hypothesis"])
            if len(trials) == 4 and run["strategy"] == "calibrated":
                run["calibration"] = calibration.observe(run["forecast"], trials[-1])
                event(run, "forecast_result", **run["calibration"])
        # A reviewer can reject unsafe or invalid work. A valid local optimum must
        # not consume a slot reserved for a different kind of model.
        required = search_context(run)["required"] if run.get("plan") else None
        if required:
            if decision == "EXPERIMENT":
                record_idea(run, idea, "deferred")
            next_idea = dict(hypothesis=required["hypothesis"], check=required["check"],
                             evidence=f"Planned {required['family']} after trial {len(run['experiments'])}",
                             target_step=10)
            record_idea(run, next_idea, "pending")
            return rewind(run, 10, required["action"], experiment=True)
        if decision == "EXPERIMENT":
            if len(run["experiments"]) < run["max_experiments"] and run["stale"] < run["patience"]:
                record_idea(run, idea, "pending")
                return rewind(run, 10, review["reason"], experiment=True)
            record_idea(run, idea, "future")
            event(run, "stop_search", reason="Experiment budget or patience exhausted")
        if run.get("strategy") in ("adaptive", "calibrated"):
            run["best"] = adaptive.select(root, run["references"], run["best"])
            event(run, "baseline_comparison", reason="Selected " + run["best"]["recipe"])
    if step in GATES:
        gate = GATES[step]
        if run["mode"] == "supervised":
            run.update(status="waiting", pending=hashes, reason=f"Review complete. Awaiting Gate {gate}.")
            return
        run["gates"][gate] = hashes
        event(run, "passed", gate=gate, by="reviewer and verifier")
    advance(root, run)


def context(run):
    step = run["step"]
    search = search_context(run) if run.get("strategy") in ("planned", "meta", "adaptive", "calibrated") else None
    return dict(objective=run["objective"], mode=run["mode"], step=step, task=TITLES[step], search=search,
                selection=run.get("selection", "validation"), challenger=run.get("challenger", False),
                strategy=run.get("strategy", "reflection"), transfer=run.get("meta"), objective_review=run.get("audit"),
                recipes=adaptive.MENU if run.get("strategy") in ("adaptive", "calibrated") else None,
                gate=GATES.get(step), passed=list(run["gates"]), feedback=run["reason"],
                due_insights=due(run), previous_decisions=run["history"][-8:],
                experiments=run["experiments"], selected=run["best"], frozen=run["frozen"],
                methods=(SKILL / "references" / "autonomous.md").read_text(),
                model_selection=str(SKILL / "references" / "model-selection.md"))


def call(root, run, backend, role, payload, timeout):
    require(run["calls"] < run["max_calls"], "agent call budget exhausted")
    run["calls"] += 1
    save(root, run)  # also checkpoint before any billable or potentially irreversible action
    fingerprint = digest(root / WORKFLOW)
    result = backend(root.parent, role, payload, timeout)
    require(digest(root / WORKFLOW) == fingerprint, "worker changed control state")
    require(digest(root / "guard.py") == run["guard_hash"], "guard library changed")
    require(isinstance(result, dict), "invalid agent response")
    return result


def challenge(root, run, backend, review, timeout):
    """Challenge an eligible adaptive trial without revealing the primary proposal."""
    if (not run.get("challenger") or run["step"] != 12 or run["frozen"]
            or review.get("decision") != "EXPERIMENT"):
        return review
    proposed = review["insight"]
    idea_valid(proposed)
    require(proposed and proposed["target_step"] == 10 and text(review["reason"]), "invalid experiment")
    completed = len(run["experiments"]) + 1
    if (run.get("strategy") in ("adaptive", "calibrated") and completed - run["plan_start"] < 4):
        return review
    if (completed >= run["max_experiments"] or
            (run.get("plan") and completed - run["plan_start"] < len(SLOTS))):
        return review

    contract = read(root, "contract.json")
    result = read(root, "validation.json")
    ranking = evidence(root, run, result, contract["direction"])
    if (not improves(run["best"], ranking, contract["direction"])
            and run["stale"] + 1 >= run["patience"]):
        return review
    # No previous_decisions, due insights, reviewer text, or access to the study directory.
    summary = dict(contract=contract, baselines=read(root, "baseline.json"),
                   selection=run.get("selection", "validation"),
                   trials=run["experiments"][run.get("plan_start", 0):],
                   current=dict(score=result["score"], description=result["description"], **ranking))
    alternative = call(root, run, backend, "challenger", summary, timeout)
    idea_valid(alternative)
    require(alternative["target_step"] == 10, "challenger must propose a training experiment")
    if alternative == proposed:
        event(run, "challenge", reason="Independent proposals agreed", adopted=False)
        return review
    options = [proposed, alternative]
    if secrets.randbelow(2):
        options.reverse()
    decision = call(root, run, backend, "judge", dict(summary, options=options), timeout)
    require(decision.get("winner") in ("A", "B") and text(decision.get("reason")), "invalid judgment")
    chosen = options[0 if decision["winner"] == "A" else 1]
    event(run, "challenge", proposed=proposed, alternative=alternative,
          reason=decision["reason"], adopted=chosen == alternative)
    record_idea(run, proposed if chosen == alternative else alternative, "deferred")
    return dict(review, insight=chosen, reason=decision["reason"])


def compare_proposals(root, run, backend, timeout):
    """Elicit the ordinary plan before revealing an error-driven competing hypothesis."""
    current = read(root, "validation.json")
    trials = [dict(recipe=t["recipe"], score=t["score"], **adaptive.diagnostic(t))
              for t in run["experiments"][run["plan_start"]:] + [current]]
    require(trials[-1]["recipe"] == run["plan"]["alternative"]["action"], "unexpected third trial")
    available = {c: spec for c, spec in adaptive.MENU.items() if c not in {t["recipe"] for t in trials}}
    payload = dict(trials=trials, available=available, contract=read(root, "contract.json"),
                   baselines=read(root, "baseline.json"))
    scientist = call(root, run, backend, "proposer", payload, timeout)
    primary = call(root, run, backend, "proposal_review", dict(payload, proposal=scientist), timeout)
    require(memory.checksum(run["prior"]) == run["prior_hash"], "scientific memory changed")
    q = memory.traits(root, run["dataset_id"])
    evidence = calibration.evaluate(run["prior"], q, trials, primary, run["audit"]["focus"])
    options = [evidence["planned"], evidence["alternative"]]
    if evidence["evidence"] == "agreement":
        return calibration.resolve(evidence, primary["action"], "The two proposals agree.")
    if secrets.randbelow(2):
        options.reverse()
    judge = call(root, run, backend, "judge", dict(payload, options=options), timeout)
    require(judge.get("winner") in ("A", "B"), "invalid experiment judgment")
    preferred = options[0 if judge["winner"] == "A" else 1]["action"]
    return calibration.resolve(evidence, preferred, judge["reason"])


def tick(root, run, backend, timeout):
    step = run["step"]
    checks.unchanged(root, run)
    require(digest(root / "guard.py") == run["guard_hash"], "guard library changed")
    if step == 10 and run.get("strategy") in ("planned", "meta", "adaptive", "calibrated") and not run.get("plan"):
        slots = 4 if run["strategy"] in ("adaptive", "calibrated") else len(SLOTS)
        require(run["max_experiments"] - len(run["experiments"]) >= slots,
                "insufficient experiments to plan on this preparation")
        if run.get("strategy") in ("meta", "adaptive", "calibrated"):
            require(memory.checksum(run["prior"]) == run["prior_hash"], "scientific memory changed")
            run["meta"] = memory.learn(run["prior"], memory.traits(root, run["dataset_id"]))
            event(run, "transfer", reason=run["meta"]["reason"], sources=run["meta"]["sources"])
        planner = dict(context(run), contract=read(root, "contract.json"),
                       baselines=read(root, "baseline.json"))
        if run["strategy"] in ("adaptive", "calibrated"):
            planner["transfer"] = None  # Elicit an independent proposal before reserving a family.
        plan = validate_plan(call(root, run, backend, "planner", planner, timeout))
        if run["strategy"] in ("adaptive", "calibrated"):
            run["initial_plan"] = plan
            reserved = adaptive.allocate(plan, run["meta"])
            if run["strategy"] == "adaptive":
                plan = reserved
            if plan != run["initial_plan"]:
                event(run, "reserve_family", reason=plan["alternative"]["hypothesis"])
        checks.unchanged(root, run)
        run.update(plan=plan, plan_start=len(run["experiments"]))
        event(run, "plan", plan=plan)
        save(root, run)
    payload = context(run)
    if step == 14 and (root / RECEIPT).exists():
        # If the writer died after scoring, only the reviewer may run again.
        # A reservation without a complete result remains blocked.
        receipt = checks.verify_receipt(root, run)
        work = dict(status="DONE", summary=f"Recovered final receipt {receipt['metric']}={receipt['score']}",
                    evidence=RECEIPT, insight=None, resolutions=[])
    else:
        if step == 14:
            require(run["max_calls"] - run["calls"] >= 6, "insufficient remaining budget for final audit")
        if step == 10:
            require(len(run["experiments"]) < run["max_experiments"], "experiment budget exhausted")
        work = call(root, run, backend, "scientist", payload, timeout)
    require(text(work["summary"]), "empty work summary")
    event(run, "work", **work)
    if work["status"] == "BLOCKED":
        return pause(run, work["summary"])
    require(work["status"] == "DONE", "invalid work status")
    idea_valid(work["insight"])
    checks.unchanged(root, run)
    try:
        artifact(root, work["evidence"])
        answers = resolutions(run, work)
        hashes = checks.verify(root, run)
        if step == 13:
            artifact(root, "errors.md")
    except (ValueError, KeyError) as exc:
        if run["frozen"]:
            raise
        return rewind(run, step, f"Verifier rejected step {step}: {exc}")
    if step == 3 and run.get("strategy") in ("adaptive", "calibrated"):
        contract = read(root, "contract.json")
        require(memory.key(contract["metric"]) == "mae" and contract["direction"] == "min",
                "adaptive recipes currently require tabular regression with minimized MAE")
        audit = call(root, run, backend, "auditor", dict(contract=contract), timeout)
        run["audit"] = adaptive.audit(audit)
        payload["objective_review"] = audit
        event(run, "objective_review", reason=audit["risk"])
    review = call(root, run, backend, "reviewer", dict(payload, work=work), timeout)
    review = challenge(root, run, backend, review, timeout)
    require(checks.verify(root, run) == hashes, "evidence changed during review")
    if step == 14:
        run["receipt_hash"] = digest(root / RECEIPT)
    if (step == 12 and run.get("strategy") == "calibrated"
            and len(run["experiments"]) - run["plan_start"] == 2
            and review["decision"] in ("PASS", "EXPERIMENT")):
        run["forecast"] = compare_proposals(root, run, backend, timeout)
        require(checks.verify(root, run) == hashes, "trial evidence changed during proposal review")
        event(run, "forecast", reason=run["forecast"]["evidence"], choice=run["forecast"]["choice"]["action"])
    decide(root, run, work, review, hashes, answers)


def drive(root, run, backend=invoke, timeout=900):
    while run["status"] == "running":
        print(f"Step {run['step']} · {TITLES[run['step']]} · {run['calls']} calls used", flush=True)
        try:
            tick(root, run, backend, timeout)
        except (Exception, KeyboardInterrupt) as exc:
            pause(run, f"{type(exc).__name__}: {exc}")
        save(root, run)
        report(root, run)
    return run


def report(root, run):
    lines = ["# Study report", "", run["objective"], "", f"**{run['status']}** · {run['reason']}",
             "", "## Reviewed gates", "", ", ".join(run["gates"]) or "None yet", "", "## Insights", ""]
    for item in run["insights"]:
        lines.extend([f"### Step {item['raised_at']} → {item['target_step']} · {item['status']}",
                      item["hypothesis"], "", item["evidence"], "", item["check"], ""])
        if "resolution" in item:
            result = item["resolution"]
            lines.extend([f"**{result['outcome']}** · {result['evidence']}", ""])
        if "review" in item:
            lines.extend([item["review"], ""])
    if run.get("audit"):
        audit = run["audit"]
        lines += ["## Objective review", "", audit["risk"], "", audit["diagnostic"], ""]
    if run.get("forecast"):
        f = run["forecast"]
        lines += ["## Competing experiments", "", f"Decision · {f['evidence']} · {f['paired']} paired studies",
                  f"Skeptical review · {f['review']}", ""]
        for name in ("planned", "alternative"):
            item = f[name]
            value = f["forecasts"][item["action"]]["expected"]
            expected = "unavailable" if value is None else f"{value:.2%}"
            lines.append(f"- {name} · {item['action']} · expected validation gain {expected} · {item['hypothesis']}")
        if run.get("calibration"):
            obs = run["calibration"]
            lines += ["", f"Trial four · {obs['recipe']} · observed capped validation gain {obs['observed']:.2%}"]
        lines.append("")
    if run.get("correction"):
        lines += ["## Targeted experiment", "", run["correction"]["hypothesis"],
                  run["correction"]["check"], ""]
    if run.get("references"):
        lines += ["## Eligible baselines", ""]
        for ref in run["references"]["models"]:
            lines.append(f"- {ref['recipe']} · validation {ref['score']} · rank {ref['selection_score']}")
        lines.append("")
    if run.get("plan"):
        lines += ["## Planned exploration", ""]
        for slot in SLOTS:
            item = run["plan"][slot]
            lines.extend([f"### {slot.title()} · {item['family']}", item["action"], "",
                          item["hypothesis"], "", item["check"], ""])
    if run.get("meta"):
        model = run["meta"]
        lines += ["## Scientific memory", "", model["reason"],
                  f"Source datasets · {model['sources']} · snapshot `{run['prior_hash']}`", ""]
        if run["status"] == "complete":
            lines += [f"Saved study `{run['study_id']}` after Gate D.", ""]
    lines += ["## Validation history", "", f"Selection method · {run.get('selection', 'validation')}", ""]
    for trial in run["experiments"]:
        lines.append(f"- Trial {trial['number']} · validation {trial['score']} · {trial['description']}")
        if "recipe" in trial:
            lines.append(f"  - {trial['recipe']} · lower bias {trial['low_bias']:.5g}"
                         f" · upper bias {trial['high_bias']:.5g}")
        if "meta_adjustment" in trial:
            lines.append(f"  - {trial['family']} · history from {trial['meta_sources']} datasets"
                         f" · adjustment {trial['meta_adjustment']:+.6g} · rank {trial['selection_score']:.6g}")
        if "fold_scores" in trial:
            lines.append(f"  - Selection score {trial['selection_score']:.6g} · folds {trial['fold_scores']}"
                         f" · standard error {trial['standard_error']:.6g}"
                         f" · validation weight {trial['validation_weight']:.0%}")
    if run["best"]:
        lines.append(f"\nSelected trial {run['best']['number']} · {run['best']['path']}")
    if run["status"] == "complete":
        score = checks.verify_receipt(root, run)
        lines += ["", f"Final holdout · {score['metric']} = {score['score']}"]
    lines += ["", "## Decision history", ""]
    for e in run["history"]:
        detail = e.get("reason") or e.get("summary") or e.get("gate") or ""
        if e["kind"] == "challenge":
            detail = ("Challenger selected. " if e["adopted"] else "Original proposal kept. ") + detail
        lines.append(f"- Step {e['step']} · {e.get('decision', e['kind'])} · {detail}")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def resume(root, run, approval=None, feedback=None):
    require(run["status"] != "complete", "this study is complete")
    checks.unchanged(root, run)
    if run["status"] == "waiting":
        gate = GATES[run["step"]]
        require(approval == gate and run["mode"] == "supervised", f"explicit --approve {gate} required")
        require(checks.verify(root, run) == run["pending"], "evidence changed since review")
        run["gates"][gate] = run.pop("pending")
        event(run, "passed", gate=gate, by="human after reviewer and verifier")
        advance(root, run)
    else:
        require(approval is None, "no pending approval")
        if run["status"] == "blocked":
            require(text(feedback), "resolve the blocker and supply --feedback")
            run.update(status="running", reason=feedback)
            event(run, "feedback", reason=feedback)
    save(root, run)
    report(root, run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--timeout", type=int, default=900, help="seconds per Codex call")
    sub = parser.add_subparsers(dest="action", required=True)
    new = sub.add_parser("run", help="create a study and run Codex")
    new.add_argument("--objective", required=True)
    new.add_argument("--mode", choices=("autonomous", "supervised"), required=True)
    new.add_argument("--strategy", choices=("reflection", "planned", "meta", "adaptive", "calibrated"), default="reflection",
                     help="calibrated preserves the reviewed search unless independent evidence supports a change")
    new.add_argument("--dataset-id", help="stable dataset identity across splits and studies, required for memory strategies")
    new.add_argument("--memory", type=Path, help="local SQLite study archive shared by meta runs")
    new.add_argument("--selection", choices=("uncertainty", "validation"), default="validation",
                     help="validation alone (default), or combine with three training folds")
    new.add_argument("--challenger", action="store_true",
                     help="invite a blind alternative before a requested adaptive experiment")
    new.add_argument("--max-calls", type=int, default=120)
    new.add_argument("--experiments", type=int, help="default 4 for calibrated search, 10 otherwise")
    new.add_argument("--patience", type=int, default=3)
    sub.add_parser("status")
    again = sub.add_parser("resume")
    again.add_argument("--approve", choices=list(GATES.values()))
    again.add_argument("--feedback")
    args = parser.parse_args(argv)
    root = args.project.resolve() / "ml_pipeline"
    if args.action == "status":
        run = read(root, WORKFLOW)
    else:
        require(args.timeout > 0, "timeout must be positive")
        require(not root.is_symlink(), "use a project-local study directory")
        with (root.parent / ".ml-pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "run":
                run = start(root, args.objective, args.mode, args.max_calls, args.experiments, args.patience,
                            args.strategy, args.selection, args.challenger, args.dataset_id, args.memory)
            else:
                run = read(root, WORKFLOW)
                require(run.get("worker") != "csv", "CSV studies cannot resume with the general agent. Review the CSV report.")
                resume(root, run, args.approve, args.feedback)
            drive(root, run, timeout=args.timeout)
    print(json.dumps({k: run[k] for k in ("mode", "status", "step", "calls", "reason")}))
    return int(run["status"] == "blocked" and args.action != "status")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"ml-pipeline: {exc}")
