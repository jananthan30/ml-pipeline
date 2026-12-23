"""Decide whether to replace trial four using only prior development evidence."""
from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, stdev

from mlpipeline_adaptive import MENU, correction, proposal
from mlpipeline_checks import number, require, text
from mlpipeline_memory import key, summarize

SEED = Path(__file__).with_name("mlpipeline_calibration_seed.json")
MIN_PAIRS = 5
MARGIN = .01
MAX_GAIN = .5


def summarize_study(record):
    """Strip narrative, selected winner and final test results before transfer."""
    ratios = defaultdict(list)
    for trials in record["runs"]:
        if not trials or trials[0].get("recipe", trials[0].get("description")) != "B0":
            continue
        base = trials[0]["score"]
        if not number(base) or base <= 0:
            continue
        for trial in trials:
            code = trial.get("recipe", trial.get("description"))
            if code in MENU and number(trial["score"]) and trial["score"] >= 0:
                ratios[code].append(trial["score"]/base)
    row = summarize(record)
    row["ratios"] = {k: mean(v) for k, v in ratios.items()}
    observation = record.get("calibration")
    if observation and observation["recipe"] in ratios and number(observation.get("error")):
        require(abs(observation["error"]) <= MAX_GAIN, "invalid historical forecast residual")
        row["residual"] = {observation["recipe"]: observation["error"]}
    return row


def snapshot(path):
    rows = json.loads(SEED.read_text())
    if path.exists():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for payload, in db.execute("SELECT payload FROM studies ORDER BY id"):
                record = json.loads(payload)
                if record["metric"] == "mae" and record["direction"] == "min":
                    rows.append(summarize_study(record))
    return rows


def independent(records, query):
    """Exclude the target and aliases, collapsing studies linked by ID or split."""
    parent = {}

    def find(name):
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    owner = {}
    for r in [query, *records]:
        name = key(r["dataset"])
        for fp in r["fingerprints"]:
            parent[find(name)] = find(owner.setdefault(fp, name))
    excluded = find(key(query["dataset"]))
    groups = defaultdict(list)
    for r in records:
        name = find(key(r["dataset"]))
        if name != excluded and r["metric"] == "mae" and r["direction"] == "min":
            groups[name].append(r)
    tasks = []
    for rows in groups.values():
        result = {}
        for field in ("ratios", "residual"):
            values = defaultdict(list)
            for row in rows:
                for code, x in row.get(field, {}).items():
                    if code in MENU and number(x):
                        values[code].append(x)
            result[field] = {k: mean(v) for k, v in values.items()}
        if result["ratios"]:
            tasks.append(result)
    return tasks


def gain(best, score):
    """Bound extreme gains and account for the option to retain the incumbent."""
    return min(MAX_GAIN, max(0., 1-score/best)) if best > 0 else 0.


def evaluate(records, query, trials, primary, focus):
    """Compare two unscored proposals after three trials on the current preparation."""
    require(len(trials) == 3 and trials[0]["recipe"] == "B0", "three trials starting with B0 required")
    require(all(number(t["score"]) and t["score"] >= 0 for t in trials), "invalid development MAE")
    code = primary.get("action")
    require(code in MENU and code not in {t["recipe"] for t in trials} and text(primary.get("hypothesis")),
            "expected an untried fourth recipe and a hypothesis")
    planned = proposal(code, primary["hypothesis"], "Beat the current validation MAE.")
    alternative = correction(trials, focus)
    alt = alternative["action"]
    tasks = independent(records, query)
    base = trials[0]["score"]
    best = min(t["score"] for t in trials)
    target = best/base if base else 0.
    forecasts = {}
    estimates = {}
    for c in (code, alt):
        errors = [t["residual"][c] for t in tasks if c in t["residual"]]
        # Five neutral pseudo-observations shrink the correction in a short track record.
        bias = sum(errors)/(len(errors)+5)
        values = {i: max(0., min(MAX_GAIN, gain(target, t["ratios"][c])+bias))
                  for i, t in enumerate(tasks) if c in t["ratios"]}
        estimates[c] = values
        forecasts[c] = dict(expected=mean(values.values()) if values and target else None,
                            sources=len(values), correction=bias, past_forecasts=len(errors))
    paired = sorted(estimates[code].keys() & estimates[alt].keys())
    delta = [estimates[alt][i]-estimates[code][i] for i in paired]
    advantage = mean(delta) if paired else None
    lower = advantage - 2*stdev(delta)/math.sqrt(len(delta)) if len(delta) >= 2 else None
    wins = sum(d > 0 for d in delta)
    if alt == code:
        reason = "agreement"
    elif not target:
        reason = "zero_error"
    elif len(delta) < MIN_PAIRS:
        reason = "sparse"
    elif lower <= MARGIN or 3*wins < 2*len(delta):
        reason = "weak"
    else:
        reason = "supported"
    return dict(planned=planned, alternative=alternative, forecasts=forecasts, incumbent=best,
                paired=len(delta), wins=wins, advantage=advantage, lower=lower, evidence=reason)


def resolve(decision, preferred, rationale):
    primary = decision["planned"]
    alt = decision["alternative"]
    require(preferred in (primary["action"], alt["action"]) and text(rationale), "invalid review")
    replace = decision["evidence"] == "supported" and preferred == alt["action"]
    return dict(decision, preferred=preferred, review=rationale, replaced=replace,
                choice=alt if replace else primary)


def observe(decision, trial):
    code = decision["choice"]["action"]
    require(trial["recipe"] == code and number(trial["score"]) and trial["score"] >= 0,
            "outcome does not match the selected experiment")
    expected = decision["forecasts"][code]["expected"]
    actual = gain(decision["incumbent"], trial["score"])
    return dict(recipe=code, expected=expected, observed=actual,
                error=actual-expected if expected is not None else None)
