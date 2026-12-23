"""Transfer relative validation losses across completed studies. Only the controller writes memory."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from mlpipeline_checks import GUARD, number, read, require, text

SEED = Path(__file__).with_name("mlpipeline_meta_seed.json")
STRENGTH = .25
MIN_SOURCES = 3


def key(value):
    require(text(value), "use a stable, nonempty dataset or family identifier")
    return " ".join(value.casefold().split())


def traits(root, dataset):
    state = read(root, GUARD)
    contract = read(root, "contract.json")
    width = contract.get("feature_count")
    if width is None:
        width = len([c for c in contract["available_information"].split(",") if c.strip()])
    require(type(width) is int and width > 0, "feature_count must be a positive integer")
    scheme = "time" if state["time_col"] else "group" if state["group_col"] else "random"
    return dict(dataset=key(dataset), train=state["n_train"], features=width, scheme=scheme,
                metric=key(contract["metric"]), direction=contract["direction"],
                fingerprints=[state[k + "_fingerprint"] for k in ("train", "val", "test")])


def summarize(record):
    """Only comparable development scores enter the learner. Never include free text or test scores."""
    result = {k: record[k] for k in ("dataset", "train", "features", "scheme", "metric",
                                     "direction", "fingerprints")}
    result["dataset"] = key(result["dataset"])
    scores = defaultdict(list)
    for trials in record["runs"]:
        opening = trials[0]
        scale = opening["score"]
        if not number(scale) or scale <= 0:
            continue
        within = defaultdict(list)
        for trial in trials[1:]:
            family = key(trial["family"])
            if family == key(opening["family"]):
                continue
            loss = trial["score"]
            require(number(loss) and loss >= 0, "invalid historical loss")
            within[family].append(max(-.5, min(.5, loss/scale - 1)))
        for family, values in within.items():
            scores[key(opening["family"]), family].append(mean(values))
    result["effects"] = [[a, b, mean(v)] for (a, b), v in sorted(scores.items())]
    return result


def snapshot(path):
    """Pin a compact numeric snapshot once, including on studies that later rewind."""
    rows = json.loads(SEED.read_text())
    if path.exists():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows.extend(json.loads(item[0]) for item in db.execute(
                "SELECT payload FROM studies ORDER BY id"))
    return [summarize(row) for row in rows
            if row["metric"] == "mae" and row["direction"] == "min"]


def learn(records, query):
    """Each independent dataset has one vote per family pair, regardless of repeats."""
    if query["metric"] != "mae" or query["direction"] != "min":
        return dict(sources=0, priors={}, reason="Transfer currently supports minimized MAE only")
    blocked = {query["dataset"]}
    blocked.update(r["dataset"] for r in records if set(query["fingerprints"]) & set(r["fingerprints"]))
    per_task = defaultdict(list)
    for r in records:
        if (r["dataset"] in blocked or r["metric"] != query["metric"]
                or r["direction"] != query["direction"]):
            continue
        distance = (abs(math.log2(r["train"]/query["train"]))
                    + abs(math.log2(r["features"]/query["features"]))
                    + 2 * (r["scheme"] != query["scheme"]))
        for opening, family, loss in r["effects"]:
            per_task[opening, family, r["dataset"]].append((1/(1+distance), loss))
    pairs = defaultdict(list)
    for (opening, family, _), entries in per_task.items():
        pairs[opening, family].append((mean(w for w, _ in entries), mean(v for _, v in entries)))
    priors = {}
    for (opening, family), values in pairs.items():
        if len(values) >= MIN_SOURCES:
            estimate = sum(w * v for w, v in values) / sum(w for w, _ in values)
            priors.setdefault(opening, {})[family] = dict(relative_loss=estimate, count=len(values))
    return dict(sources=len({k[2] for k in per_task}), priors=priors,
                reason="Weighted historical MAE" if priors else "Too few independent sources")


def adjust(run, result, ranking):
    family = key(result.get("family"))
    trials = run["experiments"][run["plan_start"]:]
    opening = trials[0] if trials else result
    pair = run["meta"]["priors"].get(key(opening["family"]), {}).get(family)
    penalty = STRENGTH * opening["score"] * pair["relative_loss"] if pair else 0.
    score = ranking["selection_score"] + penalty
    require(number(score), "non-finite transfer score")
    return dict(ranking, selection_score=score, family=result["family"],
                meta_adjustment=penalty, meta_sources=pair["count"] if pair else 0)


def append(path, study_id, record):
    """One immutable row per completed study, safe to replay after an interrupted save."""
    body = json.dumps(record, allow_nan=False, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS studies(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO studies VALUES (?, ?)", (study_id, body))
        saved, = db.execute("SELECT payload FROM studies WHERE id=?", (study_id,)).fetchone()
        require(saved == body, "conflicting scientific memory record")


def commit(root, run, receipt):
    require(set(run["gates"]) == set("ABCD") and run["step"] == 16, "memory requires Gate D")
    trials = run["experiments"][run["plan_start"]:]
    record = dict(**traits(root, run["dataset_id"]), runs=[trials], plan=run["plan"],
                  insights=run["insights"], selected=run["best"]["number"], test=receipt["score"],
                  receipt_hash=run["receipt_hash"], selection=run["selection"],
                  prior_hash=run["prior_hash"], version="0.8.0")
    if run.get("strategy") in ("adaptive", "calibrated"):
        record.update(version="0.9.0", strategy="adaptive", selected_recipe=run["best"]["recipe"],
                      baselines=run["references"]["models"], objective_review=run["audit"],
                      initial_plan=run["initial_plan"], correction=run["correction"])
    if run.get("strategy") == "calibrated":
        record.update(version="1.0.0", strategy="calibrated", forecast=run["forecast"],
                      calibration=run["calibration"])
    append(Path(run["memory_path"]), run["study_id"], record)


def checksum(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
