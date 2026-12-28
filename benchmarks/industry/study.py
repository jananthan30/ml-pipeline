"""Run from a separate study directory with data/ and lib plus this folder on PYTHONPATH."""

import json
import sys
import traceback
from datetime import date
from pathlib import Path

import joblib
import mlpipeline_csv as csv
import pandas as pd
from mlpipeline_csv import digest, guard
from tasks import TASKS, prepare


def save(w, stage):
    w.apps = {}
    joblib.dump(w, w.root / (stage + ".joblib"), compress=1)


def start(name, root):
    path, y, time, group = prepare(Path.cwd(), name)
    args = csv.parse(["run", str(path), "--target", y])
    args.time, args.group = time, group
    # The published comparison scored the last sorted class for every arm.
    labels = guard.numbers_or_text(pd.read_csv(path, dtype=str)[y].dropna())
    if labels.nunique() == 2:
        args.positive = str(labels.max())
    w = csv.Study(args, root)
    w.note("# " + name + " · AI reviewed paired study")
    w.summary["sha256"] = digest(Path("data") / path.name)
    return w


def run(name, stage):
    root = Path("studies") / name / "ml_pipeline"
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if (root / (stage + ".joblib")).exists():
        return
    if stage == "A":
        w = start(name, root)
    else:
        prev = chr(ord(stage) - 1)
        assert (root / ("gate-" + prev + ".json")).exists()
        w = joblib.load(root / (prev + ".joblib"))
    begin, end = dict(A=(1, 3), B=(4, 8), C=(9, 12), D=(13, 16))[stage]
    if stage in "CD":
        from compare import phase

    def execute(step):
        if step == 6:
            w.train, w.val, _ = w.partition()
            assert w.train.equals(w.raw)
            s = csv.read(root, csv.checks.GUARD)
            w.summary["split"] = {
                k: s[k] for k in ("split", "n_train", "n_val", "n_test", "duplicates_dropped")
            }
            w.chart(
                6,
                "Disjoint partitions",
                {k: s["n_" + k] for k in ("train", "val", "test")},
                "Only training and validation rows are saved for development.",
            )
            msg = str(w.summary["split"])
        elif step >= 9:
            msg = phase(w, step)
        else:
            w.execute(step)
            if step == 1:
                assert w.profile["traits"]["task"] in ("binary", "multiclass", "regression")
                w.chart(
                    1,
                    "Training schema",
                    {"rows": len(w.raw), "columns": len(w.raw.columns)},
                    "Only training observations inform the profile and input contract.",
                )
            return
        w.note(f"- [x] {step:02} {csv.agent.TITLES[step]} — {msg}")

    app = csv.notebook(root, begin)
    for step in range(begin, end + 1):
        app.run(defs={"step": step, "execute": execute})
    if stage == "B":
        del w.raw, w.clean, w.source
    w.write(stage + ".json", w.summary)
    save(w, stage)
    print("OK", stage, name, flush=True)


def approve(stage, reason):
    assert reason.strip()
    for name in TASKS:
        root = Path("studies") / name / "ml_pipeline"
        evidence = root / (stage + ".json")
        audit = root / ("gate-" + stage + ".json")
        if audit.exists():
            continue
        record = dict(
            gate=stage,
            reviewer="Codex",
            decision="PASS",
            date=str(date.today()),
            reason=reason,
            evidence=digest(evidence),
        )
        audit.write_text(json.dumps(record, indent=2))
        with (root / "PIPELINE.md").open("a") as f:
            f.write(f"- Gate {stage}: approved {date.today()} — AI review · {reason}\n")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "approve":
        approve(*sys.argv[2:])
    else:
        failed = []
        for name in sys.argv[2:] or TASKS:
            try:
                run(name, stage)
            except Exception:
                traceback.print_exc()
                print("FAIL", stage, name, flush=True)
                failed.append(name)
        if failed:
            sys.exit(str(failed))
