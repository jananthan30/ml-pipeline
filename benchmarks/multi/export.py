"""Package completed studies without raw inputs, model binaries or private paths."""
import csv
import sys
from pathlib import Path

from audit import audit
from datasets import ARMS, SOURCES, get, write
from menu import MENU


def export(studies, out):
    out.mkdir(exist_ok=True)
    tasks = {}
    with (out / "absolute-errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dataset", "unit", "n", *ARMS])
        for name, (slug, _, target, objective, checksum) in SOURCES.items():
            root = studies / name / "ml_pipeline"
            audit(root, final=True)
            assert (root / "gate-D.json").exists()
            records = {p.stem: get(p) for p in sorted((root / "decisions").glob("*.json"))}
            usage = {}
            for arm in ARMS:
                calls = [v for key, v in records.items() if key.split("-")[0] == arm]
                usage[arm] = dict(calls=len(calls), seconds=round(sum(v["seconds"] for v in calls), 2),
                                  tokens=sum(v["tokens"] or 0 for v in calls))
            tasks[name] = dict(source="https://archive.ics.uci.edu/dataset/" + slug,
                archive_sha256=checksum, target=target, objective=objective,
                models=sorted({v["model"] for v in records.values()}),
                split=get(root/"prepared.json"), inspection=get(root/"inspection.json"),
                eda=get(root/"eda.json"), baselines=get(root/"baseline.json"), usage=usage,
                selection=get(root/"trials.json"), final=get(root/"results.json"),
                receipt=get(root/".test_used.json"), touches=get(root/".guard_state.json")["test_touches"])
            with (root / "errors_by_unit.csv").open() as raw:
                for i, row in enumerate(csv.DictReader(raw)):
                    writer.writerow([name, i, row["n"], *[row[key] for key in ARMS]])
    write(out / "results.json", dict(menu=MENU, tasks=tasks))


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
