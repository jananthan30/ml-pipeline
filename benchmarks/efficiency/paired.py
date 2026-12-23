"""Bounded controller comparison. Run in a NEW work directory, once per arm and dataset."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "75e8876732c1f8ce35ae2ed3bce68f67c82f5503"
ARGS = argparse.ArgumentParser(description=__doc__)
ARGS.add_argument("version", choices=["v10", "v11"])
ARGS.add_argument("dataset", choices=["iris", "wine", "ozone"])
ARGS.add_argument("workdir", type=Path)
args = ARGS.parse_args()
work = args.workdir.resolve()
sys.path.insert(0, str(ROOT / "lib"))
if args.version == "v10":
    sys.path.insert(0, str(work / "baseline/lib"))

import mlpipeline_agent as controller  # noqa: E402  (use the selected controller checkout)
import mlpipeline_csv as csv  # noqa: E402  (use the selected controller checkout)

if args.version == "v10":
    original = subprocess.check_output(["git", "show", BASE + ":lib/mlpipeline_agent.py"], cwd=ROOT)
    assert Path(controller.__file__).read_bytes() == original


class StepReview(csv.Study):
    """The original controller dispatches an independent scientist and critic per step."""

    def __call__(self, project, role, ctx, timeout):
        step = ctx["step"]
        if role == "reviewer" and step in csv.GATES and (step != 12 or len(self.trials) == 3):
            return super().__call__(project, role, ctx, timeout)
        if role == "planner":
            self.summary["fixed_plan"] = csv.PLANS
        result = super().__call__(project, role, ctx, timeout)
        reply = self.ask(role, step, (), timeout)
        if role == "planner":
            if reply["decision"] != "PASS":
                raise ValueError(reply["reason"])
            for item in result.values():
                item["check"] += " Plan review — " + reply["reason"]
        elif role == "scientist":
            if reply["decision"] != "PASS":
                result["status"] = "BLOCKED"
            result["summary"] += " " + reply["reason"]
            self.summary["scientist"] = reply["reason"]
        else:
            result.update(
                decision="PASS" if reply["decision"] == "PASS" else "ESCALATE", reason=reply["reason"]
            )
            self.summary.pop("scientist", None)
        return result


def checkpoint(root, gate):
    def git(*cmd):
        subprocess.run(["git", *cmd], cwd=root.parent, check=True, stdout=subprocess.DEVNULL)

    if gate == "A":
        git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", f"ml-pipeline: Gate {gate} approved")
    git("tag", "gate-" + gate)


tasks = {
    "wine": [
        "--target",
        "target",
        "--objective",
        "Classify the cultivar of one Italian wine from measured chemical properties.",
    ],
    "iris": [
        "--target",
        "target",
        "--objective",
        "Classify a flower species from measured sepal and petal dimensions.",
    ],
    "ozone": [
        "--target",
        "Ozone",
        "--time",
        "date",
        "--objective",
        "Estimate daily ozone in ppb from same-day weather measurements on later New York dates. Concurrent estimation, no advance forecast.",
    ],
}
cfg = csv.parse(
    [
        "run",
        str(work / "data" / (args.dataset + ".csv")),
        *tasks[args.dataset],
        "--output",
        str(work / (args.dataset + "-" + args.version)),
        "--max-calls",
        "45" if args.version == "v10" else "4",
    ]
)
sys.exit(csv.run_study(cfg, StepReview if args.version == "v10" else csv.Study, checkpoint))
