"""Prepare a new benchmark directory before running paired.py."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris, load_wine

work = Path(sys.argv[1]).resolve()
data = work / "data"
data.mkdir(parents=True, exist_ok=True)
base = work / "baseline"
base.mkdir(exist_ok=True)
root = Path(__file__).resolve().parents[2]
if not (base / "lib/mlpipeline_agent.py").exists():
    archive = subprocess.check_output(
        ["git", "archive", "75e8876732c1f8ce35ae2ed3bce68f67c82f5503", "lib", "hooks", "skills"], cwd=root
    )
    subprocess.run(["tar", "-xf", "-", "-C", str(base)], input=archive, check=True)
for key, loader in [("wine", load_wine), ("iris", load_iris)]:
    loader(as_frame=True).frame.to_csv(data / (key + ".csv"), index=False)
raw = data / "airquality.csv"
if not raw.exists():
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/airquality.csv",
            "-o",
            str(raw),
        ],
        check=True,
    )
df = pd.read_csv(raw)
df["date"] = pd.to_datetime(dict(year=1973, month=df.Month, day=df.Day))
df.drop(columns=["Month", "Day", "rownames"]).to_csv(data / "ozone.csv", index=False)
