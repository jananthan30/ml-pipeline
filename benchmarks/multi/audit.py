"""Deterministic evidence checks to accompany the AI's gate assessment."""
from pathlib import Path

import numpy as np
import pandas as pd

from datasets import ARMS, SOURCES, get
from menu import MENU
from mlpipeline_checks import digest, read, snapshot, verify_split


def audit(root, final=False):
    meta = get(root / "contract.json")
    split = verify_split(root, meta, tested=final)
    rows = get(root / "trials.json")
    assert list(rows) == list(ARMS)
    assert len(list((root / "decisions").glob("*.json"))) == 17
    assert len(list((root / "figures").glob("12*.png"))) >= 2
    assert len(rows["planned"]["insights"]) == 4
    for arm, row in rows.items():
        trials = row["trials"]
        codes = [t["chosen"]["action"] for t in trials]
        assert len(codes) == len(set(codes)) == 4 and codes[0] == "B0"
        assert trials[0]["validation"] == rows["original"]["trials"][0]["validation"]
        if arm == "planned":
            assert len({MENU[k][0] for k in codes[:3]}) == 3
            assert all(i["status"] == "resolved" for i in row["insights"])
        if arm in ("planned", "reflection"):
            assert all(t["observation"] and t["proposed"] for t in trials[1:])
        if arm == "original":
            assert [t["chosen"] for t in trials] == get(root / "plans.json")["original"]
        best = row["best"]
        assert best["number"] == 1 + int(np.argmin([t["validation"]["mae"] for t in trials]))
        assert digest(root / "arms" / arm / best["path"]) == best["digest"]
        assert best["score"] == trials[best["number"]-1]["validation"]["mae"]
    if final:
        frozen = get(root / "freeze.json")
        assert snapshot(root, frozen) == frozen
        receipt = read(root, ".test_used.json")
        assert receipt["test_fingerprint"] == split["test_fingerprint"]
        assert receipt["metric"] == "planned_minus_reflection"
        result = get(root / "results.json")
        assert result["paired"]["reflection"]["delta"] == receipt["score"]
        units = pd.read_csv(root / "errors_by_unit.csv")
        assert units.n.sum() == split["n_test"] == result["n"]
        for a in ARMS:
            assert abs(units[a].sum()/units.n.sum() - result["test"][a]["mae"]) < 1e-10
    else:
        assert not (root / ".test_used.json").exists()
    print(root.parent.name, {a: v["best"]["description"] for a, v in rows.items()},
          "test touches", split["test_touches"])


if __name__ == "__main__":
    import sys
    for name in SOURCES:
        audit(Path(sys.argv[1]).resolve()/name/"ml_pipeline", "--final" in sys.argv)
