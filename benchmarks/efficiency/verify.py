"""Export de-identified aggregate evidence or audit the published timings without new model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE / "results.json"
NAMES = ("wine", "iris", "ozone")
VERSIONS = ("v10", "v11")


def read(path):
    return json.loads(path.read_text())


def export(work):
    import sys

    sys.path.insert(0, str(HERE.parents[1] / "lib"))
    import mlpipeline_checks as checks

    results = {}
    for name in NAMES:
        results[name] = {}
        for version in VERSIONS:
            root = work / f"{name}-{version}" / "ml_pipeline"
            state = read(root / "workflow.json")
            checks.unchanged(root, state)
            receipt = checks.verify_receipt(root, state)
            assert state["status"] == "complete"
            d = read(root / "study.json")
            assert receipt["score"] == d["holdout"]
            assert state["best"]["score"] == next(
                t["score"] for t in d["validation"] if t["family"] == d["selected"]
            )
            d.update(
                calls=read(root / "ai.json"),
                partition=read(root / checks.GUARD),
                receipt=receipt,
                model_sha256=state["best"]["digest"],
            )
            results[name][version] = d
    # A rejected development attempt never reached the split. Retain the actual feedback and cost.
    failed = work / "wine-grouping-block" / "ml_pipeline"
    if failed.exists():
        assert not (failed / ".test_used.json").exists()
        results["blocked"] = dict(
            seconds=read(failed / "study.json")["seconds"], calls=read(failed / "ai.json"), stage=3
        )
    return results


def verify(results):
    totals = {version: dict(seconds=0, calls=0, input=0, cached=0, output=0) for version in VERSIONS}
    ratios = []
    for name in NAMES:
        a, b = [results[name][v] for v in VERSIONS]
        for key in (
            "input_sha256",
            "partition",
            "contract",
            "features",
            "baseline",
            "validation",
            "selected",
            "holdout",
            "receipt",
            "model_sha256",
        ):
            if key == "partition":
                assert {k: v for k, v in a[key].items() if k != "created"} == {
                    k: v for k, v in b[key].items() if k != "created"
                }, (name, key)
            else:
                assert a[key] == b[key], (name, key)
        for version, d in zip(VERSIONS, (a, b)):
            assert d["status"] == "complete" and d["gates"] == list("ABCD")
            assert d["partition"]["test_touches"] == 1
            assert d["receipt"]["test_fingerprint"] == d["partition"]["test_fingerprint"]
            assert d["receipt"]["score"] == d["holdout"]
            assert len(d["validation"]) == 3
            assert d["ai_calls"] == len(d["calls"]) == (45 if version == "v10" else 4)
            assert all(c["decision"] == "PASS" and c["reason"] and c["seconds"] > 0 for c in d["calls"])
            assert [
                c["step"] for c in d["calls"] if c["role"] == "reviewer" and c["step"] in (3, 8, 12, 16)
            ] == ([3, 8, 12, 12, 12, 16] if version == "v10" else [3, 8, 12, 16])
            assert d["seconds"] >= sum(c["seconds"] for c in d["calls"]) - 0.1
            total = totals[version]
            total["seconds"] += d["seconds"]
            total["calls"] += d["ai_calls"]
            for c in d["calls"]:
                for dest, src in (
                    ("input", "input_tokens"),
                    ("cached", "cached_input_tokens"),
                    ("output", "output_tokens"),
                ):
                    total[dest] += c["usage"][src]
        ratios.append(a["seconds"] / b["seconds"])
        print(
            name,
            a["seconds"],
            b["seconds"],
            round(ratios[-1], 2),
            b["selected"],
            b["contract"]["metric"],
            b["holdout"],
        )
    print(totals)
    print("Median paired speedup", round(median(ratios), 2))
    for k in ("calls", "seconds", "input", "output"):
        print(k, "reduction %", round(100 * (1 - totals["v11"][k] / totals["v10"][k]), 2))
    if "blocked" in results:
        item = results["blocked"]
        assert item["calls"][-1]["decision"] == "BLOCK"
        print("Additional blocked attempt", item["seconds"], "seconds,", len(item["calls"]), "calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="read completed study directories, verify and write results"
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Use standard Python with assertions enabled.")
    results = export(args.export) if args.export else read(DATA)
    verify(results)
    if args.export:
        DATA.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
