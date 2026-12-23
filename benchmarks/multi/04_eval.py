import marimo
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    from datasets import get
    from scoring import analyze
    root = Path(__file__).resolve().parent
    if not (root / "freeze.json").exists():
        analyze(root)
    mo.vstack([mo.md("## Validation error analysis"), mo.image(str(root / "figures/13_calibration.png"))])
    return get, mo, root


@app.cell
def _(get, mo, root):
    import os
    from scoring import final, finish
    if os.environ.get("ML_JOINT_FINAL") == "1" and not (root / "done.json").exists():
        if not (root / ".test_used.json").exists():
            final(root)
        finish(root)
    mo.vstack([mo.md("## Joint final evaluation"), get(root / "results.json") if (root / "done.json").exists()
               else mo.md("Waiting for all five studies to freeze.")])
    return


if __name__ == "__main__":
    app.run()
