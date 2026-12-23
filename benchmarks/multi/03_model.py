import marimo
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    from datasets import get
    from models import baselines
    root = Path(__file__).resolve().parent
    if not (root / "baseline.json").exists():
        baselines(root)
    mo.vstack([mo.md("## Reference predictions"), get(root / "baseline.json")])
    return get, mo, root


@app.cell
def _(mo, root):
    from trials import first_trials, search, validate
    if not (root / "start.json").exists():
        first_trials(root)
    if not (root / "completed.json").exists():
        search(root)
    if not (root / "trials.json").exists():
        validate(root)
    mo.vstack([mo.image(str(p)) for p in sorted((root / "figures").glob("1[0-2]*.png"))])
    return


if __name__ == "__main__":
    app.run()
