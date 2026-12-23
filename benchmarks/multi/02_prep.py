import marimo
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    from prepare import prepare
    from datasets import get
    root = Path(__file__).resolve().parent
    if not (root / "prepared.json").exists():
        prepare(root)
    mo.vstack([mo.md("## Split and training-only transformations"), get(root / "prepared.json"),
               *[mo.image(str(p)) for p in sorted((root / "figures").glob("0[4-8]*.png"))]])
    return


if __name__ == "__main__":
    app.run()
