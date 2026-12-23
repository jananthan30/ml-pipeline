import marimo
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    from datasets import inspect, get
    root = Path(__file__).resolve().parent
    if not (root / "eda.json").exists():
        inspect(root, root.parent.name, root.parents[2])
    mo.vstack([mo.md("## Training preview"), get(root / "inspection.json"), get(root / "eda.json"),
               *[mo.image(str(p)) for p in sorted((root / "figures").glob("0[12]*.png"))]])
    return (root,)


@app.cell
def _(root):
    from datasets import define
    if not (root / "contract.json").exists():
        define(root, root.parent.name)
    return


if __name__ == "__main__":
    app.run()
