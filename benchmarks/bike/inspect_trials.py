"""Open with marimo edit benchmarks/bike/inspect_trials.py. Offline, no refitting."""
import marimo
__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import json
    import marimo as mo
    import matplotlib.pyplot as plt
    data = json.loads((Path(__file__).parent / "results.json").read_text())
    labels = ["Original plan", "Execution only", "Reflection"]
    return data, labels, mo, plt


@app.cell
def _(data, labels, mo):
    mo.vstack([mo.md("# Does an independent AI review improve this forecast?"),
               mo.md("One Capital Bikeshare study · Calendar inputs only · Four candidate fits each"),
               mo.ui.table([{"Workflow":name, "Selected trial":row["selected"],
                             "Validation MAE":round(row["validation_mae"],2),
                             "Test MAE":round(row["test"]["mae"],2),
                             "AI calls":row["usage"]["calls"]} for name,row in zip(labels,data["arms"])],
                             selection=None)])
    return


@app.cell
def _(labels, mo):
    mode = mo.ui.dropdown(labels, value=labels[2],label="Workflow")
    trial = mo.ui.slider(1,4,step=1,value=2,show_value=True,label="Trial")
    mo.hstack([mode,trial], justify="start",gap=2)
    return mode, trial


@app.cell
def _(data, labels, mo, mode, plt, trial):
    _fig,_ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    for _name,_arm,_color in zip(labels,data["arms"],["#405471","#076997","#007660"]):
        _vals=[t["validation"]["mae"] for t in _arm["trials"]]
        _ax.plot([1,2,3,4],_vals,marker="o",lw=2.5 if _name==mode.value else 1,
                 color=_color,alpha=1 if _name==mode.value else .35,label=_name)
        if _name==mode.value:
            _ax.scatter([trial.value],[_vals[trial.value-1]],color=_color,s=110,zorder=4)
    _ax.set(xticks=[1,2,3,4],xlabel="Trial",ylabel="Validation MAE · rentals per hour")
    _ax.legend(frameon=False)
    _ax.spines[["top","right"]].set_visible(False)
    _chosen=data["arms"][labels.index(mode.value)]["trials"][trial.value-1]
    _note=[mo.md("**Hypothesis**  "+_chosen["hypothesis"]), mo.md("**Validation MAE**  "+str(round(_chosen["validation"]["mae"],2)))]
    if "review" in _chosen:
        _note.extend([mo.md("**Reviewer observation**  "+_chosen["review"]["observation"]),
                      mo.md("**Decision**  "+_chosen["review"]["implication"])])
    mo.vstack([_fig,*_note,mo.md("**Settings**"), mo.json(_chosen["config"])])
    return


if __name__ == "__main__":
    app.run()
