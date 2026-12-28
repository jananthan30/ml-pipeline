"""A self-contained study report. No web server, telemetry or CSV rows."""

from html import escape
from pathlib import Path

from mlpipeline_checks import GATES


def esc(value):
    return escape(str(value))


def render(study, data, titles, active=None):
    running = data["status"] == "running"
    refresh = '<meta http-equiv="refresh" content="2">' if running else ""
    completed = {item["step"] for item in study.steps}
    host = {"codex": "Codex", "claude": "Claude Code"}[data["host"]]
    steps = []
    for i, title in enumerate(titles[1:], 1):
        state = "done" if i in completed else "waiting"
        if running and active == i:
            state = "current"
        mark = "✓" if state == "done" else str(i)
        gate = " · Gate " + GATES[i] if i in GATES else ""
        steps.append(f'<li class="{state}"><span>{mark}</span>{esc(title + gate)}</li>')
    rows = "".join(
        f"<tr><td>{esc(t['family'])}</td><td>{t['score']:.5g}</td></tr>" for t in study.trials
    )
    metric = esc(getattr(study, "metric", ""))
    log = "".join(
        f"<p><b>Gate {GATES[c['step']]} · {esc(c['decision'])}</b><br>{esc(c['reason'])}</p>"
        for c in reversed(study.calls)
        if c["role"] == "reviewer" and c["step"] in GATES
    )
    status = esc(data["status"].capitalize())
    label = f"{len(completed)} of 16 steps"
    if running and active:
        status = f"Step {active} · {esc(titles[active])}"
        if active in GATES and active in completed:
            status = f"{host} is reviewing Gate {GATES[active]}"
    outcome = "Locked until Gate C passes"
    if "holdout" in data:
        outcome = f"{data['holdout']:.6g}"
    elif "C" in data["gates"]:
        outcome = "Pending evaluation"
    last = (
        study.steps[-1]["result"]
        if study.steps
        else "Reading the input and checking the prediction target."
    )
    reason = esc(last if running else data["reason"])
    gate_status = "".join(
        f'<span class="{"passed" if g in data["gates"] else ""}">{g} {"✓" if g in data["gates"] else ""}</span>'
        for g in "ABCD"
    )
    scored = data.get("contract", {}).get("positive_class")
    if scored is not None:
        info = data["scored_class"]
        scored = f"<br>Scored class &nbsp; <b>{esc(scored)}</b> ({esc(info['rule'])}, {info['training_share']:.1%} of training rows)"
    left_out = "".join(
        f"<tr><td>{esc(name)}</td><td>{esc(why)}</td></tr>" for name, why in data.get("excluded", {}).items()
    )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{status} | ML Pipeline</title>
<style>
*{{box-sizing:border-box}}body{{font:16px/1.45 system-ui,sans-serif;color:#0b294b;margin:0;overflow-wrap:anywhere}}
main{{width:min(1160px,90%);margin:auto;padding:26px 0}}header,aside,nav{{display:flex;align-items:center;gap:12px;flex-wrap:wrap}}
header{{border-bottom:1px solid #ccdae5;padding-bottom:18px;justify-content:space-between}}
header strong{{font-size:22px;letter-spacing:-.7px}}aside span{{border:1px solid #ccd7e5;border-radius:8px;padding:5px 11px}}
.passed,.done span{{background:#0b294b;color:white}}main>div{{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:6%;margin-top:20px}}
h1,h2{{font:normal clamp(35px,4vw,56px)/1.05 Georgia,serif;letter-spacing:-.04em;margin:16px 0}}
h2{{font-size:30px;margin:26px 0 12px}}b,a{{color:#144a7d}}p{{color:#354e66;margin:10px 0}}
ol{{list-style:none;margin:0;padding:0}}li{{display:flex;align-items:center;gap:11px;font-size:14px;padding:4px 0}}
li span{{display:grid;place-items:center;width:25px;height:25px;border-radius:50%;font-size:13px}}
.waiting span{{background:#eaf1f9}}.current span{{background:#ffc334}}.current{{font-weight:700}}
progress{{width:100%;height:15px;accent-color:#14558b}}.result{{padding:17px 20px;background:#edf5fa;border-radius:12px;margin:18px 0;font-size:18px}}
table{{width:100%;text-align:left;border-collapse:collapse}}td,th{{border-bottom:1px solid #cfdae5;padding:6px 0}}td+td,th+th{{text-align:right}}
summary{{cursor:pointer;font-weight:600}}details,nav{{margin:18px 0}}
@media(max-width:760px){{main>div{{display:flex;flex-direction:column}}aside{{font-size:13px;gap:7px}}}}
</style></head><body><main>
<header><strong>ML Pipeline</strong><aside>{host} reviews {gate_status}</aside></header>
<div><section><p>Predict {esc(study.y)} &nbsp; / &nbsp; {label}</p><h1>{status}</h1>
<progress value="{len(completed)}" max="16" aria-label="Completed steps"></progress><p>{reason}</p>
<div class="result">Selected model &nbsp; <b>{esc(data.get("selected", "Pending selection"))}</b><br>
Held-out {metric} &nbsp; <b>{outcome}</b>{scored or ""}</div>
{f"<h2>Columns left out</h2><table><tr><th>Column</th><th>Reason</th></tr>{left_out}</table><p>Use --keep for a column that is known at prediction time.</p>" if left_out else ""}
{f"<h2>Validation</h2><table><tr><th>Model</th><th>{metric}</th></tr>{rows}</table>" if rows else ""}
<h2>AI decisions</h2>{log or "<p>Waiting for the first review.</p>"}
<p>{data["ai_calls"]} AI calls · {data["seconds"]} seconds</p>
<details><summary>Errors, search and uncertainty</summary><p>{esc(data.get("errors", "Pending"))}</p>
<p>{esc(data.get("uncertainty", "Pending"))}</p><p>{esc(data.get("search", {}).get("selected", "Fixed candidates"))}</p></details>
<details><summary>Monitoring</summary><p>{esc(data.get("monitoring", "Pending"))}</p></details>
<nav><a href="REPORT.md">History</a><a href="PIPELINE.md">Ledger</a><a href="figures/">Figures</a></nav>
</section><ol>{"".join(steps)}</ol></div></main></body></html>"""
    # Readers must see a complete snapshot even during a refresh.
    dest = Path(study.root) / "index.html"
    temp = dest.with_suffix(".tmp")
    temp.write_text(page, encoding="utf-8")
    temp.replace(dest)
