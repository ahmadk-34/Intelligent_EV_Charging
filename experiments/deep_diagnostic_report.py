"""Render completed Step 5.7 development checks without running an agent."""

from __future__ import annotations

import json
from html import escape
from statistics import fmean

from experiments.diagnose_deep import ROOT, checked, jobs
from ev_charging.deep_training import save

COLORS = ("#146655", "#b44f14", "#314bb1", "#87468e")
NAMES = ("reference", "exploration", "threshold", "lag")
DAYS = (4, 32, 96, 192)


def panel(curves: dict, label: str, key: str, algo: str) -> str:
    """Use common limits across algorithms and actual day spacing."""
    all_values = [p[key] for series in curves.values() for p in series]
    lo, hi = min(0, min(all_values)), max(0, max(all_values))
    scale = hi-lo or 1
    svg = []
    rows = []
    for i in range(5):
        y = 24 + i*49
        svg.append(f'<path d="M72 {y}H500" stroke="#d4deda"/>'
                   f'<text x="66" y="{y+4}" text-anchor="end">'
                   f'{hi-i*scale/4:.2f}</text>')
    for day in DAYS:
        x = 80 + 409*(day-4)/188
        svg.append(f'<text x="{x}" y="242" text-anchor="middle">{day}</text>')
    for name, color in zip(NAMES, COLORS, strict=True):
        points, markers, cells = [], [], []
        for day, point in zip(DAYS, curves[f"{algo}_{name}"], strict=True):
            x = 80 + 409*(day-4)/188
            v = point[key]
            y = 24 + 196*(hi-v)/scale
            points.append(f"{x},{y}")
            cells.append(f"<td>{v:.3f}</td>")
            markers.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}">'
                           f'<title>{name} · day {day} · {v:.5g}</title></circle>')
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" '
                   f'stroke="{color}" stroke-width="2.3"/>{"".join(markers)}')
        rows.append(f'<tr><th style="color:{color}">{name}</th>'
                    + "".join(cells) + "</tr>")
    return f"""<article><h3>{escape(algo.replace('_',' ').upper())}</h3>
<svg role="img" aria-label="{escape(label)} by training day"
viewBox="0 0 520 255">{''.join(svg)}</svg>
<table><tr><th>Day</th><th>4</th><th>32</th><th>96</th><th>192</th></tr>
{''.join(rows)}</table></article>"""


def main() -> None:
    """Publish the same four checkpoints for every diagnostic trajectory."""
    curves = {}
    metrics = dict(cumulative_reward="Frozen return · CU per day",
                   electricity_cost="Frozen bill · CU per day",
                   admitted_fulfillment="Admitted energy fulfillment · fraction",
                   all_offer_fulfillment="Offered energy fulfillment · fraction",
                   admitted_completion_rate="Admitted completion · fraction",
                   all_offer_completion_rate="Offered completion · fraction",
                   unmet_kwh="Admitted shortage · kWh per day",
                   active="Non-idle share of charging opportunities",
                   contention="Contended share of intervals",
                   training="Exploratory training return · block mean CU",
                   mean_abs_td="Mean absolute TD error · block mean CU",
                   gradient_norm="Gradient norm · block mean")
    for job in jobs():
        if not job.trace:
            continue
        base = ROOT / job.name
        manifest = checked(base, job)
        if manifest is None:
            raise ValueError(f"Incomplete {job.name}")
        path = sorted(base.glob("*/complete.json"))[0].parent
        raw = json.loads((path/"data.json").read_bytes())
        series, start = [], 0
        for review in raw["reviews"]:
            end = review["day"]
            block = raw["history"][start:end]
            point = {k: m["mean"] for k, m in review["metrics"].items()}
            c = review["counts"]
            point["active"] = c["active"]/c["opportunities"]
            point["contention"] = c["contention"]/(96*len(review["rows"]))
            point["training"] = fmean(d["metrics"]["cumulative_reward"]
                                      for d in block)
            for key in ("gradient_norm", "mean_abs_td"):
                point[key] = fmean(u[key] for d in block for u in d["updates"])
            series.append(point)
            start = end
        curves[job.name] = series
    panels = []
    for i, (key, label) in enumerate(metrics.items()):
        charts = "".join(panel(curves, label, key, algo)
                         for algo in ("dqn", "double_dqn"))
        panels.append(f'<details {"open" if i in (0,2) else ""}>'
                      f'<summary>{label}</summary><section>{charts}</section>'
                      '</details>')
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Learning diagnostics · Intelligent EV Charging</title>
<style>
body{{max-width:1150px;margin:auto;padding:3vw;background:#f2f5f3;
font:16px/1.5 system-ui;color:#19333c}}
header{{padding:24px;background:#133844;color:white;border-radius:14px}}
details{{background:white;border-radius:12px;padding:18px;margin-top:16px}}
summary{{cursor:pointer;font-weight:700}}section{{display:grid;gap:24px;
grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr))}}
svg,table{{width:100%;font-size:13px;font-variant-numeric:tabular-nums}}
table{{text-align:right}}th:first-child{{text-align:left}}circle:hover{{r:6}}
h1,h3{{margin:8px 0}}article{{overflow:auto}}
</style><header>EV CHARGING · DEVELOPMENT ONLY · STEP 5.7A
<h1>How did charging change with training?</h1>
2 chargers · 11 kW · 1 initialization · 8 matched development days</header>
<p>Expand a metric or hover over a point. Checkpoints are spaced by training
day. Lines connect observations only. Reference uses the pilot settings.
Exploration extends decay to day 96, threshold uses Huber 10, and lag
copies every 64 updates. Each changes one setting.</p>
<p>Frozen service and cost are daily means. Active and contention pool
intervals. Training blocks end at the labeled day. A low bill can mean
vehicles went unserved. No configuration selection or uncertainty claim.</p>
{''.join(panels)}</html>"""
    output = ROOT / "curves.html"
    if not output.exists() or output.read_text() != page:
        save(output, page)
    print(output)


if __name__ == "__main__":
    main()
