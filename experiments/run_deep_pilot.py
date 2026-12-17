"""Create a new deep pilot, or restore and verify an existing run by digest."""

from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path
from statistics import fmean

from ev_charging.agents.dqn import DQNConfig, torch
from ev_charging.deep_training import LEARNERS, Pilot, fit, verify

OUTPUT = Path("results/demonstrations")


def curve(title: str, values: list[float | None], color: str) -> str:
    """Accessible SVG sparkline with actual values and explicit plot range."""
    valid = [v for v in values if v is not None]
    if not valid:
        return f"<article><h3>{title}</h3>Undefined on all days</article>"
    lo, hi = min(valid), max(valid)
    marks, previous = [], None
    for i, v in enumerate(values):
        if v is None:
            previous = None
            continue
        x = 22 + 316*i/max(1, len(values)-1)
        y = 60 if lo == hi else 104 - 88*(v-lo)/(hi-lo)
        if previous:
            marks.append(f'<path d="M{previous} L{x},{y}" stroke="{color}" '
                         'stroke-width="2.5" fill="none"/>')
        marks.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}">'
                     f'<title>Day {i+1} · {v:.6g}</title></circle>')
        previous = f"{x},{y}"
    numbers = " · ".join("NA" if v is None else f"{v:.4g}" for v in values)
    return (f"<article><h3>{title}</h3><small>{lo:.4g} to {hi:.4g}</small>"
            f'<svg viewBox="0 0 360 120" role="img" aria-label="{title}">'
            f'{"".join(marks)}</svg><div>{numbers}</div></article>')


def report(pilot: Pilot, results: dict) -> str:
    """Build a standalone report without loading external scripts or data."""
    rows = results["history"]
    name = escape(pilot.algorithm.replace("_", " ").upper())
    panels = []
    for key, label in (
        ("cumulative_reward", "Return · CU"),
        ("electricity_cost", "Bill · CU"),
        ("admitted_fulfillment", "Admitted fulfillment · fraction"),
        ("unmet_kwh", "Departure shortage · kWh"),
        ("admitted_completion_rate", "Completion · fraction"),
        ("capacity_violations", "Capacity violations · intervals"),
    ):
        training = [r["training"][key] for r in rows]
        validation = [r["validation_mean"][key]["mean"] for r in rows]
        panels.append(f'<details {"open" if not panels else ""}><summary>'
                      f'{label}</summary><section>'
                      + curve("Training day", training, "#08796b")
                      + curve("Frozen validation mean", validation, "#4853bc")
                      + "</section></details>")
    traces = []
    for key, label in (("loss", "Loss"), ("mean_abs_td", "Absolute TD · CU"),
                       ("gradient_norm", "Gradient norm"),
                       ("max_abs_q", "Absolute Q peak · CU")):
        data = [fmean(u[key] for u in r["updates"]) if r["updates"] else None
                for r in rows]
        traces.append(curve(label, data, "#ad530b"))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} · EV charging pilot</title>
<style>
*{{box-sizing:border-box}}body{{max-width:980px;margin:auto;padding:4vw;
background:#f2f5f8;color:#193443;font:16px/1.5 system-ui}}
header{{background:#153343;color:white;padding:32px;border-radius:16px}}
h1{{font-size:clamp(24px,4vw,40px);margin:8px 0}}h3{{margin:0}}
details,article{{background:white;border-radius:12px;padding:18px;margin:12px 0}}
summary{{cursor:pointer;font-weight:650}}section{{display:grid;gap:16px;
grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr))}}
article{{background:#f6f8fb;overflow-wrap:anywhere;
font-variant-numeric:tabular-nums}}
small{{color:#49606f}}svg{{display:block;width:100%;margin:10px 0}}
circle:hover{{stroke:#183443;stroke-width:3}}pre{{white-space:pre-wrap}}
</style><header>INTELLIGENT EV CHARGING &nbsp; / &nbsp; PILOT
<h1>{name} · {pilot.agent.chargers} chargers</h1>
{len(rows)} training days · {len(pilot.validation)} fixed validation days per
checkpoint · {len(results['development'])} separate development checks</header>
<p>Infrastructure check only. Each panel has its own vertical range.
Read left to right by training day. Expand a metric or hover over a point.
Validation uses daily means over defined values. NA indicates missing data.</p>
{''.join(panels)}<details><summary>Learning diagnostics · mean across updates
within each day</summary><section>{''.join(traces)}</section></details>
<details><summary>Final frozen development results · means and counts</summary>
<pre>{escape(json.dumps(results['development_mean'], indent=2))}</pre></details>
<p>Costs exclude shortage penalties. Return includes them. Training uses
exploration and changing weights. Frozen evaluation keeps exact greedy ties
uniform. No configuration was selected.</p></html>"""


def main() -> None:
    """Configure one fresh process and constrain writes to a new ignored run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--algorithm", choices=LEARNERS)
    group.add_argument("--settings", type=Path, help="Complete Pilot JSON")
    group.add_argument("--verify", metavar="MANIFEST_SHA256")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.name):
        parser.error("Use a simple local run name")
    if torch is None:
        parser.error("Run with .venv-torch/bin/python")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    directory = OUTPUT / f"deep_{args.name}"
    if directory.is_symlink():
        parser.error("Run directory cannot be a symbolic link")
    if args.verify is not None:
        results = verify(directory, args.verify)
        print(f"Verified {len(results['history'])} checkpoints and frozen days")
        return
    if args.settings:
        pilot = Pilot.parse(json.loads(args.settings.read_text()))
    else:
        pilot = Pilot(args.algorithm, DQNConfig(chargers=2))
    pin = fit(pilot, directory, report)
    print(f"{directory}  manifest SHA-256  {pin}")
    verify(directory, pin)
    print("Verified all artifacts and frozen actions, metrics and curve means")


if __name__ == "__main__":
    main()
