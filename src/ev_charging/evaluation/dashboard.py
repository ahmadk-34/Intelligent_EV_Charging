"""Portable inline SVG and HTML views of the exported benchmark tables."""

from html import escape
from statistics import fmean, median

from .aggregation import grouped
from .benchmark import OBJECTIVES, Design, Row, Tables

COLORS = ("#66758c", "#416abb", "#af6512", "#8760ae", "#007d76", "#bd4858")
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#183448;
font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1240px;margin:auto;padding:24px}
header{background:#102f40;color:#fff;border-bottom:5px solid #36b7a3}
header>div{padding-block:38px}h1{font-size:clamp(30px,5vw,52px);
line-height:1.1;font-weight:680;margin:12px 0;letter-spacing:-.04em}
h2{font-size:25px;letter-spacing:-.025em;margin:28px 0 10px}
h3{font-size:17px;margin:0 0 4px}p{margin:6px 0 15px}
small,.note{font-size:13px;color:#496274}header small{color:#83e1d3;
letter-spacing:.15em;font-weight:700}header p{color:#d7e8ef}
nav,footer{display:flex;flex-wrap:wrap;gap:12px}a{color:#006c66}
nav a{color:#bdece6;text-decoration:none;font-size:14px}
.cards,.grid{display:grid;gap:14px;
grid-template-columns:repeat(2,minmax(0,1fr))}
.cards{grid-template-columns:repeat(4,1fr)}
article,details,.cards div{padding:18px;background:white;
border:1px solid #d9e4e8;border-radius:13px;min-width:0;margin-bottom:14px}
.cards strong{display:block;font-size:28px;color:#006c66}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 10px;text-align:right;white-space:nowrap;
border-bottom:1px solid #e3ecef}th{color:#416174;background:#edf4f6}
td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#f2fafa}
svg{width:100%;height:auto;display:block}svg text{font-size:12px;fill:#203c50}
select{padding:9px 15px;border:1px solid #9fb6c1;border-radius:6px;
background:#fff;color:#17384a;font:inherit}
summary{cursor:pointer;font-weight:650}
code{overflow-wrap:anywhere}b{color:#006c66}.key{display:inline-block;
border-radius:2px;width:10px;height:10px;margin-right:6px}
@media(max-width:800px){.grid{display:block}
.cards{grid-template-columns:1fr 1fr}
article,details,main,header>div{padding:12px}.cards strong{font-size:21px}}
@media print{section[hidden]{display:block}article{break-inside:avoid}}
"""


def label(name: str) -> str:
    """Short policy names with the same legend order throughout."""
    return escape(name.replace("ChargingPolicy", "").replace("Policy", ""))


def fmt(x: float | None, digits: int = 2) -> str:
    """Render missing values explicitly."""
    return "NA" if x is None else f"{x:,.{digits}f}"


def table(headers: str, rows: list[list]) -> str:
    """Wrap a numerical table for narrow screens."""
    heading = "".join(f"<th>{h}</th>" for h in headers.split("|"))
    content = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row)
                      + "</tr>" for row in rows)
    return (f'<div class="scroll"><table><thead><tr>{heading}</tr></thead>'
            f'<tbody>{content}</tbody></table></div>')


def plot(rows: list[Row], metric: str, title: str) -> str:
    """Mean and day bootstrap interval or type-7 box and full range."""
    reward = metric == "cumulative_reward"
    valid = [r for r in rows if r["valid"]]
    lo = min([0] + [r["ci_low"] for r in valid]) if reward else 0
    hi = (0 if lo < 0 else 1) if reward else 1

    def pos(value: float) -> float:
        return 111 + (value - lo) / (hi - lo) * 288

    marks = []
    for i, r in enumerate(rows):
        y = 20 + 30 * i
        color = COLORS[i % len(COLORS)]
        marks.append(f'<text x="0" y="{y+4}">{label(r["policy"])}</text>')
        if not r["valid"]:
            marks.append(f'<text x="111" y="{y+4}">NA · n=0</text>')
            continue
        a, b = ("ci_low", "ci_high") if reward else ("min", "max")
        mid = r["mean" if reward else "median"]
        text = fmt(mid, 1) if reward else f"{mid:.1%}"
        marks.append(
            f'<g data-value="{mid}"><title>{text} · n={r["valid"]} · '
            f'{fmt(r[a], 4)} to {fmt(r[b], 4)}</title>'
            f'<path d="M111 {y}H399" stroke="#e4ecf0"/>'
            f'<path d="M{pos(r[a])} {y}H{pos(r[b])}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        if not reward:
            marks.append(
                f'<rect x="{pos(r["q1"])}" y="{y-6}" height="12" '
                f'width="{pos(r["q3"])-pos(r["q1"])}" fill="{color}"/>'
            )
        marks.append(
            f'<circle cx="{pos(mid)}" cy="{y}" r="5" stroke="white" '
            f'fill="{color}"/><text x="408" y="{y+4}">{text} '
            f'· {r["valid"]}</text></g>'
        )
    base = 30 * len(rows) + 17
    for i in range(5):
        value = lo + (hi - lo) * i / 4
        text = fmt(value, 0) if reward else f"{value:.0%}"
        marks.append(f'<text x="{pos(value)}" y="{base}" '
                     f'text-anchor="middle">{text}</text>')
    note = ("Mean · 95% day bootstrap interval · n" if reward else
            "Range · middle 50% · median · defined days")
    return (f'<article><h3>{title}</h3><small>{note}</small>'
            f'<svg viewBox="0 0 520 {base+10}" role="img" '
            f'aria-label="{title}">{"".join(marks)}</svg></article>')


def tariff_chart(policies: tuple, metrics: dict) -> str:
    """Stack measured mean daily grid energy on a common zero-based axis."""
    bands = ("off_peak", "standard", "peak")
    top = max(metrics[p, "grid_energy_kwh"]["mean"] for p in policies) or 1
    marks = []
    for i, p in enumerate(policies):
        y = 20 + i * 30
        marks.append(f'<text x="0" y="{y+4}">{label(p)}</text>')
        x = 111
        for band, color in zip(bands, ("#007d76", "#6b93ca", "#de913b")):
            v = metrics[p, band + "_grid_kwh"]["mean"]
            width = v / top * 286
            marks.append(f'<rect x="{x}" y="{y-7}" width="{width}" '
                         f'height="14" fill="{color}" data-value="{v}">'
                         f'<title>{band} · {v:.3f} kWh</title></rect>')
            x += width
        total = metrics[p, "grid_energy_kwh"]["mean"]
        marks.append(f'<text x="408" y="{y+4}">{total:.2f} kWh</text>')
    return ('<article><h3>Metered grid energy</h3><small>Mean kWh/day · '
            'teal off-peak / blue standard / amber peak</small>'
            f'<svg role="img" aria-label="Grid kWh by tariff" '
            f'viewBox="0 0 520 {30*len(policies)+27}">{"".join(marks)}'
            '</svg></article>')


def panel(family: str, design: Design, tables: Tables) -> str:
    """One family of matched days without cross-family resampling."""
    def subset(key: str) -> list[Row]:
        return [r for r in tables[key] if r.get("family") == family]

    policies = design.policies
    days = subset("scenario_policy_summary")
    bounds = subset("offline_bounds")
    freq = {(r["policy"], r["objective"]): r
            for r in subset("optimality_frequency") if r["mode"] == "mean"}
    metrics = {(r["policy"], r["metric"]): r for r in subset("family_summary")}

    def mean(p: str, key: str) -> str:
        return fmt(metrics[p, key]["mean"])

    charts = "".join(
        plot([metrics[p, key] for p in policies], key, title)
        for key, title in (
            ("cumulative_reward", "Undiscounted reward · CU/day"),
            ("admitted_fulfillment", "Admitted energy fulfillment"),
            ("admitted_completion_rate", "Admitted session completion"),
        )
    ) + tariff_chart(policies, metrics)
    service = table(
        "Policy|Bill CU|Battery kWh|Short kWh|Complete|CU/battery kWh|"
        "Off-peak kWh|Peak kWh|Nondominated days",
        [[label(p), *[mean(p, key) for key in (
            "electricity_cost", "battery_gain_kwh", "unmet_kwh", "completed",
            "cost_per_battery_kwh", "off_peak_grid_kwh", "peak_grid_kwh",
        )], sum(r["nondominated"] for r in days if r["policy"] == p)]
         for p in policies],
    )
    gaps = []
    for p in policies:
        cells = [label(p)]
        for obj, unit in zip(OBJECTIVES, ("cu", "kwh")):
            f = freq[p, obj]
            cells.extend([
                f'{f["matches"]} / {f["certified_days"]}',
                f'{f["strict"]} / {f["unresolved"]}',
                " – ".join(mean(p, f"{obj}_regret_{side}_{unit}")
                           for side in ("lower", "upper")),
            ])
        gaps.append(cells)
    gap_table = table(
        "Policy|Cost hits / cert.|Strict / open|Loss CU|Energy hits / cert.|"
        "Strict / open|Loss kWh", gaps,
    )
    bound_table = table(
        "Privileged reference|Mean|Min|Max",
        [[title, fmt(fmean(values)), fmt(min(values)), fmt(max(values))]
         for key, title in (
             ("economic_lower_cu", "Relaxed cost floor · CU"),
             ("economic_incumbent_cu", "Executable cost · CU"),
             ("energy_upper_kwh", "Relaxed delivery ceiling · kWh"),
             ("energy_incumbent_kwh", "Executable delivery · kWh"),
             ("individual_min_shortage_kwh", "Individual shortage floor"),
             ("shared_min_shortage_kwh", "Shared shortage floor"),
         ) for values in [[r[key] for r in bounds]]],
    )
    pairs = table("Policy|Minus|Mean CU|95% low|95% high|Pairs", [
        [label(r["policy"]), label(r["reference"]), fmt(r["mean"]),
         fmt(r["ci_low"]), fmt(r["ci_high"]), r["valid"]]
        for r in subset("paired_comparisons")
        if r["metric"] == "cumulative_reward"
    ])
    runs = table(
        "Seed|Policy|Reward CU|Bill CU|Battery kWh|Unmet kWh|Completed|"
        "Fulfillment|Completion",
        [[r["scenario_seed"], label(r["policy"]), *[fmt(r[k], 3) for k in (
            "cumulative_reward", "electricity_cost", "battery_gain_kwh",
            "unmet_kwh", "completed", "admitted_fulfillment",
            "admitted_completion_rate",
        )]] for r in days],
    )
    return f"""
<h2>{family} · {len(bounds)} paired days</h2>
<div class="grid">{charts}</div>
<article><h3>Expenditure and service</h3>
<p class="note">Daily means. Nondominance compares lower bill, higher
delivery and more completions among these methods only.</p>{service}</article>
<article><h3>Hindsight bounds and online losses</h3>
<p class="note">Hits count certified matches. Strict losses can be proved
against a feasible incumbent even on uncertified days. Open means undecided.
Ranges average daily loss bounds. Random uses the mean of repetitions.</p>
{gap_table}<br>{bound_table}</article>
<details><summary>Paired reward differences · 95% bootstrap</summary>
{pairs}</details><details><summary>Inspect every day · ratios from 0 to 1
</summary>{runs}</details>"""


def render(design: Design, tables: Tables, checks: Row) -> str:
    """Self-contained family explorer with optional links to daily bundles."""
    families = grouped(tables["offline_bounds"], "family")
    policies = design.policies
    summary = {(r["family"], r["policy"]): r["mean"]
               for r in tables["family_summary"]
               if r["metric"] == "cumulative_reward"}
    rows, options, panels = [], [], []
    for i, ((family,), records) in enumerate(families.items()):
        values = [summary[family, p] for p in policies]
        peak = max(values)
        colored = [f"<b>{fmt(v, 1)}</b>" if abs(v - peak) < 1e-9
                   else fmt(v, 1) for v in values]
        name = family.replace("x", " pt · ") + "×"
        rows.append([family, *colored, *[
            sum(r[o + "_optimum_" + u] is not None for r in records)
            for o, u in zip(OBJECTIVES, ("cu", "kwh"))
        ]])
        options.append(f'<option value="{i}">{name}</option>')
        panels.append(f'<section id="family{i}">'
                      f'{panel(family, design, tables)}</section>')
    overview = table("Size × load|" + "|".join(map(label, policies))
                     + "|Cost cert.|Energy cert.", rows)
    runtime = [r for r in tables["runtime"] if r["stage"] == "online"]
    times = table(
        "Policy|Days run|Mean µs/step|Median µs/step|Max day µs/step|"
        "Simulator ms/day|Recorder ms/day",
        [[label(p), len(items), fmt(fmean(v)), fmt(median(v)), fmt(max(v)),
          *[fmt(fmean(x[k] for x in items)) for k in (
              "simulation_ms", "recording_ms")]]
         for (p,), items in grouped(runtime, "policy").items()
         for v in [[r["selection_us_step"] for r in items]]],
    )
    links = []
    for case in design.representatives:
        selected = [r for r in tables["episode_results"]
                    if r["scenario"] == case and r["repetition"] == 1]
        selected.extend(r for r in tables["offline_schedules"]
                        if r["scenario"] == case and r["trace"] in OBJECTIVES)
        links.append(f"<h3>{case}</h3>" + table(
            "Trace|Bill CU|Delivered kWh|Short kWh|Completed|Reward CU",
            [[f'<a href="{case}/{r["trace"]}/report.html">'
              f'{label(r.get("policy", "Offline projection · " + r["trace"]))}'
              '</a>', *[fmt(r[k]) for k in (
                  "electricity_cost", "battery_gain_kwh", "unmet_kwh",
                  "completed", "cumulative_reward")]] for r in selected],
        ))
    cards = "".join(f'<div><strong>{checks[k]:,}</strong>{text}</div>'
                    for k, text in (("scenarios", "Scenario days"),
                                    ("episodes", "Online episodes"),
                                    ("online_transitions", "Online intervals"),
                                    ("flows_certified", "Verified flows")))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EV charging · Development benchmark</title><style>{CSS}</style>
<header><div><small>INTELLIGENT EV CHARGING &nbsp; / &nbsp; PHASE 3</small>
<h1>Charging cost and service</h1>
<p>Exploratory development benchmark · {checks['families']} families ·
{len(design.scenario_seeds)} matched days each</p>
<nav><a href="#matrix">Demand sensitivity</a>
<a href="#explore">Family detail</a>
<a href="#examples">Daily reports</a><a href="#runtime">Runtime</a>
<a href="#method">Methods and checks</a></nav></div></header>
<main><div class="cards">{cards}</div>
<h2 id="matrix">Demand sensitivity</h2><article>
<h3>Mean reward · CU per day</h3><p>Higher is better. Teal marks the largest
displayed policy mean in each family. The last columns count days with
certified discrete optima, regardless of which policy reached them.</p>
{overview}<p class="note">Read across a row to compare methods.
Size × arrival intensity changes demand, capacity and rejection exposure.</p>
</article>
<h2 id="explore">Explore a family</h2>
<label>Station and arrival intensity <select id="choice">{"".join(options)}
</select></label>{"".join(panels)}
<h2 id="examples">Preselected days</h2><article>
<p>Random uses repetition 1. The two projections use privileged future
data. Open a trace for its interval charts.</p>{"".join(links)}</article>
<h2 id="runtime">Decision time</h2><article>{times}
<small>Mean over runs, including all repetitions. Maximum is the slowest
episode average. Machine load affects these observations.</small></article>
<h2 id="method">Design and verification</h2><article>
<p>Development seeds {", ".join(map(str, design.scenario_seeds))}.
Synthetic days, 15-minute steps, 95% efficiency and 5 CU per unmet
admitted battery kWh. Reward is negative bill minus shortage penalties.
Random contributes one daily average of {design.random_repetitions} runs.</p>
<p>Exploratory 95% percentile intervals use {design.resamples:,} resamples
of whole days within family (seed {design.bootstrap_seed}). Paired results
subtract within the same day first. NA denotes undefined. Small synthetic
samples limit inference. No held-out evaluation or significance claims.</p>
<p>Each run checked admission, masks, meters, reward and tariff accounting.
{checks['empty_days']} empty-demand days retained.
{checks['invalid_actions']} invalid actions · {checks['grid_violations']}
grid violations · {len(checks['search_failures'])} exact search failures.
Open cost / delivery certificates across scenario instances:
{checks['certification']['economic']['unresolved']} /
{checks['certification']['energy']['unresolved']}.</p>
<p>Rational flow bounds are privileged. Discrete certificates require
equality with an executable schedule or completed bounded search.
The offline projections are feasible examples.</p>
<code>PYTHONPATH=src .venv/bin/python -B experiments/run_baseline_benchmark.py
--config configs/{escape(design.version)}.json
--output results/demonstrations/new_run</code></article>
<footer><a href="benchmark_config.json">Design</a>
<a href="family_summary.csv">Statistics</a>
<a href="paired_comparisons.csv">Pairs</a>
<a href="offline_bounds.csv">Certificates</a>
<a href="validation.json">Validation</a></footer></main>
<script>
const choice=document.getElementById('choice');
function show(){{document.querySelectorAll('section').forEach((s,i)=>{{
s.hidden=i!==choice.selectedIndex;
}})}}
choice.addEventListener('change',show);show();
</script></html>"""
