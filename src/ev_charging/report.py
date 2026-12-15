"""Offline HTML and inline SVG views of a completed station recording."""

from collections.abc import Sequence
from html import escape
from math import ceil

from ev_charging.recording import Recording, Summary, checks, outcome


TEAL = "#08766c"
BLUE = "#365ab8"
AMBER = "#ad5117"
RED = "#ac3248"
LEFT, SPAN = 126, 806


def _clock(day: Recording, step: int) -> str:
    """Format a decision boundary as elapsed clock time including 24:00."""
    seconds = round(step * day.config.step_minutes * 60)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}" + (f":{seconds:02}" if seconds else "")


def _number(value: float | None, percent: bool = False) -> str:
    if value is None:
        return "N/A"
    if percent:
        return f"{value:.1%}"
    return str(value) if type(value) is int else f"{value:,.3f}"


def _text(x: float, y: float, label: str, anchor: str = "start") -> str:
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}">'
            f'{escape(label)}</text>')


def _frame(day: Recording, title: str, height: int, marks: str) -> str:
    """Use identical horizontal scales and clock ticks for every time plot."""
    n = len(day.intervals)
    ticks = sorted({round(n * i / min(n, 8)) for i in range(min(n, 8) + 1)})
    grid = ""
    for t in ticks:
        x = LEFT + SPAN * t / n
        grid += f'<path d="M{x} 8V{height}" stroke="#dae1e8"/>'
        grid += _text(x, height + 20, _clock(day, t), "middle")
    return (
        f'<div class="plot"><svg role="img" aria-label="{escape(title)}" '
        f'viewBox="0 0 964 {height + 30}"><title>{escape(title)}</title>'
        f'{grid}{marks}</svg></div>'
    )


def _stairs(
    day: Recording, title: str,
    series: Sequence[tuple[str, str, Sequence[float]]],
    *, cap: float | None = None, cumulative: bool = False,
) -> str:
    """Draw constant interval values or cumulative changes at right edges."""
    width = SPAN / len(day.intervals)
    marks = ""
    for k, (label, color, values) in enumerate(series):
        top = 18 + k * 109
        low = min(0, min(values))
        high = max(0, max(values), cap or 0)
        if cap is not None:
            high = max(cap, *(max(row[2]) for row in series))
        scale = 76 / (high - low or 1)
        base = top + high * scale
        marks += _text(0, top + 32, label)
        marks += _text(LEFT - 9, top + 4, f"{high:.4g}", "end")
        if high != low:
            marks += _text(LEFT - 9, top + 80, f"{low:.4g}", "end")
        marks += f'<path d="M{LEFT} {base}h{SPAN}" stroke="#9faaba"/>'
        path = f"M{LEFT} {base}"
        points = ""
        for t, value in enumerate(values):
            x = LEFT + (t + 1) * width
            y = base - value * scale
            path += f"H{x}V{y}" if cumulative else f"V{y}H{x}"
            stamp = _clock(day, t + int(cumulative))
            points += (
                f'<rect x="{x-width}" y="{top}" width="{width}" '
                f'height="76" fill="transparent"><title>{stamp} · '
                f'{escape(label)} · {value:.5g}</title></rect>'
            )
        marks += (f'<path d="{path}V{base}Z" fill="{color}" opacity=".12"/>'
                  f'<path d="{path}" fill="none" stroke="{color}" '
                  'stroke-width="2" stroke-linejoin="round"/>')
        if cap is not None:
            y = base - cap * scale
            marks += (f'<path d="M{LEFT} {y}h{SPAN}" stroke="#7b3549" '
                      'stroke-width="1.5" stroke-dasharray="5 5"/>')
        if cumulative:
            marks += f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>'
        marks += points
    return _frame(day, title, len(series) * 109, marks)


def _lanes(day: Recording, view: str) -> str:
    """Draw fixed-slot occupancy, requested kW, or session demand traces."""
    width = SPAN / len(day.intervals)
    height = 68 if view == "demand" else 38
    marks = ""
    admitted = [s for s in day.sessions if s.slot is not None]
    maximum = max((s.requested_kwh for s in admitted), default=0)
    ceiling = max(1, ceil(maximum))
    for slot in range(day.config.num_chargers):
        y = 10 + slot * height
        marks += _text(0, y + height / 2, f"Slot {slot}")
        marks += (f'<rect x="{LEFT}" y="{y}" width="{SPAN}" '
                  f'height="{height - 8}" rx="3" fill="#708595" '
                  'opacity=".09"/>')
        if view == "demand":
            marks += _text(117, y + 9, str(ceiling), "end")
            marks += _text(117, y + height - 8, "0", "end")
    if view == "allocation":
        rating = day.config.charger_power_limit_kw
        for row in day.intervals:
            for slot, power in enumerate(row.action_kw):
                if not power:
                    continue
                x = LEFT + row.info.step * width
                y = 10 + slot * height
                marks += (
                    f'<rect x="{x}" y="{y}" width="{width}" height="30" '
                    f'fill="{BLUE}" opacity="{0.15 + 0.85 * power / rating}">'
                    f'<title>{_clock(day, row.info.step)} · Slot {slot} · '
                    f'{power:g} kW</title></rect>'
                )
    else:
        for s in admitted:
            start, end = s.arrival_step, s.departure_step
            slot = s.slot
            x = LEFT + start * width
            y = 10 + slot * height
            length = (end - start) * width
            color = TEAL if outcome(s) == "Completed" else AMBER
            name = escape(s.vehicle_id)
            tip = (f"{name} · {_clock(day, start)}–{_clock(day, end)} · "
                   f"{outcome(s)} · {s.unmet_kwh:.3f} kWh unmet")
            marks += f'<g><title>{tip}</title>'
            if view == "occupancy":
                marks += (
                    f'<rect x="{x}" y="{y}" width="{length}" height="30" '
                    f'rx="3" fill="{color}" stroke="white"/>'
                )
                if length >= 8 * len(s.vehicle_id) + 8:
                    marks += (f'<text class="onbar" x="{x + length/2}" '
                              f'y="{y+20}" text-anchor="middle">{name}</text>')
            else:
                # Start a distinct path for each ID, even on immediate reuse.
                base = y + height - 10
                scale = (height - 14) / ceiling
                path = f"M{x} {base - s.requested_kwh * scale}"
                for row in day.intervals[start:end]:
                    demand = row.info.slots[slot].remaining_demand_kwh
                    edge = LEFT + (row.info.step + 1) * width
                    path += f"H{edge}V{base - demand * scale}"
                marks += (
                    f'<path d="{path}" fill="none" stroke="{color}" '
                    'stroke-width="2.5"/>'
                    f'<circle cx="{x+length}" cy="{base-s.unmet_kwh*scale}" '
                    f'r="3" fill="{color}"/>'
                )
            marks += "</g>"
    return _frame(day, view, 10 + height * day.config.num_chargers, marks)


def _service_table(day: Recording) -> str:
    """Include unassigned offers and their declared deadlines."""
    rows = []
    for s in day.sessions:
        assigned = s.slot is not None
        status = outcome(s)
        rows.append(
            f'<tr><th>{escape(s.vehicle_id)}</th>'
            f'<td>{s.slot if assigned else "—"}</td>'
            f'<td>{_clock(day, s.arrival_step)}</td>'
            f'<td>{_clock(day, s.departure_step)}</td>'
            f'<td>{s.requested_kwh:.3f}</td><td>{s.delivered_kwh:.3f}</td>'
            f'<td>{s.unmet_kwh:.3f}</td>'
            f'<td>{"Admitted" if assigned else "Rejected"}</td>'
            f'<td class="{status}">{status if assigned else "N/A"}</td></tr>'
        )
    if not rows:
        return "<p>No vehicles were offered during this episode.</p>"
    return (
        '<div class="scroll"><table><thead><tr><th>Vehicle</th><th>Slot</th>'
        '<th>Arrival</th><th>Deadline</th><th>Requested</th><th>Delivered</th>'
        '<th>Unmet</th><th>Admission</th><th>Completion</th></tr></thead>'
        '<tbody>' + "".join(rows) + '</tbody></table></div>'
    )


def _balance(summary: Summary) -> str:
    """Stack admitted delivery, admitted residuals and unserved rejections."""
    total = summary["offered_requested_kwh"]
    bars = ""
    legend = ""
    for label, key, color in (
        ("Delivered", "battery_gain_kwh", TEAL),
        ("Departure shortage", "unmet_kwh", AMBER),
        ("Rejected", "rejected_requested_kwh", RED),
    ):
        energy = summary[key]
        share = energy / total if total else 0
        bars += f'<span style="width:{share:.8%};background:{color}"></span>'
        legend += (f'<div><b style="color:{color}">{label}</b> '
                   f'{energy:,.3f} kWh</div>')
    return f'<div class="stack">{bars}</div><div class="key">{legend}</div>'


def _metrics(summary: Summary) -> str:
    """Expose every summary field with its display unit and precision."""
    labels = {
        "offered": "Offered", "admitted": "Admitted", "departed": "Departed",
        "completed": "Completed", "incomplete": "Incomplete",
        "rejected": "Rejected",
        "offered_requested_kwh": "Offered demand · kWh",
        "admitted_requested_kwh": "Admitted demand · kWh",
        "rejected_requested_kwh": "Rejected demand · kWh",
        "battery_gain_kwh": "Battery gain · kWh",
        "unmet_kwh": "Shortage · kWh",
        "grid_energy_kwh": "Grid energy · kWh", "loss_kwh": "Losses · kWh",
        "electricity_cost": "Electricity · CU",
        "cost_per_battery_kwh": "CU / battery kWh",
        "effective_grid_price": "CU / grid kWh",
        "peak_instantaneous_kw": "Instant peak · kW",
        "peak_average_kw": "Mean power peak · kW",
        "cumulative_reward": "Undiscounted reward · CU",
        "capacity_violations": "Intervals over cap",
        "max_excess_kw": "Worst excess · kW",
        "admitted_completion_rate": "Completion · admitted",
        "all_offer_completion_rate": "Completion · all offers",
        "admitted_fulfillment": "Fulfillment · admitted",
        "all_offer_fulfillment": "Fulfillment · all offers",
        "rejection_rate": "Rejection rate",
    }
    cells = []
    for key, label in labels.items():
        rate = key.endswith(("_rate", "_fulfillment"))
        value = _number(summary[key], rate)
        cells.append(f'<div><dt>{label}</dt><dd data-metric="{key}">'
                     f'{value}</dd></div>')
    return '<dl>' + "".join(cells) + '</dl>'


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f6;color:#132e3e;font:16px/1.5 system-ui;
 font-variant-numeric:tabular-nums}
header{background:#0d293a;color:white;border-top:6px solid #51d2b2}
main,.wrap{width:min(1100px,95%);margin:auto}
.wrap{padding:36px 12px 30px}
small{letter-spacing:.14em;font-size:12px;font-weight:750;color:#89e1ca}
h1{font-size:clamp(29px,4vw,47px);letter-spacing:-.04em;margin:7px 0}
h2{font-size:23px;letter-spacing:-.025em;margin:0}
header p{color:#d2e1e7;margin:0}
.hero,.key,nav,.badges{display:flex;gap:12px 24px;flex-wrap:wrap}
.hero{margin-top:28px;display:grid;grid-template-columns:repeat(4,1fr)}
.hero div{border-left:2px solid #51d2b2;padding-left:14px;color:#d2e1e7}
strong{display:block;color:white;font-size:clamp(21px,3vw,31px)}
nav{padding:20px 10px;font-size:14px}
a{color:#125c63;font-weight:650;text-underline-offset:4px}
section{background:white;border:1px solid #dbe4e6;border-radius:16px;
 margin:0 0 18px;padding:clamp(16px,3vw,32px);break-inside:avoid}
section p{color:#4b6270;margin:5px 0 18px;font-size:15px}
.plot,.scroll{overflow:auto}
svg{min-width:745px;width:100%;display:block}
svg text{font:550 13px system-ui;fill:#3d5363}
svg .onbar{font-weight:700;fill:#fff;font-size:12px}
.key,.badges{font-size:14px;margin:12px 0 0}
.badges span{padding:4px 9px;background:#f1f5f7;border-radius:5px}
.Completed,.ok{color:#08766c;font-weight:700}
.Incomplete{color:#ad5117;font-weight:700}
.Rejected,.bad{color:#ac3248;font-weight:700}
.stack{display:flex;height:28px;border-radius:6px;overflow:hidden;
 background:#eef2f3;margin:20px 0}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));
 gap:12px 24px;margin:22px 0 0}
dl div{border-top:1px solid #dce4e8;padding-top:9px}
dt{font-size:13px;color:#546977}
dd{font-size:19px;font-weight:650;margin:0}
table{border-collapse:collapse;width:100%;text-align:right;
 font-size:14px;white-space:nowrap}
thead{background:#eaf1f4;color:#425968}
td,th{padding:10px;border-bottom:1px solid #dce4e8}
th:first-child{text-align:left}
li{margin:6px 0}
@media(max-width:660px){.hero{grid-template-columns:1fr 1fr}
 dl{grid-template-columns:1fr 1fr;gap:10px}.key,nav{gap:8px 14px}}
@media print{nav{display:none}svg{min-width:0}body{background:white}
 .scroll,.plot{overflow:visible}td,th{padding:3px;font-size:10px}}
"""


def render_report(
    day: Recording, summary: Summary, action_seed: int | None,
    multiplier: float | None, *, policy_name: str | None = None,
) -> str:
    """Render a portable verification report without requesting other files."""
    cfg = day.config
    rows = day.intervals
    n = cfg.num_chargers
    title = (f"{n} charging point{'s' if n != 1 else ''} · "
             f"{cfg.grid_capacity_kw:g} kW grid")
    source = ("Manual commands" if action_seed is None
              else f"Action seed {action_seed}")
    signal = ("Manual commands" if action_seed is None
              else "Uniform random feasible actions")
    if policy_name:
        label = escape(policy_name)
        title = f"{label} · {title}"
        source = ("Deterministic" if action_seed is None else source)
        signal = f"Decisions from {label}"
    offered = summary["offered_requested_kwh"]
    demand = f"{multiplier:g}× demand" if multiplier is not None else "Manual"
    prices = [r.info.price_per_kwh for r in rows]
    bands = []
    for start, end, price in day.tariff_bands():
        bands.append(f"<span>{_clock(day, start)}–{_clock(day, end)} "
                     f"· {price:g}</span>")
    tariff = _stairs(day, "Tariff", [("CU / kWh", TEAL, prices)])
    power = _stairs(day, "Station power in kW", [
        ("Requested", BLUE, [r.requested_kw for r in rows]),
        ("Actual peak", TEAL, [r.info.instantaneous_kw for r in rows]),
        ("Actual mean", AMBER, [r.info.average_kw for r in rows]),
    ], cap=cfg.grid_capacity_kw)
    money = _stairs(day, "Cumulative cost and reward in CU", [
        ("Bill", BLUE, [r.totals.electricity_cost for r in rows]),
        ("Reward", AMBER, [r.totals.cumulative_reward for r in rows]),
    ], cumulative=True)
    rejected = "".join(
        f"<span>{escape(s.vehicle_id)} · {_clock(day, s.arrival_step)}</span>"
        for s in day.sessions if s.slot is None
    ) or "None"
    verification = "".join(
        f'<li>{label} · <b class="{"ok" if ok else "bad"}">'
        f'{"Pass" if ok else "FAIL"}</b></li>'
        for label, ok in checks(day).items()
    )
    excess = summary["capacity_violations"]
    status = "bad" if excess else "ok"
    assumptions = (
        "Synthetic daily prices and independent Poisson arrivals. Uniform "
        "capacity choices, initial charge and parking draws simplify real "
        "demand. Clipping stays at midnight can create artificial urgency."
        if multiplier is not None else "Manually supplied verification inputs."
    )
    m = day.metrics
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EV station · {title} · seed {cfg.random_seed}</title>
<style>{_STYLE}</style></head><body>
<header><div class="wrap">
<small>EV CHARGING &nbsp; / &nbsp; SIMULATOR VERIFICATION</small>
<h1>{title}</h1>
<p>{demand} · Scenario seed {cfg.random_seed} · {source}
 · {cfg.duration_hours:g} h · {len(rows)} intervals of
{cfg.step_minutes:g} min
 · {cfg.charging_efficiency:.1%} efficiency</p>
<div class="hero">
<div>Completed / offered
<strong>{m.completed} / {len(day.sessions)}</strong></div>
<div>Battery delivery<strong>{m.battery_gain_kwh:,.2f} kWh</strong></div>
<div>Electricity bill<strong>{m.electricity_cost:,.2f} CU</strong></div>
<div>Reward<strong>{m.cumulative_reward:,.2f} CU</strong></div>
</div></div></header>
<main><nav><a href="#power">Power</a><a href="#slots">Chargers</a>
<a href="#energy">Energy balance</a><a href="#vehicles">Vehicles</a>
<a href="#metrics">All metrics</a><a href="#audit">Checks</a></nav>
<section><h2>Published electricity tariff</h2>
<p>Grid price in cost units (CU) per kWh. Changes apply at the start
of each listed band. Times are elapsed from midnight.</p>
{tariff}<div class="badges">{''.join(bands)}</div></section>
<section id="power"><h2>Station power · kW</h2>
<p>The dashed line marks the {cfg.grid_capacity_kw:g} kW shared limit.
Positive draws start together. Early finishes reduce interval means.
<b class="{status}">{excess} intervals above capacity.</b></p>{power}</section>
<section id="slots"><h2>Charger occupancy</h2>
<p>Bars span arrival to departure. Short bars keep the exact duration.
Hover for vehicle details or see the service table.</p>
<div class="key"><b class="Completed">Completed</b>
<b class="Incomplete">Incomplete</b></div>
{_lanes(day, 'occupancy')}
<h3>Rejected arrivals · no slot</h3>
<div class="badges Rejected">{rejected}</div></section>
<section><h2>Requested charging power by slot</h2>
<p>kW reserved at each decision. Empty and idle slots both draw zero.</p>
{_lanes(day, 'allocation')}
<div class="key"><span>Gray · 0 kW</span><span>Blue intensity increases
to {cfg.charger_power_limit_kw:g} kW. Hover for exact requests.</span></div>
</section>
<section><h2>Remaining battery demand · kWh</h2>
<p>Each path starts at arrival. Updates appear at interval ends.
Dots mark departure deficits. Blank spans are vacant.</p>
{_lanes(day, 'demand')}</section>
<section><h2>Electricity cost and cumulative reward · CU</h2>
<p>Separate scales start at zero. Undiscounted reward includes
{cfg.shortage_penalty:g} CU per unmet battery kWh at departure.</p>
{money}</section>
<section id="energy"><h2>Offered energy · {offered:,.3f} kWh</h2>
<p>Battery-side demand across every offer. Rejections are counted
separately from admitted departure shortages.</p>{_balance(summary)}</section>
<section id="vehicles"><h2>Vehicle service</h2>
<p>Energy in battery kWh. A rejected vehicle retains its declared deadline
and has no charger or completion status.</p>{_service_table(day)}</section>
<section id="metrics"><h2>Episode metrics</h2>
<p>Completion counts admitted vehicles at target on departure. Fulfillment
measures delivered energy. N/A indicates a zero denominator.</p>
{_metrics(summary)}</section>
<section id="audit"><h2>Verification and limitations</h2>
<ul>{verification}</ul><p>{assumptions}</p>
<p>Fixed deadlines and no early slot release make admissions independent
of charging commands. Rejected demand carries no reward penalty.</p>
<p>{signal} test the simulator. This demonstration
does not evaluate RL performance or establish causal differences between
station sizes.</p></section></main></body></html>"""
