"""Day summaries and paired, crossed resampling of scenarios and fits."""

from collections import Counter
from itertools import combinations
from random import Random
from statistics import fmean, median

from ev_charging.evaluation.aggregation import (
    RATIOS, describe, pooled, quantile,
)
from ev_charging.evaluation.benchmark import CERTIFIED
from experiments.run_comparison import (
    MARGIN, METHODS, REPS, SAMPLES, SEED, SELECTED,
)

REWARD = "cumulative_reward"
BILL = "electricity_cost"
GAIN = "battery_gain_kwh"
SERVICE = ("admitted_fulfillment", "admitted_completion_rate",
           "all_offer_fulfillment", "all_offer_completion_rate")
ENDPOINTS = (REWARD, BILL, GAIN, "unmet_kwh", *SERVICE)
BASE = (REWARD, BILL, GAIN, "unmet_kwh", "completed")
DENOMS = tuple(RATIOS[k][1] for k in SERVICE)


def daily(group: list[dict]) -> dict:
    """Average a day's repetitions, keeping undefined rates explicit."""
    result = {}
    for key in group[0]:
        if key.endswith("_outcome"):
            continue
        values = [m[key] for m in group if m[key] is not None]
        if key in DENOMS:
            if len(set(values)) != 1 or len(values) != len(group):
                raise ValueError("Unmatched admission or offer totals")
            result[key] = values[0]
        else:
            result[key] = fmean(values) if values else None
    return result


def distribution(rows: list[dict]) -> dict:
    """Distinguish a mean of daily rates from a pooled service fraction."""
    out = {}
    for key in rows[0]:
        stats = describe(r[key] for r in rows)
        if key in RATIOS:
            stats["pooled"] = pooled(rows, key)
        out[key] = stats
    return out


def interval(values: list) -> dict:
    """Use interpolated percentiles, skipping undefined draws only."""
    valid = sorted(x for x in values if x is not None)
    return dict(n=len(valid), low=quantile(valid, 0.025) if valid else None,
                high=quantile(valid, 0.975) if valid else None)


def resample(
    matrices: dict, count: int, seed: int,
) -> dict[str, dict[str, list]]:
    """Share day draws and draw paired training blocks once per replicate."""
    # Each learner has five rows per day. All other methods have a single
    # day summary, including the five-stream Random average.
    days = len(next(iter(matrices.values())))
    if days == 0 or count < 1:
        raise ValueError("No resampling units")
    columns = {}
    anchors = [tuple(g[0][k] for k in DENOMS)
               for g in next(iter(matrices.values()))]
    for name, matrix in matrices.items():
        width = REPS if name in SELECTED else 1
        if len(matrix) != days or any(
            len(group) != width or any(
                tuple(m[k] for k in DENOMS) != anchors[i] for m in group
            ) for i, group in enumerate(matrix)
        ):
            raise ValueError("Incomplete or unmatched matrix")
        columns[name] = [
            [[m[k] for group in matrix for m in group] for k in BASE],
            width,
        ]
    rng = Random(seed)
    draws = {name: {k: [] for k in ENDPOINTS} for name in matrices}
    for _ in range(count):
        indices = [rng.randrange(days) for _ in range(days)]
        blocks = [rng.randrange(REPS) for _ in range(REPS)]
        cells = [i * REPS + j for i in indices for j in blocks]
        totals = [sum(anchors[i][k] for i in indices) for k in range(4)]
        for name, (cols, width) in columns.items():
            rows = cells if width > 1 else indices
            sums = {k: sum(map(col.__getitem__, rows)) / width
                    for k, col in zip(BASE, cols, strict=True)}
            for k in ENDPOINTS[:4]:
                draws[name][k].append(sums[k] / days)
            for k, denom in zip(SERVICE, totals, strict=True):
                value = sums[RATIOS[k][0]] / denom if denom else None
                draws[name][k].append(value)
    return draws


def difference(left: float | None, right: float | None) -> float | None:
    """Subtract only when both endpoints are defined."""
    if left is None or right is None:
        return None
    return left - right


def contrast(a: dict, b: dict, x: list, y: list) -> dict:
    """Compare two estimates with matched bootstrap draws."""
    left = a.get("pooled", a["mean"])
    right = b.get("pooled", b["mean"])
    delta = difference(left, right)
    pct = 100 * delta / abs(right) if right and delta is not None else None
    ci = interval([difference(u, v) for u, v in zip(x, y, strict=True)])
    return dict(delta=delta, relative_pct=pct, **ci)


def service_rule(pair: dict) -> dict:
    """Only support lower bills when both service intervals fit inside."""
    rates = [pair[k] for k in SERVICE[:2]]
    if any(not r["n"] for r in rates):
        status = "Undefined"
    elif all(r["low"] >= -MARGIN and r["high"] <= MARGIN for r in rates):
        status = "Comparable"
    elif any(r["high"] < -MARGIN for r in rates):
        status = "Deficit"
    elif any(r["low"] > MARGIN for r in rates):
        status = "Higher on at least one measure"
    else:
        status = "Unresolved"
    return dict(service=status, lower_bill=(
        status == "Comparable" and pair[BILL]["high"] < 0
    ))


def contrasts(stats: dict, draws: dict) -> list[dict]:
    """Store both directions so the denominator follows the comparator."""
    pairs = []
    for a, b in combinations(stats, 2):
        for left, right in ((a, b), (b, a)):
            metrics = {
                k: contrast(stats[left][k], stats[right][k],
                            draws[left][k], draws[right][k])
                for k in ENDPOINTS
            }
            pairs.append(dict(left=left, right=right, metrics=metrics,
                              **service_rule(metrics)))
    return pairs


def certificates(days: list[dict]) -> dict:
    """Preserve discrete proof counts separately from continuous bounds."""
    refs = [d["bounds"] for d in days]
    out = {}
    for obj, unit in (("economic", "cu"), ("energy", "kwh")):
        statuses = Counter(r[obj + "_status"] for r in refs)
        n = sum(statuses[k] for k in CERTIFIED)
        out[obj] = dict(statuses=dict(statuses), proven=n,
                        unresolved=len(refs) - n,
                        optimum=describe(r[f"{obj}_optimum_{unit}"]
                                         for r in refs))
    for k in ("economic_lower_cu", "energy_upper_kwh", "economic_gap_cu",
              "energy_gap_kwh", "individual_min_shortage_kwh"):
        out[k] = fmean(r[k] for r in refs)
    return out


def analyze_load(days: list[dict], index: int) -> dict:
    """Construct day-by-fit matrices and report all conditional summaries."""
    groups = {name: [] for name in METHODS}
    visits = {name: Counter() for name in SELECTED}
    deficits = {name: [] for name in METHODS}
    for day in days:
        for name in METHODS:
            runs = [r for r in day["traces"].values()
                    if r.get("method") == name]
            groups[name].append([r["metrics"] for r in runs])
            for run in runs:
                deficits[name].extend(s["unmet_kwh"] for s in run["sessions"]
                                      if s["slot"] is not None)
                if name in SELECTED:
                    visits[name].update(run["coverage"])

    curves = {name: [daily(group) for group in matrix]
              for name, matrix in groups.items()}
    stats = {name: distribution(rows) for name, rows in curves.items()}
    matrices = {name: matrix if name in SELECTED else [
        [r] for r in curves[name]
    ] for name, matrix in groups.items()}
    draws = resample(matrices, SAMPLES, SEED + index)
    for name, metrics in stats.items():
        for k in ENDPOINTS:
            metrics[k]["interval"] = interval(draws[name][k])
    fits = {}
    for name in SELECTED:
        fits[name] = [
            {k: fmean(row[j][k] for row in groups[name]) for k in BASE}
            for j in range(REPS)
        ]
    demands = [d["bounds"]["admitted_kwh"] for d in days]
    middle = median([x for x in demands if x] or [0])
    example = min(range(len(days)), key=lambda i: abs(demands[i] - middle)
                  if demands[i] or not middle else float("inf"))
    return dict(load=days[0]["case"]["load"], empty=demands.count(0),
                days=len(days), methods=stats, fits=fits, coverage=visits,
                shortfall={k: describe(v) for k, v in deficits.items()},
                pairs=contrasts(stats, draws), offline=certificates(days),
                example=days[example], daily=curves)
