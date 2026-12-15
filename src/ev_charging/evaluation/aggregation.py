"""Family-specific estimates with matched days as statistical units."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from fractions import Fraction
from itertools import combinations
from math import fsum
from random import Random
from statistics import fmean, stdev

from .benchmark import OBJECTIVES, RANDOM, Design, Row, Tables


KEYS = ("family", "scenario", "chargers", "multiplier", "scenario_seed")
PAIRED = (
    "cumulative_reward", "electricity_cost", "battery_gain_kwh",
    "completed", "admitted_fulfillment", "admitted_completion_rate",
)
RATIOS = {
    "admitted_fulfillment": ("battery_gain_kwh", "admitted_requested_kwh"),
    "all_offer_fulfillment": ("battery_gain_kwh", "offered_requested_kwh"),
    "admitted_completion_rate": ("completed", "admitted"),
    "all_offer_completion_rate": ("completed", "offered"),
    "rejection_rate": ("rejected", "offered"),
    "cost_per_battery_kwh": ("electricity_cost", "battery_gain_kwh"),
    "effective_grid_price": ("electricity_cost", "grid_energy_kwh"),
    **{band + "_share": (band + "_grid_kwh", "grid_energy_kwh")
       for band in ("off_peak", "standard", "peak")},
}


def grouped(rows: list[Row], *keys: str) -> dict[tuple, list[Row]]:
    """Preserve configuration order across grouped tables."""
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def quantile(ordered: list[float], p: float) -> float:
    """Linearly interpolate a sorted, nonempty sample at (n - 1)p."""
    index = (len(ordered) - 1) * p
    i = int(index)
    x = ordered[i]
    return x if i == index else x + (ordered[i + 1] - x) * (index - i)


def describe(values: Iterable[float | None]) -> Row:
    """Report nulls separately. Singleton SD is undefined."""
    raw = list(values)
    valid = sorted(x for x in raw if x is not None)
    return {
        "valid": len(valid), "undefined": len(raw) - len(valid),
        "mean": fmean(valid) if valid else None,
        "sd": stdev(valid) if len(valid) > 1 else None,
        **{key: quantile(valid, p) if valid else None
           for key, p in (("min", 0), ("q1", 0.25), ("median", 0.5),
                          ("q3", 0.75), ("max", 1))},
    }


def pooled(days: list[Row], metric: str) -> float | None:
    """Use equal-day numerator and denominator sums, including empty days."""
    if metric not in RATIOS:
        return None
    a, b = RATIOS[metric]
    denominator = fsum(day[b] for day in days)
    return fsum(day[a] for day in days) / denominator if denominator else None


class Bootstrap:
    """Reuse the same day draws for each valid sample size in a run."""

    def __init__(self, seed: int, count: int) -> None:
        self.seed = seed
        self.count = count
        self.draws: dict[int, list[list[int]]] = {}

    def interval(self, values: list[float]) -> Row:
        """Percentile interval for the mean, with replacement."""
        n = len(values)
        if not n:
            return {"ci_low": None, "ci_high": None}
        if min(values) == max(values):
            return {"ci_low": values[0], "ci_high": values[0]}
        if n not in self.draws:
            rng = Random(self.seed)
            self.draws[n] = [rng.choices(range(n), k=n)
                             for _ in range(self.count)]
        means = sorted(fsum(map(values.__getitem__, draw)) / n
                       for draw in self.draws[n])
        return {"ci_low": quantile(means, 0.025),
                "ci_high": quantile(means, 0.975)}


def paired(
    left: list[Row], right: list[Row], metric: str, bootstrap: Bootstrap,
) -> Row:
    """Compute left minus right within day, dropping only undefined pairs."""
    by_id = {r["scenario"]: r[metric] for r in right}
    if len(left) != len(by_id) or {r["scenario"] for r in left} != set(by_id):
        raise ValueError("Unpaired scenarios")
    pairs = [(r[metric], by_id[r["scenario"]]) for r in left]
    valid = [x - y for x, y in pairs if x is not None and y is not None]
    return {**describe(valid + [None] * (len(left) - len(valid))),
            **bootstrap.interval(valid)}


def frequency(rows: list[Row], obj: str, mode: str) -> Row:
    """Distinguish trial, daily mean and daily best success denominators."""
    outcomes = []
    certified = 0
    for group in grouped(rows, "scenario").values():
        tags = [r[obj + "_outcome"] for r in group]
        known = group[0][obj + "_regret_" + (
            "cu" if obj == "economic" else "kwh"
        )] is not None
        certified += int(known)
        if mode == "trials":
            outcomes.extend(tags)
        else:
            # A mean loses if any repetition loses. A best loses if all do.
            strict = (any if mode == "mean" else all)(
                tag == "strict" for tag in tags
            )
            outcomes.append("strict" if strict else
                            "match" if known else "unresolved")
    counts = Counter(outcomes)
    matches = counts["match"]
    known_units = sum(r[obj + "_regret_" + (
        "cu" if obj == "economic" else "kwh"
    )] is not None for r in rows) if mode == "trials" else certified
    return {
        "objective": obj, "mode": mode, "certified_days": certified,
        "units": len(outcomes), "certified_units": known_units,
        "matches": counts["match"], "strict": counts["strict"],
        "unresolved": counts["unresolved"],
        "match_rate_certified": matches / known_units if known_units
        else None,
    }


def daily(tables: Tables, metrics: list[str]) -> list[Row]:
    """Average repetitions before any family or matched-day calculation."""
    days = []
    for (scenario, policy), rows in grouped(
        tables["episode_results"], "scenario", "policy",
    ).items():
        label = {k: rows[0][k] for k in (*KEYS, "policy")}
        day = {**label, "repetitions": len(rows)}
        for metric in metrics:
            values = [r[metric] for r in rows if r[metric] is not None]
            day[metric] = fmean(values) if values else None
            if policy == RANDOM:
                tables["within_random"].append({
                    **label, "metric": metric,
                    **describe(r[metric] for r in rows),
                })
        for key in ("bill_fraction", "battery_fraction", "completed"):
            day[key + "_mean_exact"] = sum(
                Fraction(r[key]) for r in rows
            ) / len(rows)
        days.append(day)
    return days


def tradeoffs(days: list[Row], tables: Tables) -> None:
    """Compare exact daily bill, battery kWh and completion means."""
    for (scenario,), group in grouped(days, "scenario").items():
        scores = {
            r["policy"]: (-r["bill_fraction_mean_exact"],
                          r["battery_fraction_mean_exact"],
                          r["completed_mean_exact"]) for r in group
        }
        for row in group:
            policy = row["policy"]
            x = scores[policy]
            row["nondominated"] = not any(
                y != x and all(b >= a for a, b in zip(x, y))
                for y in scores.values()
            )
            if "PriceAwarePolicy" in scores and policy != "PriceAwarePolicy":
                y = scores["PriceAwarePolicy"]
                tables["tradeoffs"].append({
                    "scenario": scenario, "family": row["family"],
                    "reference": policy, "cheaper": y[0] > x[0],
                    "cheaper_no_less_energy": y[0] > x[0] and y[1] >= x[1],
                    "cheaper_less_energy": y[0] > x[0] and y[1] < x[1],
                    "delta_completed": float(y[2] - x[2]),
                })
            if policy == "LSTPolicy" and "EDFPolicy" in scores:
                y = scores["EDFPolicy"]
                row["edf_more_completed"] = y[2] > x[2]
                row["lst_more_energy_fewer_complete"] = (
                    y[2] > x[2] and x[1] > y[1]
                )


def aggregate(design: Design, tables: Tables) -> None:
    """Construct separate within-day, between-day and paired results."""
    raw = tables["episode_results"]
    exclude = {*KEYS, "policy", "repetition", "policy_seed", "trace",
               "actions", "cost_fraction", "battery_fraction", "bill_fraction",
               "economic_outcome", "energy_outcome"}
    metrics = [k for k in raw[0] if k not in exclude]
    days = daily(tables, metrics)
    tradeoffs(days, tables)
    tables["scenario_policy_summary"] = days
    bootstrap = Bootstrap(design.bootstrap_seed, design.resamples)
    groups = grouped(days, "family", "policy")
    for (family, policy), episodes in grouped(raw, "family", "policy").items():
        rows = groups[family, policy]
        label = {"family": family, "policy": policy}
        for metric in metrics:
            vals = [r[metric] for r in rows]
            ci = (bootstrap.interval(vals)
                  if metric == "cumulative_reward" else {})
            tables["family_summary"].append({
                **label, "metric": metric, **describe(vals), **ci,
                "pooled": pooled(rows, metric),
                "undefined_episodes": sum(r[metric] is None for r in episodes),
            })
        modes = ("mean", "best", "trials") if policy == RANDOM else ("mean",)
        for obj in OBJECTIVES:
            for mode in modes:
                tables["optimality_frequency"].append({
                    **label, **frequency(episodes, obj, mode),
                })
    for family, in grouped(days, "family"):
        for right, left in combinations(design.policies, 2):
            for metric in PAIRED:
                result = paired(groups[family, left], groups[family, right],
                                metric, bootstrap)
                tables["paired_comparisons"].append({
                    "family": family, "policy": left, "reference": right,
                    "metric": metric, **result,
                })
