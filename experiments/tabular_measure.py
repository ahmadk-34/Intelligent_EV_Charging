"""Day-level audits and coverage measurements for frozen tabular policies."""

from collections import Counter, defaultdict
from dataclasses import asdict
from math import fsum
from statistics import fmean, median
from time import perf_counter

from ev_charging.agents.action_values import EpsilonGreedyPolicy
from ev_charging.agents.model import TabularModel
from ev_charging.evaluation.frozen import check_compatibility, episode_record
from ev_charging.recording import Recording, run_episode
from ev_charging.scenarios import Scenarios


def visits(model: TabularModel) -> dict:
    """Count state reuse and active versus idle-only pair visits."""
    states = Counter()
    counts = Counter()
    for (state, action), frequency in model.visits.items():
        states[state] += frequency
        group = "multi" if state.max_id else "single"
        counts[group] += frequency
        counts[group + "_pairs"] += 1
        counts["charging"] += frequency * (action > 0)
    return dict(counts, states=len(states), pairs=len(model.visits),
                median=median(states.values()) if states else None,
                once=sum(n == 1 for n in states.values()),
                maximum=max(states.values(), default=0))


def diagnose(
    day: Recording, model: TabularModel, seen: set, spans: dict,
) -> dict:
    """Audit only public observations against preexisting visit counts."""
    counts = Counter()
    urgency = defaultdict(Counter)
    table = model.table
    for row in day.intervals:
        obs, action = row.before, row.action_index
        state = table.encoder.encode(obs)
        ids = tuple(i for i, ok in enumerate(obs.action_mask) if ok)
        group = "multi" if len(ids) > 1 else "single"
        bucket = urgency[state.urgency]
        bucket["n"] += 1
        bucket["charge"] += action > 0
        bucket["shortage"] += row.info.departure_shortage_kwh
        counts[group] += 1
        counts[group + "_state"] += state not in seen
        counts[group + "_pair"] += (state, action) not in model.visits
        if group == "single":
            continue
        vehicle = obs.slots[0]
        counts["charge"] += action > 0
        counts["full"] += action == state.max_id
        counts["feasible"] += len(ids)
        known = [table.get(state, j) for j in ids
                 if (state, j) in model.visits]
        unknown = len(ids) - len(known)
        counts["unseen_legal"] += unknown
        counts["any_unseen"] += unknown > 0
        counts["strict"] += int(bool(unknown and known)
                                and table.initial_value > max(known))
        counts["strict_chosen"] += int(
            (state, action) not in model.visits and bool(known)
            and table.initial_value > max(known)
        )
        spans[state].append((vehicle.remaining_demand_kwh,
                             vehicle.remaining_steps))
    return {"counts": dict(counts), "urgency": dict(urgency)}


def ratio(a: float, b: float) -> float | None:
    """Preserve undefined ratios when the population is empty."""
    return a / b if b else None


def aggregate(rows: list[dict]) -> dict:
    """Use all days for means and pool service denominators explicitly."""
    if not rows:
        raise ValueError("No days to aggregate")
    metrics = [r["metrics"] for r in rows]

    def total(key: str) -> float:
        return fsum(m[key] for m in metrics)

    days = len(rows)
    if total("capacity_violations") or total("transitions") != 96 * days:
        raise AssertionError("Physical audit failed")
    return dict(
        days=days, empty=sum(m["offered"] == 0 for m in metrics),
        reward=total("cumulative_reward") / days,
        cost=total("electricity_cost") / days, unmet=total("unmet_kwh") / days,
        requested=total("admitted_requested_kwh"), offered=total("offered"),
        delivered=total("battery_gain_kwh"), rejected=total("rejected"),
        rejected_kwh=total("rejected_requested_kwh"),
        admitted=total("admitted"), completed=total("completed"),
        fulfillment=ratio(total("battery_gain_kwh"),
                          total("admitted_requested_kwh")),
        all_fulfillment=ratio(total("battery_gain_kwh"),
                              total("offered_requested_kwh")),
        completion=ratio(total("completed"), total("admitted")),
        all_completion=ratio(total("completed"), total("offered")),
        peak=max(m["peak_instantaneous_kw"] for m in metrics),
        violations=total("capacity_violations"),
    )


def probe(
    model: TabularModel, days: Scenarios, seed: int, epsilon: float,
) -> tuple[dict, list[dict]]:
    """Evaluate a fixed policy with an isolated stream and record raw days."""
    check_compatibility(model, days)
    seen = {s for s, _ in model.visits}
    before = list(model.table.entries())
    policy = EpsilonGreedyPolicy(model.table, epsilon=epsilon, seed=seed)
    spans = defaultdict(list)
    rows = []
    combined = Counter()
    urgency = defaultdict(Counter)
    for env in days:
        start = perf_counter()
        day = run_episode(env, policy.select_action)
        elapsed = perf_counter() - start
        record = episode_record(day, elapsed, 0, {"updates": 0,
                                                "epsilon": epsilon})
        raw = asdict(record)
        del raw["selection_seconds"]
        raw.update(diagnose(day, model, seen, spans))
        combined.update(raw["counts"])
        for key, counts in raw["urgency"].items():
            urgency[key].update(counts)
        rows.append(raw)
    if before != list(model.table.entries()):
        raise AssertionError("Probe changed model")
    repeated = [v for v in spans.values() if len(v) > 1]
    widths = [max(d for d, _ in v) - min(d for d, _ in v) for v in repeated]
    alias = dict(repeated=len(repeated),
                 kwh=fmean(widths) if widths else None,
                 deadlines=sum(len({h for _, h in v}) > 1 for v in repeated))
    return dict(**aggregate(rows), counts=dict(combined),
                urgency=dict(urgency), alias=alias, epsilon=epsilon), rows
