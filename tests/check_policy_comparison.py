"""Replay six online policies on the same five development scenarios."""

import argparse
import csv
from collections.abc import Sequence
from dataclasses import replace
from math import fsum, isclose
from pathlib import Path
from statistics import median
from time import perf_counter

from ev_charging.config import SimulationConfig
from ev_charging.demonstrate import export
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    ChargingStationEnv, PublicStationInfo,
)
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.policies import (
    EDFPolicy, FCFSPolicy, ImmediateChargingPolicy, LSTPolicy,
    PriceAwarePolicy, RandomPolicy, SchedulingPolicy,
)
from ev_charging.policies.lst import slack_order
from ev_charging.recording import (
    Recording, Summary, checks, run_episode, summarize,
)
from ev_charging.report import render_report
from price_diagnostics import decision_rows, economic_rows, tariff_rows
from test_station_days import CASES


SCENARIO_SEED = 42
POLICY_SEED = 7
REPEATS = 5


def individual_bounds(
    day: Recording, offers: Sequence[Vehicle],
) -> tuple[int, float]:
    """Relax shared competition, preserving discrete levels and deadlines."""
    cfg = day.config
    limits = {v.vehicle_id: v.max_power_kw for v in offers}
    bounds = []
    for session in day.sessions:
        if session.slot is None:
            continue
        cap = min(limits[session.vehicle_id], cfg.charger_power_limit_kw,
                  cfg.grid_capacity_kw)
        power = max(p for p in cfg.power_levels_kw if p <= cap)
        steps = session.departure_step - session.arrival_step
        hours = steps * cfg.step_hours
        bound = max(0.0, session.requested_kwh
                    - power * hours * cfg.charging_efficiency)
        if bound > session.unmet_kwh + 1e-12:
            raise AssertionError(f"Individual bound exceeded for {session}")
        bounds.append(bound)
    return sum(b > 0 for b in bounds), fsum(bounds)


def audit(day: Recording, offers: Sequence[Vehicle]) -> Summary:
    """Reconcile all offers and meters with the realized recording."""
    expected = {v.vehicle_id: (v.arrival_step, v.departure_step,
                               v.requested_energy_kwh) for v in offers}
    actual = {s.vehicle_id: (s.arrival_step, s.departure_step, s.requested_kwh)
              for s in day.sessions}
    invalid = sum(not row.before.action_mask[row.action_index]
                  for row in day.intervals)
    failed = [name for name, passed in checks(day).items() if not passed]
    if actual != expected or failed or invalid:
        raise AssertionError(f"Offer match={actual == expected}, "
                             f"failed={failed}, invalid={invalid}")
    count, bound = individual_bounds(day, offers)
    demand = day.metrics.admitted_requested_kwh
    return {
        **summarize(day), "invalid_actions": invalid,
        "individually_infeasible": count, "individual_bound_kwh": bound,
        "above_bound_kwh": day.metrics.unmet_kwh - bound,
        "fulfillment_upper_bound": 1 - bound / demand if demand else None,
    }


def urgency_steps(
    day: Recording, public: PublicStationInfo,
) -> list[dict[str, int | float]]:
    """Audit LST after the run using pre-action slack and actual meters."""
    rows = []
    previous = []
    for row in day.intervals:
        order = slack_order(row.before, public)
        # A slot and its fixed departure identify a continuing occupant.
        current = [(i, row.before.step + h) for _, h, i in order]
        common = set(previous).intersection(current)
        changed = ([key for key in previous if key in common]
                   != [key for key in current if key in common])
        previous = current
        stats: dict[str, int | float] = {
            "step": row.before.step, "priority_reversal": int(changed),
        }
        for group, negative in (("negative", True), ("nonnegative", False)):
            slots = [i for slack, _, i in order if (slack < 0) == negative]
            stats[group] = len(slots)
            stats[group + "_charged"] = sum(
                row.action_kw[i] > 0 for i in slots
            )
            stats[group + "_kwh"] = fsum(
                row.info.slots[i].charge.battery_gain_kwh for i in slots
            )
        rows.append(stats)
    return rows


def urgency_summary(
    day: Recording, steps: list[dict[str, int | float]],
) -> Summary:
    """Separate vehicle-interval counts from counts of decision boundaries."""
    summary: Summary = {
        "negative_steps": sum(r["negative"] > 0 for r in steps),
        "peak_negative": max(r["negative"] for r in steps),
        "mixed_steps": sum(r["negative"] > 0 and r["nonnegative"] > 0
                           for r in steps),
        "reversals": sum(r["priority_reversal"] for r in steps),
    }
    for group in ("negative", "nonnegative"):
        for key in (group, group + "_charged", group + "_kwh"):
            summary[key] = sum(r[key] for r in steps)
    delivered = fsum(r["negative_kwh"] + r["nonnegative_kwh"] for r in steps)
    if not isclose(delivered, day.metrics.battery_gain_kwh,
                   rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError("Slack groups do not reconcile with delivery")
    return summary


def timings(
    env: ChargingStationEnv, policy: SchedulingPolicy, day: Recording,
    name: str, seed: int | None, multiplier: float,
) -> dict[str, float]:
    """Time selection, simulator replay and in-memory HTML independently."""
    states = [row.before for row in day.intervals]
    indices = [row.action_index for row in day.intervals]
    public = env.public_info
    summary = summarize(day)
    samples = []
    for _ in range(REPEATS + 1):
        policy.reset()
        start = perf_counter()
        replay = [policy.select_action(state, public) for state in states]
        selected = perf_counter()
        env.reset()
        for index in indices:
            env.step_index(index)
        simulated = perf_counter()
        render_report(day, summary, seed, multiplier, policy_name=name)
        rendered = perf_counter()
        if replay != indices or env.metrics != day.metrics:
            raise AssertionError("Timed replay diverged")
        samples.append((selected - start, simulated - selected,
                        rendered - simulated))
    select, simulate, report = map(median, zip(*samples[1:]))
    return {"select_us_step": select * 1e6 / len(states),
            "simulate_us_step": simulate * 1e6 / len(states),
            "render_ms_day": report * 1e3}


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Keep full numeric precision and use empty cells for undefined values."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(output: Path) -> None:
    """Generate each offer list once, audit pairing and save local outputs."""
    output.mkdir(parents=True, exist_ok=False)
    results = []
    runtimes = []
    urgency = []
    boundaries = []
    tariff_data = []
    decisions = []
    for size, multiplier in CASES:
        cfg = replace(SimulationConfig.for_station(size),
                      random_seed=SCENARIO_SEED)
        model = ArrivalModel(demand_multiplier=multiplier)
        offers = model.generate(cfg)
        env = ChargingStationEnv(cfg, offers, generate_prices(cfg))
        policies: tuple[SchedulingPolicy, ...] = (
            RandomPolicy(POLICY_SEED), ImmediateChargingPolicy(), FCFSPolicy(),
            EDFPolicy(), LSTPolicy(), PriceAwarePolicy(),
        )
        outcomes = []
        for policy in policies:
            name = type(policy).__name__
            seed = POLICY_SEED if isinstance(policy, RandomPolicy) else None
            labels = {"chargers": size, "multiplier": multiplier,
                      "scenario_seed": SCENARIO_SEED, "policy": name,
                      "policy_seed": seed}
            day = run_episode(env, policy.select_action)
            metrics = audit(day, offers)
            slots = {s.vehicle_id: s.slot for s in day.sessions}
            if not outcomes:
                assignments = slots
            elif slots != assignments:
                raise AssertionError(f"Admission mismatch for {labels}")
            outcomes.append((labels, metrics))
            tariff_data.extend({**labels, **r} for r in tariff_rows(day))
            if isinstance(policy, PriceAwarePolicy):
                case = f"{size}x{multiplier}"
                decisions.extend({"case": case, **r}
                                 for r in decision_rows(day, env.public_info))
            if isinstance(policy, LSTPolicy):
                steps = urgency_steps(day, env.public_info)
                boundaries.extend({**labels, **s} for s in steps)
                bounds = ("individually_infeasible", "individual_bound_kwh",
                          "fulfillment_upper_bound")
                urgency.append({**labels, **urgency_summary(day, steps),
                                **{key: metrics[key] for key in bounds}})
            runtimes.append({**labels, **timings(
                env, policy, day, name, seed, multiplier,
            )})
            if size == 6 and multiplier == 1:
                export(day, output / name, action_seed=seed, model=model,
                       policy_name=name)
            print(f"{size} chargers x{multiplier} {name}: "
                  f"{metrics['offered']} offers, "
                  f"{metrics['unmet_kwh']:.3f} kWh shortage")
        references = {label["policy"]: values for label, values in outcomes}
        for labels, metrics in outcomes:
            result = {**labels, **metrics}
            for key in ("offered_requested_kwh", "admitted_requested_kwh"):
                if metrics[key] != references["RandomPolicy"][key]:
                    raise AssertionError(f"Unmatched demand for {labels}")
            for prefix, baseline in (
                ("delta_", references["RandomPolicy"]),
                ("delta_vs_immediate_", references["ImmediateChargingPolicy"]),
                ("delta_vs_edf_", references["EDFPolicy"]),
                ("delta_vs_lst_", references["LSTPolicy"]),
            ):
                for key, value in metrics.items():
                    base = baseline[key]
                    result[prefix + key] = (
                        None if value is None or base is None else value - base
                    )
            results.append(result)
    write_rows(output / "comparison.csv", results)
    write_rows(output / "timing.csv", runtimes)
    write_rows(output / "urgency.csv", urgency)
    write_rows(output / "urgency_steps.csv", boundaries)
    write_rows(output / "tariff_utilization.csv", tariff_data)
    examples, example_decisions = economic_rows()
    write_rows(output / "economic_cases.csv", examples)
    write_rows(output / "price_decisions.csv", decisions + example_decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory under results/demonstrations/")
    compare(parser.parse_args().output)
