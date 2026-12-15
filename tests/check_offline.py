"""Reproduce matched, privileged development bounds and executable reports."""

import argparse
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from ev_charging.config import SimulationConfig
from ev_charging.demonstrate import export
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.tariffs import generate_prices
from ev_charging.optimization.bounds import Incumbents, compare
from ev_charging.optimization.exact import Result, Status, search
from ev_charging.optimization.problem import Problem, build_problem, reconcile
from ev_charging.optimization.relaxation import Relaxation, network, relax
from ev_charging.optimization.schedule import evaluate, project, replay
from ev_charging.recording import Recording, summarize
from check_policy_comparison import (
    POLICY_SEED, SCENARIO_SEED, individual_bounds, write_rows,
)
from offline_cases import fixtures, online
from test_station_days import CASES


Row = dict[str, object]
Tables = dict[str, list[Row]]


def reference_cases(tables: Tables) -> None:
    """Export exact and fractional results for all controlled cases."""
    for name, p in fixtures().items():
        a, b = (relax(network(p, energy_only=e)) for e in (False, True))
        result = search(p, max_states=1) if name == "M" else search(p)
        expected = Status.LIMIT if name == "M" else Status.OPTIMAL
        if result.status != expected:
            raise ArithmeticError(f"{name} {result.status} {result.reason}")
        row = {
            "case": name, "status": result.status, "states": result.states,
            "transitions": result.transitions, "lower_cu": a.flow.objective,
            "upper_kwh": b.delivery, "reverse_edges": a.flow.reversals,
        }
        for key, plan, path in (("economic", a, result.economic),
                                ("energy", b, result.energy)):
            ids = project(plan)
            cost, gain = evaluate(p, replay(p, ids))
            if path and not (a.flow.objective <= result.economic.cost <= cost
                             and gain <= result.energy.delivery <= b.delivery):
                raise ArithmeticError(f"Inconsistent bounds in {name}")
            row.update({
                key + "_candidate_ids": json.dumps(ids),
                key + "_candidate_cu": cost, key + "_candidate_kwh": gain,
                key + "_exact_ids": json.dumps(path.ids) if path else None,
                key + "_exact_cu": path.cost if path else None,
                key + "_exact_kwh": path.delivery if path else None,
            })
        tables["reference_cases"].append(row)
        tables["exact_timing"].append({
            "case": name, "search_ms": result.search_seconds * 1000,
        })


def candidate(
    p: Problem, energy_only: bool, case: str, tables: Tables,
) -> tuple[Relaxation, Recording]:
    """Time the stages and retain the certified fractional plan."""
    objective = "energy" if energy_only else "economic"
    label = {"case": case, "objective": objective}
    start = perf_counter()
    model = network(p, energy_only=energy_only)
    built = perf_counter()
    plan = relax(model)
    solved = perf_counter()
    ids = project(plan)
    projected = perf_counter()
    day = replay(p, ids)
    done = perf_counter()
    tables["flow_timing"].append({
        **label, "graph_ms": (built - start) * 1000,
        "solve_audit_ms": (solved - built) * 1000,
        "projection_ms": (projected - solved) * 1000,
        "replay_ms": (done - projected) * 1000,
    })
    flow = plan.flow
    tables["solver"].append({
        **label, "status": "certified relaxation",
        "vertices": model.graph.size, "original_edges": len(model.graph.edges),
        "augmentations": flow.augmentations, "reverse_steps": flow.reversals,
        "required_kwh_exact": p.demand,
        "objective_exact": flow.objective,
        "unit": "shortage kWh" if energy_only else "CU",
        "delivery_exact_kwh": plan.delivery,
    })
    for i, v in enumerate(p.admitted):
        for t in v.window:
            amount = plan.allocations[i][t]
            tables["relaxed_allocations"].append({
                **label, "vehicle": v.vehicle_id, "slot": v.slot, "step": t,
                "price": p.prices[t], "battery_kwh": float(amount),
                "battery_exact_kwh": amount, "demand_exact_kwh": v.demand,
                "shortage_on_departure_exact_kwh": (
                    plan.shortages[i] if t + 1 == v.departure else None
                ),
            })
    return plan, day


def optima(
    ref: Incumbents, result: Result,
) -> tuple[Fraction | None, Fraction | None]:
    """Accept a completed DP or exact bound equality."""
    if result.status == Status.FAILURE:
        raise ArithmeticError(result.reason)
    cost = ref.cost if ref.cost == ref.lower else None
    gain = ref.delivery if ref.delivery == ref.upper else None
    if result.status == Status.OPTIMAL:
        cost = result.economic.cost
        gain = result.energy.delivery
        if not (ref.lower <= cost <= ref.cost
                and ref.delivery <= gain <= ref.upper):
            raise ArithmeticError("Discrete optima outside reference bounds")
    return cost, gain


def bounds_row(
    p: Problem, energy: Relaxation, ref: Incumbents, result: Result,
) -> Row:
    """Keep the eight-way comparison separate from tighter exact evidence."""
    offered = sum(v.demand for v in p.offers)
    cost, gain = optima(ref, result)
    gap = ref.cost - ref.lower
    return {
        "offered_kwh": float(offered), "admitted_kwh": float(p.demand),
        "rejected_kwh": float(offered - p.demand),
        "individual_min_shortage_kwh": float(p.demand - p.individual_limit),
        "individual_max_kwh": float(p.individual_limit),
        "relaxed_min_shortage_kwh": float(p.demand - ref.upper),
        "relaxed_fulfillment": (float(energy.fulfillment)
                                if p.demand else None),
        "economic_lower_cu": float(ref.lower),
        "economic_incumbent_cu": float(ref.cost),
        "economic_source": ref.economic_source,
        "economic_gap_cu": float(gap),
        "relative_gap": float(gap / ref.cost) if ref.cost else None,
        "reward_lower_cu": -float(ref.cost),
        "reward_upper_cu": -float(ref.lower),
        "energy_incumbent_kwh": float(ref.delivery),
        "energy_source": ref.energy_source,
        "energy_upper_kwh": float(ref.upper),
        "energy_gap_kwh": float(ref.upper - ref.delivery),
        "search_status": result.status, "states": result.states,
        "transitions": result.transitions,
        "exact_cost_cu": float(cost) if cost is not None else None,
        "exact_delivery_kwh": float(gain) if gain is not None else None,
        "exact_cost_fraction": cost, "exact_delivery_fraction": gain,
        "best_known_cost_cu": float(cost if cost is not None else ref.cost),
        "best_known_kwh": float(gain if gain is not None else ref.delivery),
        "best_cost_source": ("exact_economic"
                             if cost is not None and cost < ref.cost
                             else ref.economic_source),
        "best_delivery_source": ("exact_energy"
                                 if gain is not None and gain > ref.delivery
                                 else ref.energy_source),
        "certificate": ("discrete DP" if result.status == Status.OPTIMAL
                        else "bound equality" if None not in (cost, gain)
                        else "partial or unresolved"),
    }


def development(
    output: Path, size: int, multiplier: int, tables: Tables,
) -> None:
    """Generate offers once and evaluate the same five scenario controls."""
    case = f"{size}x{multiplier}"
    cfg = replace(SimulationConfig.for_station(size),
                  random_seed=SCENARIO_SEED)
    model = ArrivalModel(demand_multiplier=multiplier)
    offers = model.generate(cfg)
    prices = generate_prices(cfg)
    start = perf_counter()
    p = build_problem(cfg, offers, prices)
    built = perf_counter()
    runs = online(p, POLICY_SEED)
    a, runs["offline_economic"] = candidate(p, False, case, tables)
    b, runs["offline_energy"] = candidate(p, True, case, tables)
    ref = compare(a, b, runs)
    result = search(p)
    cost, gain = optima(ref, result)
    tables["bounds"].append({"case": case, **bounds_row(p, b, ref, result)})
    tables["day_timing"].append({
        "case": case, "problem_ms": (built - start) * 1000,
        "search_ms": (result.search_seconds * 1000
                      if result.status != Status.UNSUPPORTED else None),
    })
    if result.status == Status.OPTIMAL:
        runs["exact_economic"] = replay(p, result.economic.ids)
        runs["exact_energy"] = replay(p, result.energy.ids)
    for name, day in runs.items():
        actual, delivery = evaluate(p, day)
        _, individual = individual_bounds(day, offers)
        reconcile(individual, p.demand - p.individual_limit)
        if ((cost is not None and actual < cost)
                or (gain is not None and delivery > gain)):
            raise ArithmeticError("Executed schedule beats certified optimum")
        label = {"case": case, "name": name}
        row = {
            **label, "scenario_seed": SCENARIO_SEED,
            "policy_seed": POLICY_SEED if name == "RandomPolicy" else None,
            **summarize(day), "invalid_actions": sum(
                not r.before.action_mask[r.action_index] for r in day.intervals
            ),
            "objective_cu": float(actual), "objective_fraction": actual,
            "delivery_fraction": delivery,
        }
        if name.endswith("Policy"):
            low, high = ref.regret(actual)
            row.update({
                "regret_lower_cu": float(low), "regret_upper_cu": float(high),
                "regret_exact_cu": float(actual - cost)
                if cost is not None else None,
            })
            tables["online"].append(row)
        else:
            exact = name.startswith("exact")
            row["status"] = ("proven discrete" if exact
                             else "feasible candidate")
            tables["offline"].append(row)
            objective = name.split("_")[1]
            kind = "exact" if exact else "candidate"
            export(day, output / case / name, model=model,
                   policy_name=f"Privileged offline {objective} {kind}")
        for interval in day.intervals:
            tables["schedules"].append({
                **label, "step": interval.before.step,
                "action_id": interval.action_index,
                "requested_kw": json.dumps(interval.action_kw),
            })
    print(case, result.status, "J lower/incumbent", float(ref.lower),
          float(ref.cost), "kWh incumbent/upper", float(ref.delivery),
          float(ref.upper))


def generate(output: Path) -> None:
    """Write only into a new destination. Any verification error aborts."""
    output.mkdir(parents=True, exist_ok=False)
    tables = {key: [] for key in (
        "bounds", "offline", "online", "schedules", "relaxed_allocations",
        "solver", "reference_cases", "flow_timing", "day_timing",
        "exact_timing",
    )}
    reference_cases(tables)
    for n, multiplier in CASES:
        development(output, n, multiplier, tables)
    for key, rows in tables.items():
        write_rows(output / f"{key}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args().output)
