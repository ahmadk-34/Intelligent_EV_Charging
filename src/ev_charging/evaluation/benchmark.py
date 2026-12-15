"""Replay matched public policies and compute privileged references."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import product
from math import fsum, isfinite
from pathlib import Path
from random import Random
from time import perf_counter

from ev_charging.config import SimulationConfig
from ev_charging.demonstrate import export
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    ChargingStationEnv, PublicStationInfo, StationObservation,
)
from ev_charging.environment.tariffs import generate_prices
from ev_charging.optimization.bounds import Incumbents, compare
from ev_charging.optimization.exact import Status, search
from ev_charging.optimization.flow import certify
from ev_charging.optimization.problem import Problem, build_problem, reconcile
from ev_charging.optimization.relaxation import network, relax
from ev_charging.optimization.schedule import evaluate, project, replay
from ev_charging.policies import (
    EDFPolicy, FCFSPolicy, ImmediateChargingPolicy, LSTPolicy,
    PriceAwarePolicy, RandomPolicy, SchedulingPolicy,
)
from ev_charging.recording import Recording, run_episode, summarize


Row = dict[str, object]
Tables = dict[str, list[Row]]
POLICIES: dict[str, Callable[[], SchedulingPolicy]] = {
    cls.__name__: cls for cls in (
        ImmediateChargingPolicy, FCFSPolicy, EDFPolicy, LSTPolicy,
        PriceAwarePolicy,
    )
}
RANDOM = "RandomPolicy"
OBJECTIVES = ("economic", "energy")
CERTIFIED = ("equality", "exact_search")


@dataclass(frozen=True)
class Design:
    """Immutable matrix and predeclared independent random streams."""

    version: str
    chargers: tuple[int, ...]
    multipliers: tuple[float, ...]
    scenario_seeds: tuple[int, ...]
    policies: tuple[str, ...]
    random_repetitions: int
    policy_stream_seed: int
    bootstrap_seed: int
    resamples: int
    exact_chargers: tuple[int, ...]
    exact_seeds: tuple[int, ...]
    max_states: int
    max_transitions: int
    representatives: tuple[str, ...]

    @classmethod
    def load(cls, path: Path) -> "Design":
        """Convert JSON arrays to tuples before validation."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: tuple(v) if isinstance(v, list) else v
                      for k, v in raw.items()})

    def __post_init__(self) -> None:
        fields = (self.chargers, self.multipliers, self.scenario_seeds,
                  self.policies)
        if any(not x or len(set(x)) != len(x) for x in fields):
            raise ValueError("Empty or repeated matrix dimension")
        if (any(type(n) is not int or n not in (1, 2, 3, 6)
                for n in self.chargers)
                or any(type(x) not in (int, float) or not isfinite(x) or x < 0
                       for x in self.multipliers)
                or any(type(x) is not int for x in (
                    *self.scenario_seeds, self.bootstrap_seed,
                    self.policy_stream_seed, *self.exact_seeds))
                or any(type(x) is not int or x < 1 for x in (
                    self.resamples, self.max_states, self.max_transitions,
                    self.random_repetitions))
                or set(self.policies) - {RANDOM, *POLICIES}
                or len(self.policies) < 2
                or self.policy_stream_seed == self.bootstrap_seed
                or set(self.exact_chargers) - {1, 2, 3}):
            raise ValueError("Invalid benchmark controls")
        if set(self.representatives) - {r["scenario"] for r in manifest(self)}:
            raise ValueError("Representative outside matrix")


def manifest(design: Design) -> list[Row]:
    """Assign a unique stream seed to each stochastic repetition."""
    cases = list(product(design.chargers, design.multipliers,
                         design.scenario_seeds))
    repetitions = design.random_repetitions if RANDOM in design.policies else 0
    seeds = Random(design.policy_stream_seed).sample(
        range(100_000_000, 1_000_000_000), len(cases) * repetitions,
    )
    rows = []
    for i, (n, m, seed) in enumerate(cases):
        family = f"{n}x{m:g}"
        rows.append({
            "family": family, "scenario": f"{family}-{seed}", "chargers": n,
            "multiplier": m, "scenario_seed": seed,
            "random_seeds": seeds[i * repetitions:(i + 1) * repetitions],
        })
    if len({r["scenario"] for r in rows}) != len(rows):
        raise ValueError("Ambiguous scenario identifiers")
    return rows


class TimedStation(ChargingStationEnv):
    """Time unchanged public reset and transition calls inside run_episode."""

    simulation_s = 0.0

    def reset(self) -> StationObservation:
        start = perf_counter()
        state = super().reset()
        self.simulation_s += perf_counter() - start
        return state

    def step_index(self, index: int) -> tuple:
        start = perf_counter()
        result = super().step_index(index)
        self.simulation_s += perf_counter() - start
        return result


def execute(
    env: TimedStation, policy: SchedulingPolicy,
) -> tuple[Recording, Row]:
    """Separate selection, indexed simulation and recorder overhead."""
    selection = 0.0
    env.simulation_s = 0.0
    policy.reset()

    def select(state: StationObservation, public: PublicStationInfo) -> int:
        nonlocal selection
        start = perf_counter()
        index = policy.select_action(state, public)
        selection += perf_counter() - start
        return index

    start = perf_counter()
    day = run_episode(env, select)
    recording = perf_counter() - start - selection - env.simulation_s
    return day, {
        "selection_ms": selection * 1000,
        "selection_us_step": selection * 1e6 / len(day.intervals),
        "simulation_ms": env.simulation_s * 1000,
        "recording_ms": recording * 1000,
    }


def tariffs(day: Recording) -> list[Row]:
    """Partition actual interval meters by published price."""
    groups = {}
    for row in day.intervals:
        groups.setdefault(row.info.price_per_kwh, []).append(row.info)
    bands = []
    for price, meters in sorted(groups.items()):
        grid = fsum(r.grid_energy_kwh for r in meters)
        bill = fsum(r.electricity_cost for r in meters)
        reconcile(bill, grid * price)
        total = day.metrics.grid_energy_kwh
        bands.append({
            "price_cu_grid_kwh": price, "steps": len(meters),
            "grid_kwh": grid, "bill_cu": bill,
            "battery_kwh": fsum(r.battery_gain_kwh for r in meters),
            "grid_share": grid / total if total else None,
        })
    for key, value in (("grid_kwh", day.metrics.grid_energy_kwh),
                       ("bill_cu", day.metrics.electricity_cost),
                       ("battery_kwh", day.metrics.battery_gain_kwh)):
        reconcile(fsum(x[key] for x in bands), value)
    return bands


def references(
    design: Design, case: Row, problem: Problem,
    runs: dict[str, Recording], timing: list[Row],
) -> tuple[Incumbents, Row]:
    """Add legal projections and any verified exact paths to the comparison."""
    plans = []
    for j, objective in enumerate(OBJECTIVES):
        start = perf_counter()
        model = network(problem, energy_only=bool(j))
        built = perf_counter()
        plan = relax(model)
        solved = perf_counter()
        certify(model.graph, plan.flow)
        audited = perf_counter()
        ids = project(plan)
        projected = perf_counter()
        runs[objective] = replay(problem, ids)
        done = perf_counter()
        plans.append(plan)
        timing.append({
            **case, "stage": objective, "graph_ms": (built - start) * 1000,
            "flow_with_audit_ms": (solved - built) * 1000,
            "certification_ms": (audited - solved) * 1000,
            "projection_ms": (projected - audited) * 1000,
            "replay_ms": (done - projected) * 1000,
            "nodes": model.graph.size, "edges": len(model.graph.edges),
            "augmentations": plan.flow.augmentations,
            "reverse_steps": plan.flow.reversals,
        })
    a, b = plans
    ref = compare(a, b, runs)
    closed = [ref.cost == ref.lower, ref.delivery == ref.upper]
    eligible = (case["chargers"] in design.exact_chargers
                and case["scenario_seed"] in design.exact_seeds)
    status = "already_closed" if all(closed) else "outside_subset"
    method = "unresolved"
    states = transitions = 0
    reason = ""
    if eligible and not all(closed):
        start = perf_counter()
        result = search(problem, max_states=design.max_states,
                        max_transitions=design.max_transitions)
        status = result.status.value
        reason = result.reason
        states, transitions = result.states, result.transitions
        timing.append({**case, "stage": "discrete",
                       "search_ms": result.search_seconds * 1000,
                       "search_and_verify_ms": (perf_counter() - start) * 1000,
                       })
        if result.status == Status.OPTIMAL:
            method = "exact_search"
            runs["exact_economic"] = replay(problem, result.economic.ids)
            runs["exact_energy"] = replay(problem, result.energy.ids)
            ref = compare(a, b, runs)
            if (ref.cost != result.economic.cost
                    or ref.delivery != result.energy.delivery):
                raise ArithmeticError("Search and feasible values disagree")
        else:
            method = status
    data = {
        **case, "search_status": status, "states": states,
        "transitions": transitions, "reason": reason or None,
        "admitted_kwh": float(problem.demand),
        "individual_min_shortage_kwh": float(
            problem.demand - problem.individual_limit),
        "individual_upper_kwh": float(problem.individual_limit),
        "shared_min_shortage_kwh": float(problem.demand - ref.upper),
        "economic_lower_cu": float(ref.lower),
        "energy_upper_kwh": float(ref.upper),
        "lower_fraction": str(ref.lower), "upper_fraction": str(ref.upper),
    }
    for obj, equal, value, gap, source, unit in (
        ("economic", closed[0], ref.cost, ref.cost - ref.lower,
         ref.economic_source, "cu"),
        ("energy", closed[1], ref.delivery, ref.upper - ref.delivery,
         ref.energy_source, "kwh"),
    ):
        proof = "equality" if equal else method
        data.update({
            f"{obj}_status": proof, f"{obj}_source": source,
            f"{obj}_incumbent_{unit}": float(value),
            f"{obj}_incumbent_fraction": str(value),
            f"{obj}_gap_{unit}": float(gap),
            f"{obj}_optimum_{unit}": (
                float(value) if proof in CERTIFIED else None
            ),
        })
    return ref, data


def regret(
    ref: Incumbents, bounds: Row, cost: Fraction, energy: Fraction,
) -> Row:
    """Classify loss using exact arithmetic before display conversion."""
    row = {}
    for obj, diff, upper, unit in (
        ("economic", cost - ref.cost, cost - ref.lower, "cu"),
        ("energy", ref.delivery - energy, ref.upper - energy, "kwh"),
    ):
        if not 0 <= diff <= upper:
            raise ArithmeticError("Trace outside feasible comparison")
        known = bounds[obj + "_status"] in CERTIFIED
        row.update({
            f"{obj}_regret_lower_{unit}": float(diff),
            f"{obj}_regret_upper_{unit}": float(diff if known else upper),
            f"{obj}_regret_{unit}": float(diff) if known else None,
            f"{obj}_outcome": ("strict" if diff else
                               "match" if known else "unresolved"),
        })
    return row


def scenario(
    design: Design, spec: Row, tables: Tables, output: Path,
) -> None:
    """Generate once, replay fixed offers and retain every realized outcome."""
    case = {k: v for k, v in spec.items() if k != "random_seeds"}
    start = perf_counter()
    cfg = replace(SimulationConfig.for_station(case["chargers"]),
                  random_seed=case["scenario_seed"])
    model = ArrivalModel(demand_multiplier=case["multiplier"])
    prices = generate_prices(cfg)
    offers = model.generate(cfg)
    built = perf_counter()
    problem = build_problem(cfg, offers, prices)
    timing = tables["runtime"]
    timing.append({**case, "stage": "inputs",
                   "scenario_ms": (built - start) * 1000,
                   "problem_ms": (perf_counter() - built) * 1000})
    tables["scenario_manifest"].append({
        **spec, "grid_capacity_kw": cfg.grid_capacity_kw,
        "offers": len(offers), "empty_demand": not problem.demand,
        "sessions": [asdict(v) for v in problem.offers],
    })
    runs = {}
    labels = {}
    for name in design.policies:
        seeds = spec["random_seeds"] if name == RANDOM else [None]
        for rep, seed in enumerate(seeds, 1):
            key = f"{name}-{rep}"
            policy = (RandomPolicy(seed) if seed is not None
                      else POLICIES[name]())
            label = {**case, "policy": name, "repetition": rep,
                     "policy_seed": seed, "trace": key}
            env = TimedStation(cfg, offers, prices)
            try:
                day, elapsed = execute(env, policy)
                problem.verify(day)
            except Exception as error:
                raise RuntimeError(f"{label}: {error}") from error
            timing.append({**label, "stage": "online", **elapsed})
            labels[key] = label
            runs[key] = day
    ref, bounds = references(design, case, problem, runs, timing)
    tables["offline_bounds"].append(bounds)
    for key, day in runs.items():
        cost, energy = evaluate(problem, day)
        label = labels.get(key, {**case, "trace": key})
        bill = cost - Fraction(str(cfg.shortage_penalty)) * (
            problem.demand - energy
        )
        row = {
            **label, **summarize(day), "objective_cu": float(cost),
            "shortage_penalty_cu": fsum(
                r.info.shortage_penalty for r in day.intervals
            ),
            "invalid_actions": sum(not r.before.action_mask[r.action_index]
                                   for r in day.intervals),
            "cost_fraction": str(cost), "battery_fraction": str(energy),
            "bill_fraction": str(bill),
            "actions": [r.action_index for r in day.intervals],
        }
        if key in labels:
            bands = tariffs(day)
            for band in bands:
                tables["tariff_utilization"].append({**label, **band})
            for band_name, band in zip(("off_peak", "standard", "peak"),
                                       bands, strict=True):
                row[band_name + "_grid_kwh"] = band["grid_kwh"]
                row[band_name + "_bill_cu"] = band["bill_cu"]
                row[band_name + "_share"] = band["grid_share"]
            row.update(regret(ref, bounds, cost, energy))
            tables["episode_results"].append(row)
        else:
            tables["offline_schedules"].append(row)
        if (case["scenario"] in design.representatives
                and not key.startswith("exact_")
                and label.get("repetition", 1) == 1):
            start = perf_counter()
            export(day, output / case["scenario"] / key,
                   action_seed=label.get("policy_seed"), model=model,
                   policy_name=label.get(
                       "policy", f"Privileged offline {key} projection",
                   ))
            timing.append({**label, "stage": "daily_report",
                           "bundle_ms": (perf_counter() - start) * 1000})
