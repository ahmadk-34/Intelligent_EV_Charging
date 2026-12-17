"""Matched public-only evaluation, including shifted arrival rates."""

from dataclasses import asdict, replace
from hashlib import sha256
from random import Random
from time import monotonic
from typing import Callable

from ev_charging.agents.dqn import features_tensor, torch
from ev_charging.agents.features import StationFeatureEncoder, vehicle_limits
from ev_charging.config import SimulationConfig
from ev_charging.deep_episode import reconcile
from ev_charging.deep_training import canonical
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.evaluation.deep_frozen import FrozenPolicy
from ev_charging.evaluation.frozen import episode_record
from ev_charging.policies import (
    EDFPolicy, FCFSPolicy, ImmediateChargingPolicy, LSTPolicy,
    PriceAwarePolicy, RandomPolicy,
)
from ev_charging.provenance import phase5_seeds
from ev_charging.recording import run_episode
from experiments.balanced_plan import LOADS, VALID

BASE = {"Immediate": ImmediateChargingPolicy, "FCFS": FCFSPolicy,
        "EDF": EDFPolicy, "LST": LSTPolicy, "Price-Aware": PriceAwarePolicy}


def inputs(n: int, seed: int, load: str, *, development: bool = False) -> tuple:
    """Check membership before generating offers. Only intensity varies."""
    rate, group = LOADS[load]
    allowed = (seed in range(10000) if development else
               seed in group or (load == "nominal" and any(seed in g for g in VALID)))
    if type(seed) is not int or not allowed:
        raise ValueError("Unassigned evaluation day")
    cfg = replace(SimulationConfig.for_station(n), random_seed=seed)
    offers = ArrivalModel(demand_multiplier=rate).generate(cfg)
    return cfg, offers, generate_prices(cfg)


def day(n: int, seed: int, load: str, policy, stream: int,
        development: bool = False) -> tuple[dict, float]:
    """Keep private offer hashes and physical audits outside action choice."""
    cfg, offers, prices = inputs(n, seed, load, development=development)
    identity = canonical([asdict(cfg), [asdict(v) for v in offers], prices])
    env = ChargingStationEnv(cfg, offers, prices)
    rng = Random(f"ev-eval-v1/{stream}/validation/{seed}")
    if isinstance(policy, str):
        obj = (RandomPolicy(rng.getrandbits(64)) if policy == "Random"
               else BASE[policy]())
        obj.reset()
    else:
        encoder = StationFeatureEncoder(env.public_info)
    duration = 0.0
    ties = near = 0

    def choose(obs, info) -> int:
        nonlocal duration, ties, near
        start = monotonic()
        if isinstance(policy, str):
            action = obj.select_action(obs, info)
        else:
            choice = policy.select(features_tensor(encoder.encode(obs)),
                                   torch.tensor(obs.action_mask), rng)
            action = choice.action
            ties += len(choice.maximizers) > 1
            near += bool(choice.near_ties)
        duration += monotonic()-start
        return action

    with torch.no_grad():
        trace = run_episode(env, choose)
    record = episode_record(trace, 0, 0, {})
    if record.metrics["capacity_violations"]:
        raise ArithmeticError("Grid violation")
    contention = opportunities = 0
    for row in trace.intervals:
        reconcile(row.info, row.reward, cfg)
        caps = vehicle_limits(row.before, env.public_info)
        kw = sum(max(p for p in cfg.power_levels_kw if p <= cap) for cap in caps)
        contention += kw > cfg.grid_capacity_kw
        opportunities += len(row.before.feasible_actions) > 1
    active = sum(i != 0 for i in record.actions)
    result = dict(**record.metrics, seed=seed, actions=list(record.actions),
                  inputs=sha256(identity.encode()).hexdigest(), ties=ties, near=near,
                  contention=contention/96, opportunities=opportunities,
                  active=active, utilization=active/opportunities if opportunities else None,
                  grid_use=record.metrics["grid_energy_kwh"]/(24*cfg.grid_capacity_kw))
    if seed == LOADS[load][1].start:
        result["profile"] = [[r.info.average_kw, r.info.price_per_kwh,
                              r.info.departure_shortage_kwh] for r in trace.intervals]
    return result, duration


def panel(n: int, seeds: range, load: str, policy: FrozenPolicy | str,
          j: int, check: Callable, development: bool = False) -> tuple[list, float]:
    """Restore a detached model once, then check it after the last day."""
    frozen = isinstance(policy, FrozenPolicy)
    model = policy.restore() if frozen else policy
    stream = (policy.evaluation_seed if frozen
              else phase5_seeds(5708, 200+j)["evaluation"])
    rows, seconds = [], 0.0
    for seed in seeds:
        check()
        row, elapsed = day(n, seed, load, model, stream, development)
        rows.append(row)
        seconds += elapsed
    if frozen and (model.to_json() != policy.text or
                   any(p.requires_grad or p.grad is not None for p in model.parameters())):
        raise ArithmeticError("Frozen model mutation")
    return rows, seconds
