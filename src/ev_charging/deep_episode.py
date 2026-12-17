"""Public-observation deep training episodes and audited station metrics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import isclose
from time import perf_counter

from ev_charging.agents.dqn import DQN, Update
from ev_charging.agents.features import StationFeatureEncoder
from ev_charging.agents.replay import build
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv, StationStepInfo
from ev_charging.environment.tariffs import generate_prices
from ev_charging.evaluation.frozen import Episode, episode_record
from ev_charging.recording import Interval, Recording
from ev_charging.scenarios import DEVELOPMENT

# Positive allow-list. Even a caller supplying a wrong role cannot request
# historical evaluation or reserved IDs.
POOLS = {"development": DEVELOPMENT, "training": range(60000, 70000),
         "validation": range(70000, 80000)}


def station(chargers: int, seed: int, role: str) -> ChargingStationEnv:
    """Authorize the scenario before constructing any exogenous data."""
    if type(seed) is not int or role not in POOLS or seed not in POOLS[role]:
        raise ValueError("Scenario outside authorized role")
    cfg = replace(SimulationConfig.for_station(chargers), random_seed=seed)
    return ChargingStationEnv(cfg, ArrivalModel().generate(cfg),
                              generate_prices(cfg))


def reconcile(info: StationStepInfo, reward: float, cfg: SimulationConfig) -> None:
    """Check raw interval identities independently of daily aggregation."""
    grid = info.grid_energy_kwh
    cost = grid * info.price_per_kwh
    penalty = cfg.shortage_penalty * info.departure_shortage_kwh
    for a, b in ((cost, info.electricity_cost), (penalty, info.shortage_penalty),
                 (grid * cfg.charging_efficiency, info.battery_gain_kwh),
                 (grid, info.loss_kwh + info.battery_gain_kwh),
                 (reward, -cost - penalty)):
        if not isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
            raise ArithmeticError("Interval accounting disagreement")


@dataclass(frozen=True, slots=True)
class TrainingDay:
    """Measured episode and scientific diagnostics kept apart from inference."""

    episode: Episode
    updates: tuple[Update, ...]
    initial_epsilon: float
    final_epsilon: float
    near_ties: int
    seconds: dict[str, float]


def train_day(agent: DQN, seed: int, role: str = "training") -> TrainingDay:
    """Run one day, keeping the learner and all its RNG streams alive."""
    if role not in ("training", "development"):
        raise ValueError("Training cannot consume validation scenarios")
    start = perf_counter()
    env = station(agent.config.chargers, seed, role)
    obs = env.reset()
    elapsed = Counter(simulator=perf_counter() - start)
    now = perf_counter()
    encoder = StationFeatureEncoder(env.public_info)
    state = encoder.encode(obs)
    elapsed["encoding"] += perf_counter() - now
    initial, near = agent.epsilon, agent.near_ties
    prior = agent.seconds.copy()
    trace, updates = [], []
    while not env.terminated:
        now = perf_counter()
        epsilon = agent.epsilon
        action = agent.select(state, obs.action_mask)
        elapsed["selection"] += perf_counter() - now
        now = perf_counter()
        after, reward, done, info = env.step_index(action)
        elapsed["simulator"] += perf_counter() - now
        now = perf_counter()
        successor = encoder.encode(after)
        elapsed["encoding"] += perf_counter() - now
        now = perf_counter()
        reconcile(info, reward, env.config)
        transition = build(state, obs.action_mask, action, reward, successor,
                           after.action_mask, done)
        elapsed["transition_checks"] += perf_counter() - now
        update = agent.observe(transition)
        now = perf_counter()
        if update is not None:
            updates.append(update)
        trace.append(Interval(obs, action, env.action_from_index(action),
                              info, reward, env.metrics))
        elapsed["logging"] += perf_counter() - now
        state, obs = successor, after
    now = perf_counter()
    recording = Recording(env.config, tuple(trace), env.session_results)
    elapsed.update(agent.seconds - prior)
    episode = episode_record(recording, 0.0, elapsed["selection"], {})
    if episode.metrics["capacity_violations"]:
        raise ArithmeticError("Capacity violation")
    elapsed["logging"] += perf_counter() - now
    episode = replace(episode, runtime_seconds=perf_counter() - start)
    return TrainingDay(episode, tuple(updates), initial, epsilon,
                       agent.near_ties - near, dict(elapsed))
