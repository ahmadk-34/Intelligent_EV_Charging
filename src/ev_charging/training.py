"""Reproducible one-point tabular training with optional frozen reviews."""

from dataclasses import dataclass
from math import fsum
from time import perf_counter
from typing import Literal

from ev_charging.agents.action_values import (
    EpsilonGreedyPolicy, SparseQTable, _finite,
)
from ev_charging.agents.model import Algorithm, Pair, TabularModel
from ev_charging.agents.q_learning import QLearning
from ev_charging.agents.sarsa import SARSA
from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.environment.station import (
    ChargingStationEnv, StationObservation,
)
from ev_charging.evaluation.frozen import (
    Episode, check_compatibility, episode_record, evaluate_frozen,
)
from ev_charging.recording import Interval, Recording
from ev_charging.scenarios import Scenarios


@dataclass(frozen=True, slots=True)
class Exploration:
    """Episode-level epsilon, with a floor and optional geometric retention."""

    kind: Literal["constant", "linear", "exponential"]
    start: float
    floor: float = 0.0
    retention: float | None = None

    def __post_init__(self) -> None:
        """Reject growing schedules and ambiguous unused parameters."""
        if self.kind not in ("constant", "linear", "exponential"):
            raise ValueError("Unknown epsilon schedule")
        if not 0 <= _finite(self.floor) <= _finite(self.start) <= 1:
            raise ValueError("Require 0 <= floor <= start <= 1")
        if self.kind == "exponential":
            if self.retention is None or not 0 < _finite(self.retention) < 1:
                raise ValueError("Exponential retention must be in (0, 1)")
        elif self.retention is not None:
            raise ValueError("Only exponential decay uses retention")

    def at(self, index: int, budget: int) -> float:
        """Return epsilon for a zero-based episode within the budget."""
        if type(index) is not int or type(budget) is not int or not (
            0 <= index < budget
        ):
            raise ValueError("Episode outside budget")
        if index == 0 or self.kind == "constant":
            return self.start
        if self.kind == "linear":
            if index == budget - 1:
                return self.floor
            fraction = index / (budget - 1)
            value = self.start - (self.start - self.floor) * fraction
        else:
            assert self.retention is not None
            value = self.start * self.retention**index
        return max(self.floor, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingConfig:
    """The ordered training seed sequence defines the exact episode budget."""

    algorithm: Algorithm
    days: Scenarios
    learning_rate: float
    discount_factor: float
    exploration: Exploration
    policy_seed: int
    evaluation_seed: int
    initial_value: float = 0.0
    evaluation: Scenarios | None = None
    evaluate_every: int | None = None

    def __post_init__(self) -> None:
        """Check numerical settings and isolate scenario and policy roles."""
        if self.algorithm not in ("q_learning", "sarsa"):
            raise ValueError("Unknown algorithm")
        if not isinstance(self.days, Scenarios) or self.days.role not in (
            "development", "training",
        ):
            raise ValueError("Expected development or training days")
        if not isinstance(self.exploration, Exploration):
            raise ValueError("Expected an exploration schedule")
        _finite(self.initial_value)
        if not 0 < _finite(self.learning_rate) <= 1:
            raise ValueError("Learning rate must be in (0, 1]")
        if _finite(self.discount_factor) != self.days.config.discount_factor:
            raise ValueError("Learning and station discounts differ")
        if self.evaluate_every is not None and (
            type(self.evaluate_every) is not int or self.evaluate_every < 1
            or self.evaluation is None
        ):
            raise ValueError("Supply evaluation days and a positive cadence")
        used = set(self.days.seeds)
        if self.evaluation is not None:
            role = ("development" if self.days.role == "development"
                    else "validation")
            if not isinstance(self.evaluation, Scenarios) or (
                self.evaluation.role != role
                or self.evaluation.partitions != self.days.partitions
                or used.intersection(self.evaluation.seeds)
            ):
                raise ValueError("Overlapping or incompatible evaluation days")
            used.update(self.evaluation.seeds)
        for seed in (self.policy_seed, self.evaluation_seed):
            if type(seed) is not int or seed < 0 or seed in used:
                raise ValueError("Require distinct nonnegative policy seeds")
            used.add(seed)


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """A fresh learned policy, training history and separate frozen batches."""

    config: TrainingConfig
    model: TabularModel
    history: tuple[Episode, ...]
    evaluations: dict[int, tuple[Episode, ...]]
    training_seconds: float


def _learn_day(
    env: ChargingStationEnv, learner: QLearning | SARSA,
    behavior: EpsilonGreedyPolicy, model: TabularModel,
    states: set[TabularState], epsilon: float,
) -> Episode:
    """Update once per decision and carry each pre-write SARSA selection."""
    errors = []
    pairs: set[Pair] = set()
    rows = []
    selection = 0.0

    def select(obs: StationObservation) -> int:
        """Time only the public policy decision."""
        nonlocal selection
        start = perf_counter()
        action = behavior.select_action(obs, env.public_info)
        selection += perf_counter() - start
        return action

    start = perf_counter()
    before = env.reset()
    action = select(before)
    while True:
        state = model.table.encoder.encode(before)
        if state is None or not before.action_mask[action]:
            raise AssertionError("Invalid training decision")
        after, reward, done, info = env.step_index(action)
        transition = before, action, reward, after, done
        if isinstance(learner, SARSA):
            pending = None if done else select(after)
            update = learner.update(*transition, pending)
        else:
            update = learner.update(*transition)
            pending = None if done else select(after)
        errors.append(abs(update.td_error))
        states.add(state)
        pairs.add((state, action))
        model.visits[state, action] += 1
        rows.append(Interval(before, action, env.action_from_index(action),
                             info, reward, env.metrics))
        if done:
            break
        if pending is None:
            raise AssertionError("Missing next decision")
        before, action = after, pending

    elapsed = perf_counter() - start
    if len(errors) != env.config.intervals_per_episode:
        raise AssertionError("Update count differs from horizon")
    day = Recording(env.config, tuple(rows), env.session_results)
    return episode_record(day, elapsed, selection, {
        "epsilon": epsilon, "updates": len(errors),
        "mean_abs_td": fsum(errors) / len(errors), "max_abs_td": max(errors),
        "updated_pairs": len(pairs), "visited_states": len(states),
        "visited_pairs": len(model.visits),
        "stored_states": model.table.state_count,
        "stored_pairs": model.table.pair_count,
    })


def train(
    config: TrainingConfig, *, encoder: TabularEncoder | None = None,
) -> TrainingRun:
    """Learn from scratch. Optional probes never use the training RNG."""
    start = perf_counter()
    if encoder is None:
        encoder = TabularEncoder(config.days.public_info)
    table = SparseQTable(encoder, initial_value=config.initial_value)
    model = TabularModel(config.algorithm, config.discount_factor, table)
    check_compatibility(model, config.days)
    if config.evaluation is not None:
        check_compatibility(model, config.evaluation)
    algorithm = QLearning if config.algorithm == "q_learning" else SARSA
    learner = algorithm(table, learning_rate=config.learning_rate,
                        discount_factor=config.discount_factor)
    behavior = EpsilonGreedyPolicy(
        table, epsilon=config.exploration.start, seed=config.policy_seed,
    )
    states: set[TabularState] = set()
    history = []
    evaluations = {}
    evaluation_time = 0.0
    budget = len(config.days.seeds)
    cadence = config.evaluate_every or budget
    for k, env in enumerate(config.days):
        epsilon = config.exploration.at(k, budget)
        behavior.set_epsilon(epsilon)
        history.append(_learn_day(env, learner, behavior, model, states,
                                  epsilon))
        completed = k + 1
        if config.evaluation is not None and (
            completed % cadence == 0 or completed == budget
        ):
            probe = perf_counter()
            evaluations[completed] = evaluate_frozen(
                model, config.evaluation, seed=config.evaluation_seed,
            )
            evaluation_time += perf_counter() - probe

    elapsed = perf_counter() - start - evaluation_time
    expected = budget * config.days.config.intervals_per_episode
    if model.visits.total() != expected:
        raise AssertionError("Incomplete training visit ledger")
    return TrainingRun(config, model, tuple(history), evaluations, elapsed)
