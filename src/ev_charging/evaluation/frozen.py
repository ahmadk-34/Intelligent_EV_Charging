"""Matched day metrics and read-only greedy evaluation of tabular policies."""

from dataclasses import dataclass, field
from math import fsum
from time import perf_counter

from ev_charging.agents.action_values import EpsilonGreedyPolicy
from ev_charging.agents.model import TabularModel
from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies.base import SchedulingPolicy
from ev_charging.recording import (
    Recording, Summary, checks, run_episode, summarize,
)
from ev_charging.scenarios import Scenarios


@dataclass(frozen=True, slots=True)
class Episode:
    """One scientific record. Exclude measured timings from replay equality."""

    seed: int
    actions: tuple[int, ...]
    metrics: Summary
    runtime_seconds: float = field(compare=False)
    selection_seconds: float = field(compare=False)


def episode_record(
    day: Recording, runtime: float, selection: float, diagnostics: Summary,
) -> Episode:
    """Apply the same physical audits and Phase 3 definitions to every day."""
    rows = day.intervals
    failures = [name for name, ok in checks(day).items() if not ok]
    if len(rows) != day.config.intervals_per_episode or failures:
        raise AssertionError(f"Incomplete or inconsistent day: {failures}")
    if any(not row.before.action_mask[row.action_index] for row in rows):
        raise AssertionError("Illegal recorded command")
    gamma = day.config.discount_factor
    metrics = summarize(day)
    metrics.update(
        transitions=len(rows),
        discounted_return=fsum(gamma**t * row.reward
                               for t, row in enumerate(rows)),
        all_offer_unmet_kwh=(day.metrics.unmet_kwh
                             + day.metrics.rejected_requested_kwh),
    )
    metrics.update(diagnostics)
    return Episode(day.config.random_seed, tuple(r.action_index for r in rows),
                   metrics, runtime, selection)


def check_compatibility(model: TabularModel, days: Scenarios) -> None:
    """Require identical public dynamics, catalogue, tariff and discount."""
    if model.table.encoder.public_info != days.public_info:
        raise ValueError("Station differs from the learned policy")
    if model.discount_factor != days.config.discount_factor:
        raise ValueError("Learning and station discounts differ")


def _evaluate(
    days: Scenarios, policy: SchedulingPolicy, model: TabularModel | None,
) -> tuple[Episode, ...]:
    """Replay each day with a policy that receives only public inputs."""
    results = []
    seen_states = {s for s, _ in model.visits} if model else set()
    selection = 0.0

    def select(obs: StationObservation, info: PublicStationInfo) -> int:
        """Measure selection time separately from station transitions."""
        nonlocal selection
        start = perf_counter()
        action = policy.select_action(obs, info)
        selection += perf_counter() - start
        return action

    for env in days:
        if model is None:
            policy.reset()
        selection = 0.0
        start = perf_counter()
        day = run_episode(env, select)
        elapsed = perf_counter() - start
        diagnostics: Summary = {"updates": 0}
        if model is not None:
            unseen_states = unseen_pairs = 0
            for row in day.intervals:
                state = model.table.encoder.encode(row.before)
                unseen_states += state not in seen_states
                unseen_pairs += (state, row.action_index) not in model.visits
            diagnostics.update(
                epsilon=0.0, unseen_state_visits=unseen_states,
                unseen_pair_visits=unseen_pairs,
            )
        results.append(episode_record(day, elapsed, selection, diagnostics))
    return tuple(results)


def evaluate_frozen(
    model: TabularModel, days: Scenarios, *, seed: int,
) -> tuple[Episode, ...]:
    """Start an independent tie stream for a matched evaluation batch."""
    check_compatibility(model, days)
    if type(seed) is not int or seed < 0 or seed in days.seeds:
        raise ValueError("Use an independent evaluation seed")
    policy = EpsilonGreedyPolicy(model.table, epsilon=0, seed=seed)
    return _evaluate(days, policy, model)


def evaluate_baseline(
    policy: SchedulingPolicy, days: Scenarios,
) -> tuple[Episode, ...]:
    """Run a baseline with its usual per-day reset on identical scenarios."""
    return _evaluate(days, policy, None)
