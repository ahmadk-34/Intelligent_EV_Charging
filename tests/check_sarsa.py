"""Audit sampled SARSA targets, pending commands and continuous seed replay."""

from math import isclose
from random import Random
from unittest.mock import patch

from check_q_learning import station, verify_day
from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.q_learning import QUpdate
from ev_charging.agents.sarsa import SARSA
from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.recording import Interval, Recording, run_episode


UPDATE_SEEDS = (100, 101, 102, 100, 100, 100, 100, 100)
EVALUATION_SEED = 103
RATE = 0.2
EPSILON = 0.3
POLICY_SEED = 7
Sample = tuple[int | None, QUpdate]


def run_day(
    env: ChargingStationEnv, learner: SARSA, behavior: EpsilonGreedyPolicy,
) -> tuple[Recording, list[Sample]]:
    """Execute each pending action once and keep its predecessor's sample."""
    rows = []
    samples = []
    before = env.reset()
    action = behavior.select_action(before, env.public_info)
    while True:
        after, reward, done, info = env.step_index(action)
        pending = None if done else behavior.select_action(
            after, env.public_info,
        )
        update = learner.update(before, action, reward, after, done, pending)
        state = learner.table.encoder.encode(before)
        if state is None or (
            learner.table.get(state, action) != update.new_value
        ):
            raise AssertionError("Current pair was not updated")
        samples.append((pending, update))
        rows.append(Interval(before, action, env.action_from_index(action),
                             info, reward, env.metrics))
        if done:
            break
        if pending is None:
            raise AssertionError("Missing successor action")
        before, action = after, pending

    day = Recording(env.config, tuple(rows), env.session_results)
    verify_day(day)
    return day, samples


def reference_choice(
    rng: Random, values: dict[int, float],
) -> int:
    """Reproduce one policy draw from independent legal row estimates."""
    candidates = tuple(values)
    if len(candidates) == 1:
        return candidates[0]
    if rng.random() >= EPSILON:
        best = max(values.values())
        candidates = tuple(j for j in candidates if values[j] == best)
    return rng.choice(candidates)


def audit() -> tuple[list[Recording], list[Sample]]:
    """Replay each day with a separate table and a continuous reference RNG."""
    environments = [station(seed) for seed in UPDATE_SEEDS]
    encoder = TabularEncoder(environments[0].public_info)
    table = SparseQTable(encoder)
    gamma = environments[0].config.discount_factor
    learner = SARSA(table, learning_rate=RATE, discount_factor=gamma)
    behavior = EpsilonGreedyPolicy(table, epsilon=EPSILON, seed=POLICY_SEED)
    rng = Random(POLICY_SEED)
    reference: dict[tuple[TabularState, int], float] = {}
    recordings = []
    samples = []
    carried = nonzero = 0
    for env in environments:
        day, trace = run_day(env, learner, behavior)
        recordings.append(day)
        samples.extend(trace)
        rows = day.intervals
        for t, (row, sample) in enumerate(zip(rows, trace, strict=True)):
            pending, result = sample
            state = encoder.encode(row.before)
            if state is None:
                raise AssertionError("Expected a live state")
            # The first action is sampled at reset. Later ones are checked
            # against the pre-write reference table on the preceding step.
            if t == 0:
                initial = {j: reference.get((state, j), 0.0)
                           for j in encoder.feasible_ids(row.before)}
                if reference_choice(rng, initial) != row.action_index:
                    raise AssertionError("Initial selection mismatch")
            pair = state, row.action_index
            old = reference.get(pair, 0.0)
            target = row.reward
            if t + 1 < len(rows):
                following = rows[t + 1]
                successor = encoder.encode(following.before)
                if successor is None or pending != following.action_index:
                    raise AssertionError("Pending command was not executed")
                legal = {
                    j: reference.get((successor, j), 0.0)
                    for j, ok in enumerate(following.before.action_mask) if ok
                }
                if reference_choice(rng, legal) != pending:
                    raise AssertionError("Successor selection mismatch")
                target += gamma * legal[pending]
                carried += 1
                nonzero += legal[pending] != 0
            elif pending is not None or result.target != row.reward:
                raise AssertionError("Terminal action or continuation")

            expected = (1 - RATE) * old + RATE * target
            wanted = (old, target, target - old, expected)
            actual = (result.previous_value, result.target, result.td_error,
                      result.new_value)
            for a, b in zip(actual, wanted, strict=True):
                if not isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
                    raise AssertionError((t, a, b))
            reference[pair] = expected

    changed = sum(u.previous_value != u.new_value for _, u in samples)
    if not nonzero or not changed or table.pair_count != len(reference):
        raise AssertionError("Insufficient coverage or unexpected allocation")
    frozen = {pair: table.get(*pair) for pair in reference}
    counts = table.state_count, table.pair_count
    greedy = EpsilonGreedyPolicy(table, epsilon=0, seed=23)
    with patch.object(table, "set", wraps=table.set) as write:
        evaluation = run_episode(
            station(EVALUATION_SEED), greedy.select_action,
        )
        write.assert_not_called()
    verify_day(evaluation)
    if counts != (table.state_count, table.pair_count) or any(
        table.get(*pair) != value for pair, value in frozen.items()
    ):
        raise AssertionError("Evaluation changed the table")
    print(f"{len(samples)} updates, {changed} changed, {carried} carried, "
          f"{nonzero} nonzero continuations, {len(recordings)} terminals, "
          f"{counts[0]} states, {counts[1]} pairs. Frozen evaluation passed.")
    return [*recordings, evaluation], samples


if __name__ == "__main__":
    if audit() != audit():
        raise AssertionError("Recordings, pending IDs or updates differ")
    print("All recordings, pending IDs and updates matched.")
