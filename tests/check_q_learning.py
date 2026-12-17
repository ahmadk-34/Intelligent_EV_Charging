"""Audit a few development days and replay them without fitting a schedule."""

from math import isclose
from unittest.mock import patch

from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.q_learning import QLearning, QUpdate
from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.recording import Interval, Recording, checks, run_episode


UPDATE_SEEDS = (100, 101, 102, 100, 100, 100, 100, 100)
EVALUATION_SEED = 103
RATE = 0.2


def station(seed: int) -> ChargingStationEnv:
    """Build one standard synthetic development day outside the learner."""
    config = SimulationConfig(random_seed=seed)
    return ChargingStationEnv(
        config, ArrivalModel().generate(config), generate_prices(config),
    )


def verify_day(day: Recording) -> None:
    """Check complete coverage, legal commands and all station balances."""
    if len(day.intervals) != day.config.intervals_per_episode:
        raise AssertionError("Incomplete day")
    if any(not row.before.action_mask[row.action_index]
           for row in day.intervals):
        raise AssertionError("Infeasible action")
    failures = [name for name, passed in checks(day).items() if not passed]
    if failures:
        raise AssertionError(failures)


def audit() -> tuple[list[Recording], list[QUpdate]]:
    """Check one fixed sequence against a separate dictionary of estimates."""
    days = []
    updates = []
    reference: dict[tuple[TabularState, int], float] = {}
    nonzero_continuations = 0
    environments = [station(seed) for seed in UPDATE_SEEDS]
    encoder = TabularEncoder(environments[0].public_info)
    table = SparseQTable(encoder)
    gamma = environments[0].config.discount_factor
    learner = QLearning(table, learning_rate=RATE, discount_factor=gamma)
    # Only a fresh audit restarts this stream. It continues across days.
    behavior = EpsilonGreedyPolicy(table, epsilon=0.3, seed=7)
    for env in environments:
        rows = []
        while not env.terminated:
            before = env.observation
            state = encoder.encode(before)
            action = behavior.select_action(before, env.public_info)
            if state is None or not before.action_mask[action]:
                raise AssertionError("Invalid live decision")
            after, reward, done, info = env.step_index(action)
            rows.append(Interval(before, action, env.action_from_index(action),
                                 info, reward, env.metrics))

            # Enumerate the actual successor mask without table.max_value.
            old = reference.get((state, action), 0.0)
            target = reward
            if not done:
                successor = encoder.encode(after)
                if successor is None:
                    raise AssertionError("Missing live successor")
                target += gamma * max(
                    reference.get((successor, j), 0.0)
                    for j, valid in enumerate(after.action_mask) if valid
                )
                nonzero_continuations += target != reward
            expected = (1 - RATE) * old + RATE * target
            result = learner.update(before, action, reward, after, done)
            actuals = (result.previous_value, result.target, result.td_error,
                       result.new_value, table.get(state, action))
            expected_values = (old, target, target - old, expected, expected)
            for actual, wanted in zip(actuals, expected_values, strict=True):
                if not isclose(actual, wanted, rel_tol=1e-12, abs_tol=1e-12):
                    raise AssertionError((before.step, actual, wanted))
            if done and result.target != reward:
                raise AssertionError("Terminal continuation")
            reference[state, action] = expected
            updates.append(result)

        day = Recording(env.config, tuple(rows), env.session_results)
        verify_day(day)
        days.append(day)

    changed = sum(r.previous_value != r.new_value for r in updates)
    if not nonzero_continuations:
        raise AssertionError("No nonzero continuation tested")
    if not changed or table.pair_count != len(reference):
        raise AssertionError("Missing learning or unexpected allocation")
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
    print(f"Days {UPDATE_SEEDS}, {len(updates)} updates, {changed} changed, "
          f"{nonzero_continuations} nonzero continuations, "
          f"{len(days)} terminal targets, {counts[0]} states, "
          f"{counts[1]} pairs. Frozen day {EVALUATION_SEED} passed.")
    return [*days, evaluation], updates


if __name__ == "__main__":
    if audit() != audit():
        raise AssertionError("Seeded recordings or updates differ")
    print("Both runs matched on all recordings and updates.")
