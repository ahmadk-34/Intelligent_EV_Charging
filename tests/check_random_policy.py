"""Describe a fixed mask and five development days without fitting a policy."""

import json
from collections import Counter
from dataclasses import replace
from math import fsum

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.policies import RandomPolicy
from ev_charging.recording import checks, run_episode, summarize
from test_station import offer, station
from test_station_days import CASES


def check_uniformity(draws: int = 60_000, seed: int = 314159) -> None:
    """Draw from Case B without stepping or resetting between selections."""
    env = station(2, offer("A"), offer("B"))
    state = env.observation
    legal = (0, 1, 2, 3, 4, 6)
    if state.action_mask != tuple(i in legal for i in range(9)):
        raise AssertionError("Unexpected two-charger mask")
    policy = RandomPolicy(seed)
    counts = Counter(policy.select_action(state, env.public_info)
                     for _ in range(draws))
    expected = draws / len(legal)
    print(f"Fixed observation, seed={seed}, draws={draws}")
    print("ID feasible count expected observed_p theoretical_p")
    for i, allowed in enumerate(state.action_mask):
        print(i, allowed, counts[i], expected if allowed else 0,
              counts[i] / draws, 1 / len(legal) if allowed else 0)
    invalid = sum(n for i, n in counts.items() if i not in legal)
    statistic = fsum((counts[i] - expected) ** 2 / expected for i in legal)
    print(f"Chi-square={statistic:.6f}, df={len(legal)-1}, invalid={invalid}")
    if invalid:
        raise AssertionError("Infeasible selection")


def demonstrate_days(scenario_seed: int = 42, policy_seed: int = 7) -> None:
    """Report actual recorder totals and audit each pre-action mask."""
    print(f"Scenario seed={scenario_seed}, policy seed={policy_seed}")
    for size, multiplier in CASES:
        config = replace(SimulationConfig.for_station(size),
                         random_seed=scenario_seed)
        model = ArrivalModel(demand_multiplier=multiplier)
        env = ChargingStationEnv(config, model.generate(config),
                                 generate_prices(config))
        policy = RandomPolicy(policy_seed)
        day = run_episode(env, policy.select_action)
        invalid = sum(not row.before.action_mask[row.action_index]
                      for row in day.intervals)
        print(json.dumps({"chargers": size, "multiplier": multiplier,
                          "invalid_actions": invalid, **summarize(day)},
                         allow_nan=False))
        failed = [key for key, ok in checks(day).items() if not ok]
        if invalid or failed:
            raise AssertionError(f"Invalid actions={invalid}, checks={failed}")


if __name__ == "__main__":
    check_uniformity()
    demonstrate_days()
