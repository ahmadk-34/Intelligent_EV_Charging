"""Time deterministic indexed simulator replay separately from verification."""

from random import Random
from time import perf_counter

from check_station_stress import SEEDS, SIZES, scenario
from ev_charging.environment.station import ChargingStationEnv


REPEATS = 3


def prepare(env: ChargingStationEnv, rng: Random) -> list[int]:
    """Warm up one day and record legal verification inputs outside timing."""
    state = env.reset()
    actions = []
    while not env.terminated:
        index = rng.choice([i for i, ok in enumerate(state.action_mask) if ok])
        actions.append(index)
        state, _, _, _ = env.step_index(index)
    return actions


def main() -> None:
    """Time reset and indexed replay for the default arrival multiplier."""
    for size in SIZES:
        elapsed = 0.0
        steps = 0
        for seed in SEEDS:
            env, _ = scenario(size, 1.0, seed)
            actions = prepare(env, Random(f"timing {size} {seed}"))
            start = perf_counter()
            for _ in range(REPEATS):
                env.reset()
                for index in actions:
                    env.step_index(index)
            elapsed += perf_counter() - start
            steps += len(actions) * REPEATS
        episodes = len(SEEDS) * REPEATS
        print(f"N={size} actions={len(env.action_space)} "
              f"episodes={episodes} steps={steps} seconds={elapsed:.6f} "
              f"us/step={1e6 * elapsed / steps:.3f} "
              f"ms/episode={1e3 * elapsed / episodes:.3f} "
              f"steps/sec={steps / elapsed:.1f}")


if __name__ == "__main__":
    main()
