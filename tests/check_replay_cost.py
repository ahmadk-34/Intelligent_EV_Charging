"""Step 5.3 diagnostic: replay memory and network throughput.

Development-only. Uses no scenario seeds at all and touches none of the
256 reserved Phase 6 IDs. Measured numbers are printed separately from
extrapolated training costs, which are arithmetic on those measurements
and not themselves observations.

    PYTHONPATH=src .venv/bin/python -B tests/check_replay_cost.py
"""

import sys
from random import Random
from time import perf_counter

from ev_charging.agents.network import for_station
from ev_charging.agents.replay import ActionMask, ReplayBuffer, build

SIZES = (1, 2, 3, 6)
DIMS = {1: 18, 2: 28, 3: 38, 6: 68}
ACTIONS = {n: 3 ** n for n in SIZES}
BATCHES = (1, 32, 64, 128)
HIDDEN = (128, 128)
# Phase 4 confirmation fits used 2,000 days of 96 decisions.
EPISODES, STEPS, FITS = 2_000, 96, 5


def deep_size(obj: object, seen: set[int] | None = None) -> int:
    """Recursive byte size, counting each referenced object once."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, (tuple, list, set)):
        total += sum(deep_size(item, seen) for item in obj)
    elif isinstance(obj, dict):
        total += sum(deep_size(k, seen) + deep_size(v, seen)
                     for k, v in obj.items())
    elif hasattr(obj, "__slots__"):
        for name in obj.__slots__:
            if hasattr(obj, name):
                total += deep_size(getattr(obj, name), seen)
    return total


def sample_transition(chargers: int):
    """One representative transition for the given station size."""
    width, count = DIMS[chargers], ACTIONS[chargers]
    rng = Random(chargers)
    state = tuple(rng.random() for _ in range(width))
    nxt = tuple(rng.random() for _ in range(width))
    mask = tuple(i % 3 != 2 for i in range(count))
    return build(state, mask, 0, -3.25, nxt, mask, False)


def memory_report() -> None:
    """Per-transition memory and whole-buffer projections."""
    print("=" * 72)
    print("MEASURED: replay memory per transition")
    print("=" * 72)
    print(f"{'N':>2} {'feats':>6} {'actions':>8} {'bitmask B':>10}"
          f" {'booltuple B':>12} {'saved':>7} {'transition B':>13}")
    rows = {}
    for n in SIZES:
        count = ACTIONS[n]
        packed = ActionMask.pack(tuple(i % 3 != 2 for i in range(count)))
        booled = packed.unpack()
        a, b = deep_size(packed), deep_size(booled)
        transition = deep_size(sample_transition(n))
        rows[n] = transition
        print(f"{n:>2} {DIMS[n]:>6} {count:>8} {a:>10,} {b:>12,}"
              f" {100 * (1 - a / b):>6.1f}% {transition:>13,}")

    print()
    print(f"{'N':>2} " + " ".join(f"{c:>12,}" for c in (10_000, 100_000,
                                                        500_000)))
    print("   " + " ".join(f"{'MiB':>12}" for _ in range(3)))
    for n in SIZES:
        cells = " ".join(f"{rows[n] * c / 2**20:>12,.1f}"
                         for c in (10_000, 100_000, 500_000))
        print(f"{n:>2} {cells}")
    print("\nA whole-buffer figure is the per-transition size times the")
    print("capacity. Python object overhead dominates; a vectorised array")
    print("backend would store the same content in far less.")


def timed(call, repeats: int) -> float:
    """Median-of-three seconds per call, to damp scheduler noise."""
    runs = []
    for _ in range(3):
        start = perf_counter()
        for _ in range(repeats):
            call()
        runs.append((perf_counter() - start) / repeats)
    return sorted(runs)[1]


def throughput_report() -> dict:
    """Forward and backward timings at representative batch sizes."""
    print()
    print("=" * 72)
    print("MEASURED: network forward and backward, seconds per call")
    print("=" * 72)
    print(f"{'N':>2} {'params':>9} {'batch':>6} {'forward ms':>11}"
          f" {'backward ms':>12} {'per-sample us':>14}")
    results = {}
    for n in SIZES:
        net = for_station(n, DIMS[n], hidden=HIDDEN)
        rng = Random(n)
        for batch in BATCHES:
            rows = [[rng.random() for _ in range(DIMS[n])]
                    for _ in range(batch)]
            grad = [0.0] * ACTIONS[n]
            grad[0] = 1.0
            repeats = max(1, 400 // batch)
            fwd = timed(lambda: net.forward_batch(rows), repeats)
            bwd = timed(
                lambda: [net.backward(r, grad) for r in rows], repeats,
            )
            results[(n, batch)] = (fwd, bwd)
            print(f"{n:>2} {net.parameter_count:>9,} {batch:>6}"
                  f" {fwd * 1e3:>11.3f} {bwd * 1e3:>12.3f}"
                  f" {(fwd + bwd) / batch * 1e6:>14.1f}")
    return results


def projection(results: dict) -> None:
    """Extrapolated DQN budgets. Arithmetic, not measurement."""
    print()
    print("=" * 72)
    print("EXTRAPOLATED: cost of one DQN fit at the confirmation budget")
    print("=" * 72)
    print(f"Budget per fit: {EPISODES:,} episodes x {STEPS} steps = "
          f"{EPISODES * STEPS:,} updates. {FITS} fits per configuration.")
    print("Per update assumed: one online batch forward, one target batch")
    print("forward, one batch backward, plus one single-row forward for")
    print("action selection. No optimiser cost is included.")
    print()
    print(f"{'N':>2} {'batch':>6} {'s/update':>10} {'h/fit':>9}"
          f" {'h/5 fits':>10} {'days/5 fits':>12}")
    for n in SIZES:
        for batch in (32, 128):
            fwd, bwd = results[(n, batch)]
            single = results[(n, 1)][0]
            per = 2 * fwd + bwd + single
            fit = per * EPISODES * STEPS
            print(f"{n:>2} {batch:>6} {per:>10.5f} {fit / 3600:>9.2f}"
                  f" {fit * FITS / 3600:>10.2f} {fit * FITS / 86400:>12.2f}")
    print()
    print("One update per step. Backward recomputes activations.")
    print("Caching may reduce cost. Optimizer steps, target copies,")
    print("simulation and evaluation add unmeasured costs.")
    print("Serial projections at six points and batch 32:")
    forward, backward = results[(6, 32)]
    seconds = 2 * forward + backward + results[(6, 1)][0]
    for days in (120 * EPISODES, 115_000):
        print(f"  {days:,} training days: {days * STEPS * seconds / 86400:.2f}"
              " elapsed days")


if __name__ == "__main__":
    memory_report()
    projection(throughput_report())
