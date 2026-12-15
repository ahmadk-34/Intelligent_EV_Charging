# Tests

Run from the repository root using the existing CPython 3.12 environment.
These commands use the source tree directly. The diagnostics are separate
from automatic discovery and need only the standard library.

## Fast regression suite

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

[Interface tests](test_station_interface.py) exercise permanent IDs,
publication boundaries, input and reset isolation, empty days and zero
prices or penalties. The existing vehicle and station tests cover charging,
simultaneous events, limits, early completion and exact reference cases.
See the [environment contract](../docs/ENVIRONMENT_INTERFACE.md).

## Statistical and fixed-scenario diagnostics

```sh
PYTHONPATH=src .venv/bin/python -B tests/check_arrival_statistics.py
PYTHONPATH=src .venv/bin/python -B tests/test_station_days.py
```

The first command describes the distribution of offer counts for seeds
0–9999. It has no stochastic pass threshold. The second prints the seed-42
station demonstrations including the two-point triple-demand case.

## Recording and report checks

The fast suite includes [recording tests](test_recording.py) and
[export tests](test_demonstration.py). Run those checks alone with

```sh
PYTHONPATH=src:tests .venv/bin/python -B -m unittest -v test_recording test_demonstration
```

Temporary directories isolate test exports. The checks reconcile old
occupants with meters and final records, verify denominators, reproduce
seeded bundles and parse inline SVG and HTML metrics. CSV sums use a
1e−9 absolute tolerance for accumulation across many serialized rows.
Use the [demonstration guide](../docs/SIMULATION_DEMONSTRATION.md) to
generate persistent reports separately. For visual review open each
local report, check clock labels, band and occupancy boundaries, short
sessions, empty slots, rejected offers, and test narrow window widths.
Markup validation alone cannot confirm rendered layout.

## Seeded invariant and admission checks

```sh
PYTHONPATH=src .venv/bin/python -B tests/check_station_stress.py
```

In [check_station_stress.py](check_station_stress.py), `main` crosses
`SIZES` (1, 2, 3, 6), `MULTIPLIERS` (0.5, 1, 3) and `SEEDS` (0–19).
`scenario` returns an engine and the original independent offers.
`verify_day` selects feasible permanent IDs with a dedicated RNG seeded
from the run label. A paired replay changes each prior command whenever
another feasible choice exists. Compare IDs, slots and departure boundaries
for all offers, counting empty days separately. Primary elapsed time
includes construction and verification. Paired timing includes replay and
comparison. Each pass covers 240 episodes and 23,040 intervals.

- `check_interval` checks feasibility, battery limits, energy conservation,
  simultaneous power, departing demand, charges and scalar reward.
- `check_boundary` reconciles seen demand and counts including active slots.
- `check_final` matches actual departures and unique service records to
  the inputs, checks totals, and confirms terminal commands fail.
- `close` uses 1e−12 absolute and relative tolerances for meter arithmetic.
  This allows floating-point roundoff near zero and in accumulated totals.
  Discrete decisions and counts compare exactly.

Run without optimization flags. Failed checks stop execution and include
station size, multiplier, seed, run, boundary and, for interval checks,
the zero-based interval in the traceback. Rerun the same command to
reproduce the inputs. Passing finite cases cannot prove correctness.

## Timing diagnostic

```sh
PYTHONPATH=src .venv/bin/python -B tests/check_station_performance.py
```

In [check_station_performance.py](check_station_performance.py), `prepare`
warms one episode per size and seed at multiplier 1, recording feasible
verification IDs with a separate RNG. `main` times three replays per
scenario (`REPEATS`) with `time.perf_counter`. Each replay includes a reset
and 96 indexed transitions, including observation and mask construction.
Scenario setup, initial product enumeration, action sampling, printing and
stress assertions are outside timing. The mean interval time amortizes
reset over those 96 steps. Record hardware and software alongside results.
No pass threshold or training throughput claim is implied.
