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

## Scheduling policies

Steps 3.1 and 3.2 are approved. Run the
[deterministic tests](test_random_policy.py) and then the separate
[development diagnostic](check_random_policy.py) from the repository root.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_random_policy.py' -v
PYTHONPATH=src .venv/bin/python -B tests/check_random_policy.py
```

`RandomPolicyTests.setUp` creates the two-vehicle reference station.
`sequence` exercises repeated decisions through the typed contract.
Tests check the exact candidate list passed to uniform choice, idle and
terminal handling, bad inputs, seeded replay, independence, public inputs
and full recorder traces. They use no sample-frequency thresholds.

`check_uniformity` holds one two-charger observation fixed for 60,000
draws with policy seed 314159. It reports every ID and a descriptive
chi-square statistic over feasible IDs only. `demonstrate_days` uses
the five existing `CASES` from `test_station_days.py`, with scenario
seed 42 and a fresh policy seeded with 7 per day. It prints full
summaries and audits the mask and recorder checks. Invalid commands
stop execution. Neither command requires saved reports. See the
[policy guide](../docs/BASELINE_POLICIES.md) for results and limitations.

### Immediate Charging and FCFS

Steps 3.3 and 3.4 are approved. The original three-policy comparison
remains under `results/demonstrations/policies_seed42/` locally.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_deterministic_policies.py' -v
```

[ReferenceTests](test_deterministic_policies.py) uses `policies()` to
create fresh typed instances and `verify` to check IDs, predicted gains
and actual meters under matched histories. `IndependentChecks` executes
every permanent command on fresh small stations, compares metered gains
in units of 1/160 kWh and checks reset, reuse, pairing and report labels.

### EDF, LST and the five-policy comparison

Steps 3.5 and 3.6 are approved. The five-policy outputs remain locally in
`results/demonstrations/deadline_policies_seed42/`. The diagnostic now
includes the sixth policy described below.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_deadline_policies.py' -v
```

In [test_deadline_policies.py](test_deadline_policies.py), `policies`
creates fresh EDF and LST instances and `fixture` constructs exact battery
requests. `DeadlineCases.verify` checks reference IDs, repeatability,
immutable inputs and actual gains. `DeadlineChecks` tests close slack
keys, invalid inputs, information isolation, urgency counts, replay and
the empty-demand bound. Exhaustive checks rank actual metered outcomes
using exact rational priority calculations for the small fixtures.

In the [comparison diagnostic](check_policy_comparison.py), `compare`
generates each case once. `audit` reconciles identities, boundaries,
demand, masks and recording checks. The ID-to-slot map must match the
random run, including rejections. `individual_bounds` uses discrete
limits and available time. `timings` separates policy, simulator and HTML
work. `write_rows` saves `comparison.csv` and `timing.csv`. The first
contains policy values, the original `delta_<metric>` relative to Random,
`delta_vs_immediate_<metric>`, `delta_vs_edf_<metric>` and
`delta_vs_lst_<metric>` relative to their named policies.
Rate differences are fractions. Empty cells denote undefined values
or an unused policy seed. Six subdirectories contain six-charger
reports with their original CSV and JSON schemas.

After recording, `urgency_steps` joins public pre-action LST priorities
to metered charging by slot. `urgency_steps.csv` contains 480 boundaries.
`urgency_summary` checks battery totals and aggregates the five cases in
`urgency.csv`, including physical bounds. See the [five-policy replay](../docs/BASELINE_POLICIES.md#five-policy-development-replay).

### Price-aware scheduling and the six-policy comparison

Step 3.7 is approved. Use a fresh output path each
time. The script refuses existing destinations.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_price_aware.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_policy_comparison.py --output results/demonstrations/price_aware_seed42_replay
```

In [test_price_aware.py](test_price_aware.py), `EconomicCases.setUp`
creates the policy and `choose` checks the selected ID. `objectives`
collects feasible candidate costs for [Cases A–L](../docs/BASELINE_POLICIES.md#price-reference-cases).
`PriceChecks` exercises invalid inputs, information isolation, reset,
metered costs, diagnostics and exhaustive comparisons. `exact_cost`
enumerates small rational allocations independently of the greedy solver.
The station interface tests allow the public objective weight and
check that the driver supplies its configured value.

[price_diagnostics.py](price_diagnostics.py) keeps analysis outside
the policy. `fixture` builds short episodes from tariffs, battery
requests, power limit, optional departure boundary and configuration.
`economic_rows` replays five fixtures across four policies and saves
outcomes and action IDs in `economic_cases.csv`. `tariff_rows` groups
metered intervals by actual price and reconciles totals before export
to `tariff_utilization.csv`. `decision_rows` reconstructs future costs
and collisions from the public pre-action state and selected command
in each active interval. In `price_decisions.csv`, `slots` contains JSON
with remaining windows, future grid tariffs, individual costs and energy
allocations. See the [six-policy replay](../docs/BASELINE_POLICIES.md#six-policy-development-replay)
for the experimental controls, CSV interpretation and limitations.

### Privileged offline optimization

Step 3.8 is approved. Run from the repository
root. Supply a new output directory on every run.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_optimization.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_offline.py --output results/demonstrations/offline_reference_seed42_replay
```

[offline_cases.py](offline_cases.py) defines short scenarios in `small`,
groups A–N in `fixtures` and runs the six public methods in `online`.
[test_optimization.py](test_optimization.py) uses `ReferenceCases` for
the mathematical examples. `IndependentChecks` compares `plans` and
discrete search to `exhaustive`, which attempts every ID sequence through
the station. It also checks invalid flows, hidden data, limits and all
development traces. The Step 3.10 regression
`test_reject_inexact_flow_certificate` checks that rounding cannot
hide excess volume and that inexact residuals or objectives are rejected.

[check_offline.py](check_offline.py) writes controlled examples through
`reference_cases`. For each day `development` uses `candidate` twice,
checks the two objectives with `optima`, and prepares `bounds_row`.
`generate` exports separate online, fractional and executable results.
See [offline optimization](../docs/OFFLINE_OPTIMIZATION.md) for the
timing boundaries, certification rules and file descriptions.

### Exploratory baseline benchmark

Steps 3.9 and 3.10 are approved. All 199 automated tests passed at
Phase 3 acceptance. The project owner provided visual acceptance
separately from the programmatic report checks. Run from the repository root.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_benchmark.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

In [test_benchmark.py](test_benchmark.py), `design` subsets the matrix
for fast tests and `rows` reads serialized values. `StatisticsTests`
checks aggregation, sample SD, quantiles, intervals, denominators, exact
regret and SVG values. `ProtocolTests` checks input reuse, public fields,
policy reset, assignments, tariff meters, limits, provenance, nulls,
reproduction, explicit failure records and output protection. Small
artifacts live in temporary directories. The full
[benchmark and reproduction commands](../docs/BASELINE_BENCHMARK.md#reproduction)
remain outside the test suite.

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
