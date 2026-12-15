# Recording and inspecting one charging day

The demonstrations test the
[simulator contract](ENVIRONMENT_INTERFACE.md) with synthetic inputs and
uniformly sampled feasible commands. They provide no evidence about RL
performance or the quality of a scheduling method.

At Phase 2 acceptance, all 18 files across the three demonstrations
reproduced byte for byte. The project owner visually inspected and accepted
all three HTML reports in Safari. The six-charger report also passed
independent Chromium inspection at desktop and mobile widths.

## Generate the three reports

Run from the repository root with the existing CPython 3.12.13 environment.
Use a new or empty destination for each run. These directories contain
generated data and are ignored by Git. If they already exist, give the
rerun a fresh directory name to preserve the earlier files.

```sh
PYTHONPATH=src .venv/bin/python -B -m ev_charging.demonstrate \
  --chargers 1 --seed 42 --demand-multiplier 1 \
  --action-seed 7 \
  --output results/demonstrations/one_charger_seed42

PYTHONPATH=src .venv/bin/python -B -m ev_charging.demonstrate \
  --chargers 6 --seed 42 --demand-multiplier 1 \
  --action-seed 7 \
  --output results/demonstrations/six_chargers_seed42

PYTHONPATH=src .venv/bin/python -B -m ev_charging.demonstrate \
  --chargers 2 --seed 42 --demand-multiplier 3 \
  --action-seed 7 \
  --output results/demonstrations/two_chargers_stress_seed42
```

Open the generated `report.html` directly in a local browser. Each file
contains its own CSS and inline SVG. The plots and table scroll horizontally
on narrow displays. No server, JavaScript, network or installation is needed.

| CLI option | Meaning |
| --- | --- |
| `--chargers` | Required. Use 1, 2, 3 or 6 to select the approved station and grid cap. |
| `--seed` | Integer scenario seed, default 42. |
| `--demand-multiplier` | Finite nonnegative scale on Poisson intensity, default 1. Positive step means must be in [1e−12, 30]. |
| `--action-seed` | Integer seed for verification inputs, default 7. |
| `--output` | Required output directory. Existing nonempty directories are refused. |

## Responsibilities and replay

[recording.py](../src/ev_charging/recording.py) defines the immutable
`Interval` and `Recording` records. `run_episode(env, select)` resets the
station and records a complete trace. The callable receives exactly a
`StationObservation` and `PublicStationInfo`. It returns a permanent action
ID. `Interval.before` is the decision state. `info.slots` belongs to the
vehicles served during that interval. `totals` is the station snapshot
after departures and admissions. `Recording.metrics` is the final snapshot.
`requested_kw` sums the simultaneous requests. `excess_kw` measures excess
above the grid limit across request, peak and mean.

[demonstrate.py](../src/ev_charging/demonstrate.py) supplies
`VerificationInputs`, with its own `Random(action_seed)` and uniform
`choice` over legal permanent IDs in ascending order. Draw once each step,
including idle steps. This differs from the earlier time-modulo sequence
and can change the bill and service even for identical offers. Scenario
generation has separate random streams. Scenario metadata and evaluation
records stay with the driver. The decision function never receives the
environment, full configuration, scenario seed or future realized offers.

`generate` constructs a fresh station, records a day, calls `export` and
returns the recording. `main` handles argument validation and reports failed
checks. For hand-written inputs, use `run_episode` and `export(day, path)`
without the synthetic model or action seed. When using `generate`, the
metadata describes the default synthetic tariff and supplied arrival model.

The station alone computes energy delivery. The recorder keeps the actual
transition readings. `outcome` applies the approved completion tolerance.
`summarize` retains station totals and adds service and cost measures.
`checks` compares the recorded session and interval data with those totals.
[report.py](../src/ev_charging/report.py) renders the same recording and
summary through `render_report`. It never runs a second simulation.

## Output layout and schemas

```text
results/demonstrations/
├── one_charger_seed42/
├── six_chargers_seed42/
└── two_chargers_stress_seed42/
```

Each directory contains the six files below. CSV files use UTF-8, a header
and one record per row. JSON preserves numeric types. Raw numbers retain
Python float precision. Small roundoff differences, including ratios within
machine precision of one, are retained. Only the HTML rounds for display.

### metadata.json

`schema_version`, the complete `config` including `random_seed`, Python
version, `git.revision` and `git.dirty` when available, `action_seed`,
`selector`, `prices_cu_per_kwh`, `tariff_periods_cu_per_kwh`, `arrival_model`
and generation assumptions. Periods use [start_minute, end_minute) from
midnight. `Recording.tariff_bands()` groups adjacent equal prices over
the actual episode for metadata and chart labels, including custom
prices supplied alongside generated offers. Rates are per charger-hour.
The model includes the demand
multiplier, capacity choices, SoC bounds and target, parking bounds and
vehicle power. A dirty revision identifies only the base commit. Retain
the corresponding source changes to reproduce it exactly.

### intervals.csv

`_station_rows` produces one row per executed interval, including idle time.

| Fields | Meaning |
| --- | --- |
| `step`, `start_minute`, `end_minute` | Zero-based interval and elapsed boundaries from midnight. |
| `price_cu_per_kwh`, `action_index`, `action_kw` | Current tariff, permanent action ID and ordered JSON array of requested grid kW. |
| `requested_kw`, `instantaneous_kw`, `average_kw`, `grid_capacity_kw` | Reserved power, peak actual draw, actual mean and station limit. |
| `grid_energy_kwh`, `battery_gain_kwh`, `loss_kwh` | Actual grid consumption, battery delivery and conversion losses. |
| `electricity_cost_cu`, `departure_shortage_kwh`, `shortage_penalty_cu`, `reward_cu` | Bill, departing deficits, penalty and reward for the interval. |
| `cumulative_cost_cu`, `cumulative_reward_cu` | Undiscounted totals after this interval. |
| `occupied_start`, `admitted_start`, `rejected_start`, `departed_end` | Occupancy count, JSON [slot, ID] pairs, rejected IDs and departing IDs. |

The offered batch at t is the union of admissions and rejections starting
at t. The finalized records supply their actual arrival boundaries,
including reset at t = 0. Departures are recorded on the interval ending
at the deadline, including the final boundary. A replacement begins on
the next row. CSV event arrays are JSON inside standard CSV quoting.

### charger_intervals.csv

`_charger_rows` emits one row per (step, zero-based slot), including empty
slots. Join to the station trace on `step`. `vehicle_id` and `occupied`
identify the starting occupant. `capacity_kwh`, `soc_before`, `target_soc`,
`demand_before_kwh`, `remaining_steps_before` and `power_limit_kw` describe
the pre-charge state. SoCs are fractions. `requested_kw`, `grid_energy_kwh`,
`battery_gain_kwh`, `loss_kwh` and `charging_hours` belong to that same
occupant. `demand_after_kwh` is the post-charge reading before replacement.
`departure_outcome` applies only when the old occupant departs.
`next_vehicle_id` describes the following boundary. No occupant remains
after the last interval. Missing fields use N/A. Empty slots have measured
zero power and energy.

### sessions.csv

One row per offer, ordered by arrival and slot, then rejections.
`vehicle_id`, `slot`, `arrival_step`, `departure_step`, `requested_kwh`,
`delivered_kwh` and `unmet_kwh` come from final session records. `admitted`
is Boolean. `outcome` is Completed, Incomplete or Rejected. Rejected offers
retain their declared deadline with N/A for the slot and zero delivery.
No charging interval is attributed to them. An empty day retains the CSV
header. `_csv` serializes these records and both interval tables.

### summary.json

All `StationMetrics` fields preserve their environment names. Energies are
kWh, peaks are kW, and `electricity_cost` and `cumulative_reward` are CU.
`offered` counts all sessions. `incomplete` counts departures that missed
target. `offered_requested_kwh` sums all battery requests. Rates are
fractions. A zero denominator always gives JSON null and HTML N/A.

| Derived measure | Numerator / denominator |
| --- | --- |
| `cost_per_battery_kwh` | Bill / battery gain |
| `effective_grid_price` | Bill / grid consumption |
| `admitted_completion_rate` | Completed / admitted |
| `all_offer_completion_rate` | Completed / offered |
| `admitted_fulfillment` | Battery gain / admitted requested battery energy |
| `all_offer_fulfillment` | Battery gain / offered requested battery energy |
| `rejection_rate` | Rejections / offers |

Admitted sessions with at most 1e−12 battery kWh remaining at departure
count as completed, including vehicles arriving at or above target.
Rejected offers never count as completed. `capacity_violations` counts
intervals where requested, instantaneous or average kW exceeds capacity
by more than 1e−12 kW. `max_excess_kw` records the worst positive excess.

### report.html

The report uses elapsed clock labels (`_clock`) and a common horizontal
scale (`_frame`). `_stairs` draws interval prices and power on [start, end)
and posts cumulative charges and rewards at right boundaries. Power panels
share a scale extended to show any excess. The dashed line marks the cap.
Bill and reward have separate scales. `_lanes` draws slot occupancy,
requested-power intensity and separate demand paths for each session.
Time-aligned bars retain their exact lengths even when too short to label.
`_balance` stacks delivered, admitted unmet and rejected demand.
`_service_table` and `_metrics` show all offers and summary values.
`_number` controls display precision. N/A in a rejected vehicle's completion
column means it was never connected.

## Checks and limitations

Use the [test commands](../tests/README.md). Verify the following with
absolute and relative tolerances of 1e−12 for report checks.

- Grid energy equals battery gain plus losses.
- Admitted demand equals battery gain plus departure shortages.
- Offered demand equals admitted plus rejected requested energy.
- Every offer has one result. Admissions equal departures at termination.
- Undiscounted reward equals negative bill minus λ times admitted shortage.
- Reserved, peak and mean power respect the station limit.

Failed checks remain visible in the report and cause a nonzero CLI exit.
A passing day does not prove correctness across all scenarios. Demand
scales with charger count. Cross-size results do not isolate the causal
effect of capacity. Fixed departure deadlines and no early release make
rejections independent of charging choices. End-of-day clipping and
synthetic independent arrivals can distort real-world service patterns.
See [EV-15's individual charging limit](DECISIONS.md#interpreting-departure-shortages)
for an example of a physically unavoidable shortage.

Only `/results/demonstrations/` is excluded for these regenerable examples.
Preserve code and commands in Git. Decide separately how to archive future
scientific outputs and exact run manifests before experiments begin.
