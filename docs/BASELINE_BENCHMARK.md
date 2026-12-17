# Exploratory baseline benchmark

## Frozen design before execution

[Version 1](../configs/baseline_benchmark_v1.json) uses development data
only. No Phase 6 day or final service margin is selected here. We ask how
economic cost, delivery, completion, tariff use, variability, computation
and distance to privileged bounds change across loads. We hypothesize
that competition raises unavoidable shortage, that tariff shifting can
save money when service is flexible and that slack priority can deliver
more energy while completing fewer sessions. We test whether LST repeats
its six-point seed-42 optimum and whether price awareness matches more
optima at low intensity. No overall winner is assumed.

- Cross 1, 2, 3 and 6 points (11, 11, 16.5, 33 kW) with 0.5, 1 and 3
  times the approved arrival intensity. For each family use seeds 100–119.
  The 240 instances use unchanged Poisson offers, clipped stays, battery
  draws, synthetic published tariffs, 96 quarter-hours, 95% efficiency,
  0/5.5/11 kW, penalty 5 CU per unmet admitted kWh and discount 1.
  Earlier work used scenario 42, policy 7, uniformity seed 314159, stress
  seeds 0–19 and arrival-count diagnostics 0–9999 including these days.
- In configuration order (size, multiplier, scenario seed, repetition),
  assign three Random seeds per day by sampling without replacement from
  [100000000, 1000000000) using an independent Python Random(390071).
  Log assignments. Each deterministic policy runs once. Use fresh instances
  and the same realized offers. Only public decision records reach selectors.
  Abort on missing or invalid runs, with context. Never substitute seeds.
- Expect 1,920 online days, 184,320 transitions, 480 independently checked
  flows and 480 projections. Detailed examples are fixed to six points
  at 1× and two at 3×, seed 100, Random repetition 1, five deterministic
  methods and both projections. These are illustrative, without selection
  by outcome.
- Check each objective for rational equality of its bound and best
  executable result across all eight online runs and both projections.
  If either remains open, attempt the approved discrete search only at
  1–3 points for seeds 100 and 101, all intensities. Retain the original
  20,000-state and 200,000-transition caps. Include both successful search
  trajectories in final incumbents. Preserve the initial equality method
  for an already closed objective. Mark unresolved optima as null and
  preserve search statuses and valid intervals.
- Use the original [bound definitions](OFFLINE_OPTIMIZATION.md#interpreting-gaps).
  With economic cost J, delivery E, feasible incumbents I and bounds L, U,
  loss intervals are [max(0,J−I), J−L] and [max(0,I−E), U−E] respectively.
  A certificate collapses its interval to the exact difference. A positive
  lower bound proves strict loss even without a known optimum. Otherwise
  an uncertified outcome stays unresolved. Use exact fractions for these
  decisions. Report Random's mean, best repetition and individual trials
  separately. A mean matches only when all repetitions match.
- For each metric average defined repetitions within day, then weight
  days equally within family. Also retain within-day sample SD. Summarize
  valid count, missing count, mean, sample SD (n−1), median, quartiles and
  range. Quantiles use linear interpolation at (n−1)p (type 7). Leave
  zero-denominator ratios undefined. Report pooled ratios separately
  from means by dividing summed day numerators by summed day denominators.
- Pair by scenario within family. Report all unordered method pairs in
  a stated direction. For reward, bill, battery delivery, completion count,
  admitted fulfillment and admitted completion rate use 5,000 paired
  day bootstrap resamples with replacement. Use the same index draws for
  equal valid sample sizes from Random(390095) and the interpolated 2.5%
  and 97.5% percentiles of the resampled means. Also bootstrap mean reward.
  Use complete pairs only and report their counts. No pooling across
  families with repeated seed IDs, significance tests or general claims.
- Compare PriceAware with each alternative by strict bill reduction and
  at least equal battery delivery. Separate off-peak shares and actual
  band kWh. Count EDF versus LST completion and delivery trade-offs.
  Identify observed nondominance within each day across six policy means
  by minimizing bill and maximizing battery delivery and completed sessions,
  requiring one strict improvement. This finite set cannot characterize
  the entire Pareto frontier. No service tolerance is fitted.

## How the benchmark works

All ten Phase 3 steps are approved. Final technical verification passed
and the project owner provided visual acceptance.
The design above preceded the runs. The measurements below refer to the
primary run. The second run checks reproducibility and adds no observations.

- [Configuration](../configs/baseline_benchmark_v1.json) fixes matrix
  order, registered policy names, streams, search eligibility, budgets
  and example IDs. Keep the order to reproduce assigned stochastic seeds.
- [Evaluation](../src/ev_charging/evaluation/__init__.py) isolates the
  benchmark from the decision interface. In [benchmark.py](../src/ev_charging/evaluation/benchmark.py),
  `Design.load` reads a frozen specification, `__post_init__` validates it
  and `manifest` assigns IDs and policy seeds. `POLICIES` maps deterministic
  names to fresh constructors. `RANDOM` identifies the seeded constructor.
  `Row` and `Tables` name individual records and collections of named tables.
- `scenario` generates prices and offers once and builds one immutable
  problem. It keeps verified recordings in `runs` keyed by trace ID.
  `TimedStation.reset` and `step_index` time delegated simulator calls.
  `execute` resets each fresh policy. Its `select` callback times the
  observation and public information interface. The driver keeps seed
  assignments, hidden offers and offline plans outside that interface.
  `tariffs` reconciles interval meters by ascending published price.
- `references` evaluates both `OBJECTIVES` after online execution,
  certifies flows, replays projections, checks equality and applies the
  search limits. `CERTIFIED` lists the two accepted proof methods.
  `regret` classifies each exact rational score before conversion to
  display units. Every candidate belongs to the incumbent pool, so the
  lower loss bound is nonnegative. A negative value aborts comparison.
- In [aggregation.py](../src/ev_charging/evaluation/aggregation.py),
  `KEYS` identify days. `grouped` preserves their order. `quantile` and
  `describe` compute distribution summaries. `daily` reduces repetitions,
  retaining exact daily means for comparison. `pooled` uses `RATIOS` to
  select numerator and denominator. `Bootstrap` caches draws by valid
  sample size. Its `interval` estimates uncertainty for a mean. `paired`
  joins by scenario for each of the six `PAIRED` metrics. `frequency`
  counts outcome classes. `tradeoffs` compares service and spending.
  `aggregate` assembles the resulting tables.
- [The driver](../experiments/run_baseline_benchmark.py) parses the two
  paths. `run` reserves a new directory, runs each day and records the
  context in `failure.json` on an exception. `provenance` uses its local
  `git` helper for revision and dirty state, then records source hashes,
  platform and defaults. `validate` checks counts, accounting and bounds.
  `save` writes JSON and `csv_file` writes union columns with explicit
  `null` for unavailable values. See the [fast tests](../tests/README.md#exploratory-baseline-benchmark)
  for small deterministic fixtures and failure checks.

### Reading the outputs

Each family ID encodes chargers × intensity. Append a seed for a scenario
and a policy name with a one-based repetition for an online trace.
Offline traces use `economic`, `energy`, `exact_economic` or `exact_energy`.
The results directory contains the following files.

| Files | Contents |
| --- | --- |
| `benchmark_config.json`, `metadata.json` | Design, environment, version, SHA-256 fingerprints, defaults, prices and elapsed time |
| `scenario_manifest.csv` | Seed assignments and realized vehicle IDs, windows, initial states, demands, limits and slots (null for rejection) |
| `episode_results.csv`, `offline_schedules.csv` | Separate online and executable offline traces with actions, meters and rational scores |
| `offline_bounds.csv` | Individual and shared limits, incumbent IDs, exact fractions, proof status, search counts and remaining gaps |
| `tariff_utilization.csv` | Interval counts, actual grid and battery kWh, grid shares and bills by price |
| `within_random.csv`, `scenario_policy_summary.csv` | Repetition dispersion and one row per policy and day respectively |
| `family_summary.csv`, `paired_comparisons.csv` | Marginal summaries and contrasts (policy minus reference) |
| `optimality_frequency.csv`, `tradeoffs.csv` | Objective-specific outcomes and PriceAware comparisons. Daily rows also flag dominance and EDF/LST contrasts |
| `runtime.csv`, `validation.json` | Timed stages, graph statistics, run totals and check outcomes |
| `report.html` and two example folders | Offline dashboard and sixteen six-file daily bundles |

One interval lasts 0.25 h. Grid input minus battery gain gives losses.
Instantaneous peak uses simultaneous power, whereas average peak uses
the largest interval kWh divided by 0.25 h. The bill sums measured grid
kWh times price. The economic objective J adds 5 CU per kWh of admitted
shortage at departure. Reward is −J. Rejected demand is reported separately.
Admitted sessions depart by day end. A shortfall at most 1e−12 kWh counts
as complete. Incomplete sessions are departures minus completions.

Fulfillment divides battery gain by requested kWh and completion divides
completed sessions by session count. Both have admitted and all-offer
versions. Rejection divides rejections by offers. Unit costs divide the
bill by battery or grid energy. Each tariff share divides band grid kWh by
total grid kWh. Undefined values stay null, including SD with fewer than
two valid observations. Family summaries count undefined days and raw
episodes separately. Eleven empty days (seven in 1x0.5, two in 1x1 and
two in 2x0.5) contribute zero totals and trivial ties. They cannot supply
a fulfillment rate. A nonempty day delivering zero has zero fulfillment.

## Development results

All 240 days ran. The 1,200 deterministic and 720 stochastic episodes
produced 184,320 online transitions, 5,760 tariff records and 1,440
policy-day summaries. Each result below describes 20 days per family
unless a different denominator is shown. Rounding follows aggregation.
CU denotes simulated currency units.

### Mean daily reward in CU

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | -85.00 | -53.79 | -53.79 | -53.79 | -53.79 | -52.53 |
| 1x1 | -151.46 | -101.91 | -101.91 | -101.91 | -101.91 | -99.15 |
| 1x3 | -339.43 | -221.25 | -221.25 | -221.25 | -221.25 | -213.89 |
| 2x0.5 | -186.27 | -122.37 | -120.73 | -118.50 | -118.51 | -123.27 |
| 2x1 | -402.27 | -276.33 | -272.06 | -267.81 | -267.31 | -274.84 |
| 2x3 | -737.89 | -525.11 | -527.08 | -494.86 | -492.37 | -499.47 |
| 3x0.5 | -343.28 | -226.44 | -224.16 | -220.37 | -219.58 | -221.06 |
| 3x1 | -602.86 | -422.30 | -422.96 | -394.39 | -388.90 | -399.83 |
| 3x3 | -1053.44 | -759.93 | -766.09 | -715.52 | -701.85 | -723.49 |
| 6x0.5 | -663.62 | -434.00 | -423.09 | -418.50 | -416.61 | -410.03 |
| 6x1 | -1269.44 | -834.39 | -847.99 | -782.92 | -765.39 | -787.92 |
| 6x3 | -2238.28 | -1581.70 | -1607.58 | -1515.47 | -1482.67 | -1515.34 |

PriceAware had the highest sample mean in all three one-charger families
and at 6x0.5. EDF led at 2x0.5 by about 0.02 CU over LST. LST led in
the other seven families. Absolute reward reflects the volume of demand
and unavoidable penalties as well as the choice of policy.

### Between-day sample SD of daily reward in CU

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 107.87 | 82.84 | 82.84 | 82.84 | 82.84 | 82.67 |
| 1x1 | 141.94 | 109.59 | 109.59 | 109.59 | 109.59 | 110.87 |
| 1x3 | 168.73 | 132.57 | 132.57 | 132.57 | 132.57 | 131.08 |
| 2x0.5 | 150.35 | 116.47 | 112.07 | 112.48 | 112.48 | 118.73 |
| 2x1 | 223.03 | 173.36 | 177.94 | 172.20 | 171.74 | 182.89 |
| 2x3 | 252.81 | 231.19 | 239.31 | 230.84 | 230.59 | 225.49 |
| 3x0.5 | 172.73 | 136.35 | 137.55 | 138.38 | 136.55 | 145.91 |
| 3x1 | 252.19 | 211.39 | 206.91 | 203.78 | 202.13 | 210.60 |
| 3x3 | 282.67 | 258.63 | 255.91 | 267.84 | 269.95 | 259.09 |
| 6x0.5 | 298.24 | 227.41 | 220.14 | 223.92 | 224.34 | 231.43 |
| 6x1 | 387.30 | 263.58 | 293.74 | 273.81 | 269.94 | 281.16 |
| 6x3 | 504.80 | 459.92 | 462.15 | 471.44 | 476.83 | 469.24 |

For example, at 6x1 Random's daily mean varied with SD 387.30 CU.
Its mean within-day sample SD was 39.25 CU across the three repetitions
per day. These quantities describe different sources of variation.

### Mean daily electricity bill in CU

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 10.71 | 16.16 | 16.16 | 16.16 | 16.16 | 14.91 |
| 1x1 | 18.90 | 28.35 | 28.35 | 28.35 | 28.35 | 25.58 |
| 1x3 | 39.47 | 60.57 | 60.57 | 60.57 | 60.57 | 53.18 |
| 2x0.5 | 22.33 | 33.80 | 34.08 | 34.22 | 34.24 | 30.32 |
| 2x1 | 46.43 | 71.52 | 72.33 | 73.13 | 73.30 | 62.78 |
| 2x3 | 70.53 | 106.49 | 105.58 | 111.25 | 111.49 | 105.18 |
| 3x0.5 | 42.44 | 66.12 | 66.58 | 67.36 | 67.22 | 58.07 |
| 3x1 | 77.88 | 113.80 | 112.88 | 117.64 | 119.13 | 102.29 |
| 3x3 | 118.29 | 167.86 | 166.00 | 174.86 | 177.16 | 163.61 |
| 6x0.5 | 110.47 | 157.37 | 158.25 | 159.04 | 159.50 | 132.57 |
| 6x1 | 193.17 | 274.79 | 271.09 | 282.50 | 285.67 | 253.18 |
| 6x3 | 283.99 | 393.00 | 387.45 | 400.62 | 405.49 | 387.80 |

### Mean daily battery delivery in kWh

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 14.24 | 21.57 | 21.57 | 21.57 | 21.57 | 21.57 |
| 1x1 | 23.79 | 35.59 | 35.59 | 35.59 | 35.59 | 35.59 |
| 1x3 | 52.92 | 80.78 | 80.78 | 80.78 | 80.78 | 80.77 |
| 2x0.5 | 28.38 | 43.46 | 43.84 | 44.32 | 44.32 | 42.58 |
| 2x1 | 59.86 | 90.07 | 91.08 | 92.10 | 92.23 | 88.62 |
| 2x3 | 97.37 | 147.12 | 146.54 | 154.12 | 154.67 | 151.98 |
| 3x0.5 | 54.22 | 82.33 | 82.88 | 83.79 | 83.92 | 81.79 |
| 3x1 | 100.52 | 143.82 | 143.50 | 150.17 | 151.56 | 146.01 |
| 3x3 | 158.89 | 227.50 | 225.90 | 237.78 | 240.98 | 233.94 |
| 6x0.5 | 138.59 | 193.90 | 196.26 | 197.33 | 197.80 | 193.73 |
| 6x1 | 254.11 | 357.44 | 353.98 | 369.28 | 373.42 | 362.41 |
| 6x3 | 388.85 | 541.97 | 535.68 | 556.74 | 564.27 | 554.20 |

### Mean completed sessions per day

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 0.27 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| 1x1 | 0.37 | 0.75 | 0.75 | 0.75 | 0.75 | 0.70 |
| 1x3 | 0.63 | 1.70 | 1.70 | 1.70 | 1.70 | 1.60 |
| 2x0.5 | 0.43 | 0.85 | 0.90 | 0.95 | 0.95 | 0.70 |
| 2x1 | 0.75 | 1.50 | 2.00 | 2.00 | 1.75 | 1.50 |
| 2x3 | 1.05 | 2.25 | 3.05 | 2.95 | 2.10 | 1.75 |
| 3x0.5 | 0.63 | 1.70 | 1.80 | 1.80 | 1.70 | 1.45 |
| 3x1 | 1.33 | 3.10 | 3.40 | 3.35 | 2.95 | 2.05 |
| 3x3 | 2.20 | 4.20 | 5.15 | 5.15 | 4.25 | 3.25 |
| 6x0.5 | 2.33 | 4.75 | 4.95 | 5.00 | 5.10 | 4.20 |
| 6x1 | 3.93 | 7.70 | 8.85 | 8.90 | 8.95 | 6.80 |
| 6x3 | 5.52 | 7.80 | 12.65 | 12.15 | 8.75 | 6.55 |

### Paired reward contrasts in CU

Each cell gives the mean of 20 matched differences followed by the
exploratory 95% interval. Positive favors the first policy. The CSV
retains all 15 pairs for each of six metrics and each family.

| Family | PriceAware − Immediate | PriceAware − LST | LST − EDF | PriceAware − EDF |
| --- | ---: | ---: | ---: | ---: |
| 1x0.5 | 1.26 [0.00, 3.34] | 1.26 [0.00, 3.34] | 0.00 [0.00, 0.00] | 1.26 [0.00, 3.34] |
| 1x1 | 2.76 [0.37, 5.69] | 2.76 [0.37, 5.69] | 0.00 [0.00, 0.00] | 2.76 [0.37, 5.69] |
| 1x3 | 7.36 [4.24, 10.73] | 7.36 [4.24, 10.73] | 0.00 [0.00, 0.00] | 7.36 [4.24, 10.73] |
| 2x0.5 | -0.90 [-10.30, 6.97] | -4.76 [-13.83, 1.78] | -0.02 [-0.05, 0.00] | -4.77 [-13.85, 1.78] |
| 2x1 | 1.49 [-12.97, 14.81] | -7.53 [-20.55, 3.60] | 0.50 [0.00, 1.10] | -7.04 [-20.18, 4.27] |
| 2x3 | 25.64 [8.08, 41.98] | -7.10 [-15.51, -0.45] | 2.49 [1.50, 3.55] | -4.61 [-12.64, 1.70] |
| 3x0.5 | 5.38 [-4.08, 13.68] | -1.48 [-10.05, 5.66] | 0.79 [-0.07, 2.17] | -0.69 [-8.38, 5.94] |
| 3x1 | 22.47 [6.81, 38.16] | -10.93 [-24.77, 1.03] | 5.50 [1.73, 10.08] | -5.44 [-17.76, 5.32] |
| 3x3 | 36.45 [15.08, 56.08] | -21.63 [-35.51, -9.27] | 13.66 [6.51, 22.83] | -7.97 [-23.47, 6.96] |
| 6x0.5 | 23.97 [12.65, 35.14] | 6.58 [-10.39, 21.05] | 1.89 [-0.12, 5.27] | 8.47 [-5.85, 21.30] |
| 6x1 | 46.47 [22.93, 67.94] | -22.53 [-50.38, -0.04] | 17.53 [7.48, 29.20] | -5.00 [-27.83, 15.89] |
| 6x3 | 66.36 [40.03, 93.82] | -32.67 [-48.55, -17.74] | 32.80 [20.98, 45.83] | 0.12 [-16.42, 17.32] |

At six chargers the estimated PriceAware advantage over LST under light
demand has an interval spanning zero. At triple intensity the estimate
reverses to −32.67 CU. These comparisons describe the synthetic days.
No correction for multiple comparisons or significance claim is intended.

### Service and tariff use

Counts below cover the 240 matched settings, including ties in the base
population. Only strict reductions in the bill enter the cheaper column.

| Reference | PriceAware cheaper | Cheaper with at least equal kWh | Cheaper with fewer kWh |
| --- | ---: | ---: | ---: |
| Random | 18 | 17 | 1 |
| Immediate | 123 | 75 | 48 |
| FCFS | 117 | 77 | 40 |
| EDF | 140 | 64 | 76 |
| LST | 144 | 55 | 89 |

The first five numbers in each row below are mean daily PriceAware minus
LST differences. The three tariff columns measure grid kWh. The next two
columns split cheaper days against LST. The last two count days when EDF
completed more sessions than LST and the subset where LST also delivered
more energy.

| Family | Bill CU | Battery kWh | Off-peak | Standard | Peak | Cheaper, ≥ energy | Cheaper, < energy | EDF more complete | Also LST more kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | -1.258 | +0.000 | +1.478 | -0.120 | -1.358 | 2 | 0 | 0 | 0 |
| 1x1 | -2.778 | -0.003 | +2.441 | +0.963 | -3.406 | 4 | 1 | 0 | 0 |
| 1x3 | -7.389 | -0.006 | +6.346 | +2.784 | -9.136 | 10 | 2 | 0 | 0 |
| 2x0.5 | -3.917 | -1.735 | +1.688 | +0.344 | -3.858 | 2 | 4 | 0 | 0 |
| 2x1 | -10.511 | -3.609 | +5.875 | +1.108 | -10.782 | 7 | 6 | 5 | 5 |
| 2x3 | -6.316 | -2.684 | +3.776 | -0.787 | -5.814 | 2 | 8 | 13 | 13 |
| 3x0.5 | -9.154 | -2.127 | +6.452 | +1.102 | -9.792 | 6 | 4 | 1 | 1 |
| 3x1 | -16.836 | -5.554 | +9.019 | +2.838 | -17.703 | 4 | 12 | 7 | 7 |
| 3x3 | -13.555 | -7.038 | +4.149 | +1.552 | -13.109 | 1 | 14 | 11 | 11 |
| 6x0.5 | -26.936 | -4.072 | +20.107 | +6.160 | -30.553 | 11 | 7 | 0 | 0 |
| 6x1 | -32.492 | -11.004 | +19.476 | +1.773 | -32.833 | 5 | 15 | 3 | 3 |
| 6x3 | -17.683 | -10.072 | +6.761 | -1.872 | -15.490 | 1 | 16 | 18 | 17 |

At 6x1 a shift away from peak consumption coincided with 11.004 fewer
battery kWh per day, on average. The mean bill saving of 32.492 CU was
smaller than the extra shortage charge of about 55.02 CU. At 1x0.5 the
same comparison shows shifting with equal delivery. A bill reduction
alone cannot establish equivalent service.

EDF completed more sessions on 58 days. On 57 of them LST delivered
more kWh. At 6x3 this happened on 17 of 20 days. FCFS had the most
mean completions there (12.65), even though LST delivered 28.59 more
battery kWh per day on average. The reward has no per-completion bonus.

For LST at 6x3, average admitted fulfillment was 73.41%, pooled admitted
fulfillment was 72.37% and mean all-offer fulfillment was 35.28%.
Rejected demand materially changes the service question.

## Physical and economic bounds

Subtract the sum of individual attainable maxima from admitted demand
to bound shortage from vehicle limits and parking windows alone. Subtract
the shared relaxed delivery upper bound instead to include grid contention.
Both give lower bounds on unavoidable shortage. A discrete scheduler may
incur more. The first five columns after family are daily means. Raw gaps
measure feasible cost minus relaxed cost and relaxed delivery minus
feasible delivery, even if a separate search establishes a discrete optimum.
The last two columns count certified discrete days out of 20.

| Family | Admitted kWh | Individual shortage kWh | Shared shortage kWh | Cost gap CU | Energy gap kWh | Cost certified | Energy certified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 29.096 | 7.525 | 7.525 | 0.010 | 0.000 | 18 | 20 |
| 1x1 | 50.305 | 14.711 | 14.711 | 0.042 | 0.000 | 16 | 20 |
| 1x3 | 112.913 | 32.136 | 32.136 | 0.175 | 0.000 | 11 | 20 |
| 2x0.5 | 61.170 | 16.855 | 16.855 | 0.066 | 0.000 | 17 | 20 |
| 2x1 | 131.030 | 34.294 | 38.747 | 0.242 | 0.011 | 14 | 19 |
| 2x3 | 230.841 | 53.850 | 76.031 | 0.684 | 0.109 | 11 | 16 |
| 3x0.5 | 114.392 | 29.173 | 30.472 | 0.258 | 0.000 | 13 | 20 |
| 3x1 | 205.518 | 47.745 | 53.935 | 0.687 | 0.010 | 7 | 19 |
| 3x3 | 345.915 | 80.272 | 104.191 | 1.717 | 0.200 | 6 | 15 |
| 6x0.5 | 249.222 | 51.422 | 51.422 | 0.876 | 0.000 | 3 | 20 |
| 6x1 | 469.363 | 90.105 | 95.795 | 1.666 | 0.056 | 1 | 17 |
| 6x3 | 779.708 | 159.673 | 212.796 | 10.751 | 2.128 | 2 | 5 |

Individual restrictions forced some shortage on 205 days and the shared
bound was positive on 206. Sharing raised the lower bound on 79 days.
For 2x1-111 individual shortage could be zero, but the shared relaxation
already requires 15.070 kWh of shortage. At six chargers the mean extra
lower bound rose from zero at light intensity to 5.690 kWh at default
and 53.122 kWh at triple intensity. The original text reported 53.123
by subtracting the rounded entries 212.796 and 159.673. The mean of
the 20 unrounded paired differences is 53.12239075588976785 kWh.
The source measurements and both table entries are unchanged.

All 480 continuous flows passed independent certification. Both projections
per day passed executable replay. Among 18 prespecified search candidates,
13 already had equality for both objectives. Five searches produced four
verified trajectories from two solved days and three budget stops.
No unsupported case or search failure occurred.

| Objective | Equality | Search proof | Outside subset and open | Limit reached and open | Total certified | Total open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Economic | 117 | 2 | 118 | 3 | 119 | 121 |
| Maximum delivery | 211 | 0 | 29 | 0 | 211 | 29 |

The widest raw gaps both occurred at 6x3-100 (33.766 CU and 7.990 kWh).
The minimum-cost trace came from online runs on 185 days, projections
on 54 and exact search on one (2x1-101). Maximum delivery came from
online runs on 197 days and projections on 43. The recorded source is
the first minimizing trace, with energy ties broken by lower cost first.
Input order puts online repetitions before projections and exact paths.
Source counts include ties, so they do not measure unique wins.

### Certified matches and outcomes

The first two counts are the certified denominators. Each policy cell
gives economic hits / maximum-delivery hits, using the daily mean for
Random. The two hits can occur on different days.

| Family | Cost days | Energy days | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 18 | 20 | 8/8 | 18/20 | 18/20 | 18/20 | 18/20 | 18/20 |
| 1x1 | 16 | 20 | 3/4 | 15/20 | 15/20 | 15/20 | 15/20 | 16/19 |
| 1x3 | 11 | 20 | 0/0 | 7/20 | 7/20 | 7/20 | 7/20 | 11/18 |
| 2x0.5 | 17 | 20 | 3/3 | 14/17 | 16/19 | 16/20 | 16/20 | 15/16 |
| 2x1 | 14 | 19 | 0/0 | 5/11 | 5/14 | 5/14 | 8/18 | 10/13 |
| 2x3 | 11 | 16 | 0/0 | 4/4 | 1/3 | 2/6 | 10/15 | 8/10 |
| 3x0.5 | 13 | 20 | 0/0 | 9/14 | 10/17 | 10/19 | 11/20 | 12/16 |
| 3x1 | 7 | 19 | 0/0 | 1/3 | 2/6 | 3/12 | 6/19 | 5/8 |
| 3x3 | 6 | 15 | 0/0 | 3/4 | 0/0 | 1/5 | 4/13 | 2/2 |
| 6x0.5 | 3 | 20 | 0/0 | 2/12 | 2/17 | 2/18 | 2/20 | 3/13 |
| 6x1 | 1 | 17 | 0/0 | 0/0 | 0/4 | 0/9 | 1/17 | 0/5 |
| 6x3 | 2 | 5 | 0/0 | 0/0 | 0/0 | 0/0 | 2/5 | 0/0 |

The next table counts all settings descriptively. A strict loss can be
demonstrated by any better feasible trace. Each objective's hit, strict
and open columns sum to 240 days or 720 individual trials. Only certified
units enter the denominator for a match rate. Random best takes the best
of three separately for each objective, a retrospective comparison.
ND counts observed nondominated policy means for the three criteria
defined above.

| Policy | Mode | Cost certified | Hits | Strict | Open | Energy certified | Hits | Strict | Open | ND |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | mean | 119 | 14 | 226 | 0 | 211 | 15 | 225 | 0 | 227 |
| Random | best | 119 | 15 | 225 | 0 | 211 | 19 | 221 | 0 | — |
| Random | trials | 357 | 44 | 676 | 0 | 633 | 51 | 669 | 0 | — |
| Immediate | mean | 119 | 78 | 161 | 1 | 211 | 125 | 115 | 0 | 175 |
| FCFS | mean | 119 | 76 | 162 | 2 | 211 | 140 | 99 | 1 | 183 |
| EDF | mean | 119 | 79 | 159 | 2 | 211 | 163 | 76 | 1 | 183 |
| LST | mean | 119 | 100 | 128 | 12 | 211 | 207 | 18 | 15 | 171 |
| PriceAware | mean | 119 | 100 | 84 | 56 | 211 | 140 | 94 | 6 | 240 |

LST repeated its earlier six-charger default-demand double optimum only
on seed 104. A better economic trace existed on the other 19 days, even
though LST matched all 17 certified delivery optima. PriceAware matched
45 of 45 certified one-charger economic optima, including nine empty days.
It matched three of three at 6x0.5 and none of the three certified days
across 6x1 and 6x3. Sparse, uneven certification limits any inference
about station size or load. PriceAware was nondominated on all 240 days,
yet often sacrificed service. Even Random was nondominated on 227 days,
illustrating the effect of a small bill and the inclusion of ties.

### Mean economic regret bounds in CU

These intervals average the day-specific lower and upper losses against
the discrete optimum. Their width represents optimization uncertainty.
Sampling uncertainty is shown separately in the paired comparison table.
Rounding can hide small differences. Only exact proof statuses certify
optimality.

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 32.47–32.48 | 1.26–1.27 | 1.26–1.27 | 1.26–1.27 | 1.26–1.27 | 0.00–0.01 |
| 1x1 | 52.31–52.36 | 2.76–2.81 | 2.76–2.81 | 2.76–2.81 | 2.76–2.81 | 0.00–0.04 |
| 1x3 | 125.54–125.70 | 7.36–7.52 | 7.36–7.52 | 7.36–7.52 | 7.36–7.52 | 0.00–0.16 |
| 2x0.5 | 69.43–69.50 | 5.53–5.60 | 3.89–3.95 | 1.65–1.72 | 1.67–1.73 | 6.43–6.49 |
| 2x1 | 141.28–141.50 | 15.33–15.56 | 11.06–11.29 | 6.81–7.03 | 6.31–6.54 | 13.85–14.07 |
| 2x3 | 248.79–249.47 | 36.01–36.70 | 37.99–38.67 | 5.76–6.45 | 3.27–3.96 | 10.38–11.06 |
| 3x0.5 | 130.15–130.41 | 13.31–13.56 | 11.03–11.29 | 7.24–7.50 | 6.45–6.71 | 7.93–8.19 |
| 3x1 | 223.86–224.55 | 43.30–43.98 | 43.96–44.65 | 15.39–16.08 | 9.90–10.58 | 20.83–21.52 |
| 3x3 | 358.00–359.72 | 64.49–66.21 | 70.65–72.37 | 20.08–21.79 | 6.41–8.13 | 28.05–29.76 |
| 6x0.5 | 268.51–269.38 | 38.89–39.77 | 27.97–28.85 | 23.39–24.26 | 21.50–22.37 | 14.92–15.80 |
| 6x1 | 523.38–525.05 | 88.34–90.00 | 101.94–103.60 | 36.86–38.53 | 19.34–21.00 | 41.86–43.53 |
| 6x3 | 762.28–773.04 | 105.71–116.46 | 131.59–142.34 | 39.47–50.23 | 6.67–17.43 | 39.35–50.10 |

### Mean delivery regret bounds in battery kWh

| Family | Random | Immediate | FCFS | EDF | LST | PriceAware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x0.5 | 7.33–7.33 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 |
| 1x1 | 11.80–11.80 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 |
| 1x3 | 27.85–27.85 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.00–0.00 | 0.01–0.01 |
| 2x0.5 | 15.93–15.93 | 0.86–0.86 | 0.47–0.47 | 0.00–0.00 | 0.00–0.00 | 1.73–1.73 |
| 2x1 | 32.41–32.42 | 2.20–2.22 | 1.19–1.20 | 0.18–0.19 | 0.04–0.06 | 3.65–3.66 |
| 2x3 | 57.33–57.44 | 7.58–7.69 | 8.16–8.27 | 0.58–0.69 | 0.04–0.14 | 2.72–2.83 |
| 3x0.5 | 29.70–29.70 | 1.59–1.59 | 1.05–1.05 | 0.13–0.13 | 0.00–0.00 | 2.13–2.13 |
| 3x1 | 51.05–51.06 | 7.75–7.76 | 8.07–8.08 | 1.40–1.42 | 0.01–0.02 | 5.56–5.57 |
| 3x3 | 82.64–82.84 | 14.02–14.22 | 15.63–15.83 | 3.74–3.94 | 0.55–0.75 | 7.58–7.78 |
| 6x0.5 | 59.21–59.21 | 3.90–3.90 | 1.54–1.54 | 0.47–0.47 | 0.00–0.00 | 4.07–4.07 |
| 6x1 | 119.40–119.46 | 16.07–16.13 | 19.53–19.59 | 4.23–4.29 | 0.09–0.15 | 11.10–11.15 |
| 6x3 | 175.93–178.06 | 22.82–24.94 | 29.10–31.23 | 8.05–10.17 | 0.51–2.64 | 10.58–12.71 |

## Visualization and examples

[dashboard.py](../src/ev_charging/evaluation/dashboard.py) builds a
self-contained HTML file. `render` assembles the family selector, summary,
timings, checks and local example links. `panel` uses `subset` and `mean`
to retrieve a family's recorded data. `label`, `fmt` and `table` shorten
names, format numbers and missing values, and build tables. `plot` maps
values to SVG coordinates with `pos`. Reward uses a family-specific
scale reaching zero and bootstrap intervals. Service uses 0–100% axes
with medians, interquartile boxes and full ranges. `tariff_chart` stacks
actual grid kWh on a common zero-based scale within a family. Check
axis labels before comparing panels. The dashboard retains every day.
Only the optional detailed links require the adjacent report folders.

- At 6x1-100 LST delivered 372.112 kWh, completed ten sessions and earned
  −1,078.712 CU. The economic projection delivered 371.692 kWh, completed
  eight and earned −1,070.961 CU. The two service measures and the
  economic objective can favor different schedules.
- At 2x3-100 EDF, LST, PriceAware and both projections tied on rational
  objectives with 114.115 kWh, two completions and −481.458 CU reward
  to display precision.
- A separate diagnostic found after execution illustrates a service loss.
  At 6x1-111 PriceAware spent 210.171 CU for 321.895 kWh. The economic
  projection spent 272.062 CU for 375.379 kWh. PriceAware's economic
  regret was bounded by 205.528–207.211 CU. This case was not one of
  the prespecified daily reports.

## Runtime and resources

The primary run took 58.006 s and the repeat 59.342 s on an Apple M3 Pro,
arm64 macOS 26.5.2 with CPython 3.12.13. Wall time uses `perf_counter`
through runtime CSV export, excluding final metadata serialization.
These are sequential observations on one machine. They depend on load,
instrumentation and scenario order and cannot establish asymptotic costs.

The first three timing columns summarize each episode's mean selection
time per interval. The last two are mean daily durations. Recording is
residual episode time after selection and simulator calls and includes
wrapper overhead.

| Policy | Episodes | Mean µs/step | Median µs/step | Max µs/step | Simulation ms/day | Recording ms/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 720 | 7.027 | 1.560 | 29.092 | 8.107 | 0.079 |
| Immediate | 240 | 33.302 | 4.253 | 310.128 | 8.174 | 0.078 |
| FCFS | 240 | 22.636 | 4.970 | 186.496 | 8.108 | 0.079 |
| EDF | 240 | 25.986 | 4.432 | 239.353 | 8.057 | 0.078 |
| LST | 240 | 34.031 | 4.798 | 307.644 | 8.083 | 0.078 |
| PriceAware | 240 | 165.001 | 10.654 | 1644.630 | 8.204 | 0.081 |

Primary stage totals in seconds were 0.030 for scenario construction,
2.015 for offline problems, 6.959 for selection, 15.587 for simulation
and 0.151 for recording. Network construction took 0.165, flow including
the solver's own audit and decoding 6.829, additional independent audits
0.501, projection 6.642 and projection replay 4.036. Search took 7.682
(7.708 including verification). Graphs had 98–128 nodes, 96–576 edges
and 0–281 augmentations each, totaling 37,164 augmentations.

| Search | States | Transitions | Search ms | Outcome |
| --- | ---: | ---: | ---: | --- |
| 1x3-101 | 1,264 | 3,682 | 31.003 | Solved |
| 2x1-101 | 9,196 | 51,880 | 438.258 | Solved |
| 3x0.5-101 | 13,654 | 200,000 | 2,047.339 | Transition cap |
| 3x1-100 | 15,224 | 200,000 | 2,063.386 | Transition cap |
| 3x3-100 | 14,583 | 200,000 | 3,102.289 | Transition cap |

Daily bundles including HTML and writes took 0.283 s, aggregation 2.285,
global validation 0.004, dashboard rendering 0.010 and main data,
validation and HTML export 0.224. The latter excludes config, runtime
and metadata writes. Timed stages do not cover every operation such as
incumbent comparisons, repeated reconciliation and row construction.

## Reproduction

Run from the repository root with the existing interpreter. Use a fresh
output path every time. The two original ignored directories are
`results/demonstrations/baseline_benchmark_v1/` and its sibling
`baseline_benchmark_v1_replay/`. Each holds 112 files. Open `report.html`
locally. A new run does not need to read either directory.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B experiments/run_baseline_benchmark.py \
  --config configs/baseline_benchmark_v1.json \
  --output results/demonstrations/baseline_benchmark_v1_reproduction
```

Both runs used revision `eb24856406438c87b6f3a0973e25a96771526e25`
with uncommitted Phase 3 work. Reproduction requires the matching code
and configuration. Check the source hashes in metadata before attributing
differences to randomness. Compare all relative filenames and bytes,
except for timing columns in `runtime.csv`, elapsed time and legitimate
provenance changes in metadata, and the runtime section of the dashboard.
In this repeat 109 files were byte-identical. Only timing varied in the
other three.

The original 183 tests and 15 new tests passed. No day was substituted.
Checks covered offers, admissions, slots, action masks, meter balances,
rewards, shortage, tariffs, bounds and denominators. No invalid actions
or grid violations occurred. Separate calculations checked 3,168 family
summaries, 10,560 within-day summaries, 1,080 paired intervals, 72 reward
intervals and 192 frequency rows. Programmatic checks reconciled the 48
dashboard plots and 16 daily bundles. All 233 prior demonstration
hashes, 30 seed-42 trajectories (2,880 actions) and 780 summary values
were preserved.

## Final technical verification

Step 3.10 repeated the frozen experiment twice in new sibling directories
under `results/demonstrations/`. The first run,
`baseline_benchmark_v1_final_review`, took 59.909 s. After the exact
certificate input check and removal of an unused dashboard import,
`baseline_benchmark_v1_final_verified` took 61.092 s. Both matched
both original runs on all deterministic results. Neither adds new days.
Of 112 files per run, 109 matched byte for byte. Differences were confined
to timing fields in the runtime CSV, the dashboard runtime section and
elapsed time in metadata, plus the two updated source hashes in the
last run. All 457 pre-review demonstration files retained their hashes.

The 198 prior tests passed before the change. A new test reproduced a
manually supplied inexact flow passing the independent audit despite a
positive excess. All 199 tests passed after the guard. The solver itself
used exact arithmetic throughout. The separate replay of the 14 reference
cases and the 80 exhaustive fixtures within the suite add no tests to
that count. The original six-charger seed-42 LST schedule still meets
both rational bounds. The PriceAware over-deferral example remains
reproducible.

Independent decoding of all 230,784 commands across 1,920 online
episodes, 480 projections and four exact trajectories reconciled slots,
power limits, rational battery gains, charges, shortfalls and completion
counts. The 48 plots, paired intervals, 1,440 policy-day rows, local
links and 16 daily report bundles passed programmatic checks. The
project owner separately confirmed visual acceptance for Phase 3.

### Empty-day sensitivity

How much do trivial ties contribute to observed hits? Removing an
empty day should remove one certified match per objective for each
policy and three per objective for Random trials. For this descriptive
check only, retain scenarios with positive admitted demand. The eleven
excluded days had no offers. Recompute each outcome from rational
trajectory scores, incumbent values and proof status. Keep repetitions
together except in the trial rows. Counts span the same twelve settings
and do not constitute independent cross-family samples.

| Policy and unit | Economic, all | Economic, nonempty | Energy, all | Energy, nonempty |
| --- | ---: | ---: | ---: | ---: |
| Random daily mean | 14/119 | 3/108 | 15/211 | 4/200 |
| Random daily best by objective | 15/119 | 4/108 | 19/211 | 8/200 |
| Random individual trials | 44/357 | 11/324 | 51/633 | 18/600 |
| Immediate | 78/119 | 67/108 | 125/211 | 114/200 |
| FCFS | 76/119 | 65/108 | 140/211 | 129/200 |
| EDF | 79/119 | 68/108 | 163/211 | 152/200 |
| LST | 100/119 | 89/108 | 207/211 | 196/200 |
| PriceAware | 100/119 | 89/108 | 140/211 | 129/200 |

Each denominator counts certified units only. Strict losses and open
outcomes in the [original table](#certified-matches-and-outcomes)
are unchanged. Together with the new matches they account for all
229 nonempty days or 687 trials per objective. The effect is especially
visible for Random, whose mean matched only three certified economic
optima on nonempty days. The frozen experiment includes every empty day.

## Limitations and future reuse

Twenty synthetic days per family give limited precision. Scenario seeds
repeat across families and overlap earlier development diagnostics.
Empty days, synthetic arrivals and tariffs, a single penalty, fixed
admission and discrete power levels affect the observed patterns.
Online policies cannot see future arrivals. Physical constraints can
force shortfalls even with hindsight. Three trials give a noisy estimate of
Random variability. Certified subsets favor easier proofs. The hindsight
solutions use unavailable future information, and relaxed allocations
are mathematical bounds. No final service threshold, fitted distribution
or held-out performance inference follows from these results.

For later approved RL evaluation, register frozen policies behind the
public interface, keep training and tuning seeds separate, and predeclare
new evaluation days, stochastic repetitions, comparable-service criteria
and budgets. Reuse the manifest, paired statistics, accounting and
offline checks. No held-out scenarios were generated here. Phase 3
implementation was complete at that checkpoint, before Phase 4 began.
