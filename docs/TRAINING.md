# Step 4.5 training and frozen evaluation

Approved infrastructure. See the [derivation and lecture pages](TABULAR_REPRESENTATION.md#step-45-episodic-training-and-frozen-evaluation)
and the [station metric definitions](MDP_FORMULATION.md#13-evaluation-metrics-and-feasibility-reference).
This is development evidence for the one-point interface. The subsequent
[investigation](TABULAR_RESULTS.md) preserves these runs and considers
separate experimental budgets, schedules and seed assignments.

## Reproducing the diagnostic

Use the repository root, the existing CPython 3.12.13 environment and a
fresh output name. The scripts use only the standard library. No model,
results directory or lecturer material is needed from another machine.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_training.py --name tabular_step45_replay
```

The recorded run used `--name tabular_step45`. The command refuses
to overwrite any existing output directory. The results remain under
the existing ignored `results/demonstrations/` directory. A name may
contain letters, digits and underscores and must be a Python identifier.

```text
tabular_step45/
    manifest.json
    q_learning/
        config.json
        training.json
        frozen.json
        policy.json
    sarsa/
        config.json
        training.json
        frozen.json
        policy.json
```

- `manifest.json` contains the command, interpreter and OS information,
  Git HEAD, SHA-256 hashes of package sources and the diagnostic script,
  policy file hashes, timing, block summaries and replay checks. HEAD
  alone does not identify uncommitted code. Retain the matching sources.
- `config.json` includes the complete training and evaluation scenario
  settings, tariff, arrivals, seed order, algorithm, rates, initial value
  and checkpoint cadence. The policy file carries the exact encoder.
- `training.json` stores ordered days. Array index zero is the first
  episode. `frozen.json` stores separate batches keyed by the number
  of completed training episodes. Actions are in interval order.
- `policy.json` stores a portable policy snapshot as described below.
  Only the last policy per algorithm is saved. Earlier batches record
  their evaluation outputs.

## Proposed seed protocol

The [Phase 3 benchmark](BASELINE_BENCHMARK.md) documents previous use
of scenario 42, stress seeds 0–19, benchmark seeds 100–119 and arrival
diagnostics covering 0–9999. Reserve that full range for development.

| Role | Permitted use | Assignment in this step |
| --- | --- | --- |
| Development | Debugging, smoke runs and implementation decisions | 0–9999 reserved, including all prior benchmark days |
| Training | Fit estimates on explicitly declared scenarios | Empty |
| Validation | Select settings on different, predeclared scenarios | Empty |
| Test | Evaluate frozen choices after protocol approval | Empty |

For a later experiment we propose enumerating unused nonnegative
scenario IDs above 9999, randomly permute the candidate pool with a
recorded independent split seed and assign prespecified counts without
replacement. Freeze one shared manifest before fitting. Keep each ID
in a single role across all demand settings and algorithms. The split
seed, pool sizes, repetitions and assignments have not been selected.
Testing validation logic with synthetic IDs generates no scenarios.

[scenarios.py](../src/ev_charging/scenarios.py) defines `Role`, the
`DEVELOPMENT` range and `SeedPartitions`. Its constructor checks every
declared assignment for duplicates, development reuse and overlap.
`_check_seeds` rejects nonintegers, mutable lists and negative integer
aliases. `check` requires membership in the named role while allowing
intentional repeats in the ordered episode sequence. Independent
manifests cannot detect each other's assignments. Retain one manifest
for the entire study.

`Scenarios` validates the one-point settings and generator profiles.
Its `public_info` property builds the contract without generating offers.
Iteration overrides the configuration template's `random_seed` with
each actual sequence ID and regenerates a fresh station. Its length in
episodes is exactly `len(days.seeds)`. Use explicit repetitions for
a larger budget. The approved generators use separate count and
vehicle-attribute streams. The behavior and evaluation policy seeds
must differ from one another and from the scenarios used in the run.
There is no shared global RNG.

Training accepts development or training sequences. Periodic evaluation
requires disjoint development days for development runs and validation
days from the same manifest for experimental training. A test role is
never accepted by the training driver. Standalone evaluation expects
the caller to provide the approved manifest and role for that analysis.
No validation or held-out test scenarios were generated in this step.

For a paired design, pass the same `Scenarios` to each policy. The same
seed has the same meaning only when the generating distributions,
station, software and tariff also match. Each baseline retains its own
reset convention. A common initial policy seed does not imply identical
draws once action sets or sampled trajectories differ.

## Running the shared driver

This example runs only development scenarios and keeps its results in
memory. The two algorithms always receive distinct tables.

```python
from dataclasses import replace

from ev_charging.scenarios import Scenarios
from ev_charging.training import Exploration, TrainingConfig, train

settings = TrainingConfig(
    algorithm="q_learning",
    days=Scenarios((100, 101, 102)),
    evaluation=Scenarios((108, 109)),
    evaluate_every=2,
    policy_seed=7,
    evaluation_seed=23,
    learning_rate=0.2,
    discount_factor=1.0,
    exploration=Exploration("linear", 0.6, 0.1),
)
q_run = train(settings)
sarsa_run = train(replace(settings, algorithm="sarsa"))
assert q_run.model.table is not sarsa_run.model.table
assert q_run.model.visits.total() == 288
assert tuple(sarsa_run.evaluations) == (2, 3)
```

[training.py](../src/ev_charging/training.py) defines the following API.

- `Exploration(kind, start, floor=0, retention=None)` validates the
  schedule. Examples are `Exploration("constant", 0.3)`,
  `Exploration("linear", 0.6, 0.1)` and
  `Exploration("exponential", 0.6, 0.1, 0.95)`.
  `at(index, budget)` follows the zero-based formulas in the mathematical
  document. Only exponential schedules accept retention.
- `TrainingConfig` validates the algorithm, rate, discount, initial value,
  policy seeds, roles, sample overlap and evaluation cadence. Set the
  simulation discount and learning discount to the same value. The
  default simulator uses one. Epsilon and alpha are diagnostic inputs.
- `train(config, encoder=...)` creates a fresh table and one behavior
  stream. The optional encoder must match the public settings. Omit it
  for the provisional Step 4.1 bins. The driver's `states` set and the
  model's `visits` counter persist across episodes. With evaluation
  scenarios provided, probe every positive `evaluate_every` completed
  episodes and at the end, once. An omitted cadence means end only.
  Without evaluation scenarios no frozen rollouts run.
- `_learn_day` resets only the station. Its local `select` times a public
  policy call. Each transition records the observed reward, command,
  meters and cumulative totals. Q-learning updates before choosing the
  next command. SARSA chooses the next command exactly once before
  updating and executes it next, including across shared keys. Neither
  updater selects a terminal action. Both consume the reward unchanged.
  Each successful update increments the visit counter and contributes
  one absolute TD error. Errors abort the run. No days are replaced.
- `TrainingRun` contains the input configuration, model, training
  `history`, separate `evaluations` and elapsed `training_seconds`.
  The active table is mutable. Use a new run for each independent fit.

The additions to [action_values.py](../src/ev_charging/agents/action_values.py)
are a read-only `initial_value`, the `entries()` iterator over explicit
assignments, and validated `set_epsilon` on the policy. Changing epsilon
leaves all estimates and the existing random stream intact.

## Frozen decisions and metrics

[evaluation/frozen.py](../src/ev_charging/evaluation/frozen.py) defines
`check_compatibility` for public dynamics, full tariff, catalogue and
discount. `evaluate_frozen(model, days, seed=...)` starts a new greedy
tie stream for each batch. Using the same seed at each checkpoint
controls one source of variation. The stream runs continuously within
the batch. `evaluate_baseline(policy, days)` resets the supplied baseline
per day as in Phase 3. Both use `_evaluate`, a timing wrapper around
the public selector and the existing [recorder](../src/ev_charging/recording.py).
The frozen path never calls a learner or stores an unseen pair.

`episode_record` requires the full horizon, legal IDs and all five
existing physical and economic audits. It uses `summarize` unchanged.
Each `Episode` contains the actual scenario seed, permanent action IDs,
metrics and timings. Timings are excluded from deterministic equality.

| Stored measurements | Interpretation |
| --- | --- |
| `cumulative_reward`, `discounted_return`, `electricity_cost` | CU per day, undiscounted station reward and separately calculated discounted objective |
| `grid_energy_kwh`, `battery_gain_kwh`, `loss_kwh` | Metered grid, delivered battery and loss energy |
| `admitted_requested_kwh`, `rejected_requested_kwh`, `offered_requested_kwh` | Battery demand by population |
| `unmet_kwh`, `all_offer_unmet_kwh` | Admitted shortage and shortage including rejected demand |
| Counts, completion, fulfillment, rejection and cost ratios | Phase 3 populations and denominators. Undefined ratios are null. Empty days keep their zero sums. |
| `peak_instantaneous_kw`, `peak_average_kw`, violations and excess | Two physical peaks and recorder constraint checks |
| `transitions`, `updates`, `epsilon` | Day length, successful writes and policy exploration probability where applicable |
| `mean_abs_td`, `max_abs_td`, `updated_pairs` | Day-level absolute TD summaries in CU and distinct executed pairs |
| `visited_states`, `visited_pairs`, `stored_states`, `stored_pairs` | Cumulative training counts. Equal for fresh runs with one write per decision, conceptually distinct. |
| `unseen_state_visits`, `unseen_pair_visits` | Frozen decision counts relative to positive training visits. Unseen pairs include those in unseen states. |

Use monotonic wall time without a dedicated warm-up. Training time
includes setup, scenario generation, rollouts and checks, subtracting
frozen batches. Day runtime covers reset through rollout recording
before the summary audit, excluding scenario construction. Selection
seconds are the cumulative time in policy calls. Divide by decisions
for seconds per decision. Timing varies with system load and is
excluded from reproducibility claims.

## Policy file contract

[agents/model.py](../src/ev_charging/agents/model.py) defines the
`Algorithm` names, `Pair` keys and `TabularModel` with algorithm,
discount, sparse table and executed-pair counts. `save_model` exclusively
creates a JSON file with format `ev_charging.tabular.v1`. The encoder
record contains all bin edges, clock width, published prices, constraints,
efficiency, interval duration, shortage penalty and ordered commands.
Every explicit assignment is a four-element array of state fields,
permanent ID, estimate and visit count. Explicit defaults are preserved.

`load_model` parses data without executing code. `_unique` rejects
duplicate fields. `_encoder` rebuilds immutable tuples and validates
settings. `_index` and `_check_state` check discrete domains, price-clock
pairs and occupancy sentinels. `_decode` rejects unsupported schemas,
duplicate entries, invalid action IDs, impossible visited columns and
nonfinite estimates. Pass `encoder=` and `discount_factor=` to require
the expected partition and objective. Structural checks cannot prove
physical reachability of every manually supplied row or authenticate
a file. Compare the policy hash with a trusted manifest.

A saved policy supports inference with a separately seeded evaluator.
It does not include a resumable training state. The behavior generator
state, pending decision and schedule position are absent.

## Development diagnostic results

**Question.** Can the shared driver reproduce each trajectory and
policy, preserve the algorithm-specific action order and evaluate
without influencing learning? We expect exact agreement of daily
actions, metrics, final estimates and visits across repeats, with
one write per training step and zero evaluation writes.

**Method.** [check_training.py](../tests/check_training.py) fixes
`DAYS` at seeds 100–107 repeated three times in order and `PROBES`
at 108–111. `BLOCK` is eight completed episodes. Keep the approved
one-point settings, default synthetic generator, zero initial values,
discount 1 and penalty 5. Diagnostic alpha is 0.2. Epsilon decreases
linearly from 0.6 to 0.1 over 24 days. Use behavior seed 7 and greedy
tie seed 23. The hardware and software record is Darwin 25.5.0,
arm64, CPython 3.12.13. No tuning or held-out testing occurred.

For each algorithm, `smoke` runs the same configuration twice and
once without periodic evaluation. `verify_model` compares every
explicit entry, visit count and model setting. Compare both full
training histories and all paired frozen batches, excluding timing.
Reload the final file and repeat the last frozen batch. `describe`
computes full-day means and pooled service fractions. `write_json`
creates strict output files and `main` records the reproduction
command and source identifiers.

**Diagnostic learning curve.** Training returns and absolute TD errors
are means for the preceding eight days. Each frozen point averages the
same four development days. Returns and TD errors are in CU. State and
pair counts are cumulative. Unseen counts are visits out of 384 frozen
decisions, shown as states / pairs.

| Method | Episodes | Last epsilon | Training return | Mean absolute TD | Visited states / pairs | Frozen return | Frozen unseen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning | 8 | 0.448 | −214.72 | 2.237 | 262 / 267 | −136.63 | 74 / 98 |
| Q-learning | 16 | 0.274 | −228.32 | 2.354 | 298 / 404 | −142.79 | 75 / 91 |
| Q-learning | 24 | 0.100 | −230.04 | 2.393 | 336 / 523 | −152.82 | 72 / 85 |
| SARSA | 8 | 0.448 | −214.72 | 2.237 | 262 / 267 | −136.63 | 74 / 98 |
| SARSA | 16 | 0.274 | −228.32 | 2.378 | 298 / 404 | −141.22 | 73 / 90 |
| SARSA | 24 | 0.100 | −226.47 | 2.360 | 337 / 525 | −151.29 | 71 / 86 |

**Service and cost.** Return, bill and admitted unmet battery kWh
are daily means. Fulfillment pools delivered and requested admitted
energy. Completion counts use admitted sessions. Frozen refers only
to the batch after episode 24.

| Method | Days | Return CU | Bill CU | Unmet kWh | Fulfillment | Completed | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning training | 24 | −224.36 | 16.34 | 41.60 | 34.14% | 4/42 | 6 |
| SARSA training | 24 | −223.17 | 16.52 | 41.33 | 34.57% | 4/42 | 6 |
| Q-learning frozen | 4 | −152.82 | 20.60 | 26.44 | 50.58% | 1/6 | 3 |
| SARSA frozen | 4 | −151.29 | 20.70 | 26.12 | 51.19% | 1/6 | 3 |

Each primary run made 2,304 updates. All three occurrences of empty
day 102 were included. Their completion and fulfillment ratios were
undefined. All 1,152 frozen decisions per primary run were read-only.
There were zero capacity violations. Repeats, evaluation-disabled
training and reloaded greedy decisions matched as specified.

| Method | Training seconds | Repeat seconds | Without probes, seconds |
| --- | ---: | ---: | ---: |
| Q-learning | 0.06064 | 0.05995 | 0.06160 |
| SARSA | 0.05973 | 0.05964 | 0.05987 |

**Interpretation.** Frozen returns decreased at successive checks for
both algorithms. From episode 8 to 24 mean bills fell from 24.00 CU
to 20.60 and 20.70 CU, but daily admitted shortages rose from 22.53
to 26.44 and 26.12 kWh respectively. More than one fifth of final
frozen decisions still used unseen pairs. Sparse visits and optimistic
initialization are possible contributors. This diagnostic cannot
isolate causes. There are only eight distinct training days, four
probe days and one behavior seed. Replays check correctness and provide
no independent replications. These figures cannot establish a
ranking, generalization, convergence or acceptable service.

**Regression.** The initial 267 tests passed. All 286 passed after
adding 19 tests. [test_training.py](../tests/test_training.py) uses
`settings` for a small development fixture. `DesignTests` covers
schedules, invalid settings, role allocation and RNG continuity.
`TrainingTests` verifies both algorithms, counts, empty days, independent
runs, recorded action order, the Step 4.4 reference driver, station
replay, unseen visits and frozen invariance. The local selection and
update wrappers record event order. [test_model.py](../tests/test_model.py)
uses `ModelTests.setUp` for isolated files and a custom encoder.
Tests cover full round trips, mismatched objectives and encoders,
duplicate keys, broken schemas and malformed estimates.
