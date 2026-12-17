# Step 5.6 · Training and frozen evaluation

## Protocol before the pilots

**Question.** Can both masked agents learn, persist, restore and reproduce
their measurements without leaking validation data into learning?
Expect finite losses and gradients, changed online weights, no capacity
violations, identical frozen action sequences and scientific records
after restoration, and unchanged model and policy state during evaluation.
No requirement concerns relative performance. No winner will be selected.

Use the [Step 5.4E and 5.5 equations](DEEP_CONTROL.md), grounded in
Lecture 6 pp. 7, 23, 29, 31, Lecture 7 pp. 14, 24, 36, 43, 45–46 and
Lecture 8 pp. 11 and 16–20. Training uses epsilon-greedy behavior and
replay. Frozen evaluation sets epsilon to zero and draws uniformly
among exact maximizers using a fresh evaluation generator for each day.
Each day's stream is a deterministic function of the evaluation seed,
role and day so evaluations at different checkpoints begin aligned.
No evaluation transition enters replay. No validation-dependent changes
to parameters, exploration or schedules are allowed.

Use two chargers with an 11 kW cap, 28 exact features, nine permanent
outputs and (128,128) ReLU. Hold the simulator, demand generator,
default published tariff, gamma 1, penalty 5 and Step 5.4F learner
settings fixed. Use master 5405, run 0. Fit once per algorithm on
60000–60003, in order. Write the online model after each training day.
Score 70000 and 70001 at every checkpoint and the separate development
days 42 and 117 at the final checkpoint. These are infrastructure
validation fixtures, exhausted for future independent performance claims.
They occupy positive allow-lists for training (60000–69999), validation
(70000–79999) and development (0–9999). No Phase 4 study or comparison
block can be requested. The Phase 6 reserve remains sealed.

Repeat both fits from scratch and compare serialized parameters, all
actions, metrics and learning diagnostics exactly. This is 16 training
days and 40 evaluation days across four fits, plus frozen reload checks.
Use the [approved population definitions](MDP_FORMULATION.md) for billed
cost, delivered energy, unmet kWh, fulfillment and completion. Admitted
and all-offer rates are separate. Undefined ratios remain null. A
validation curve point is the arithmetic mean across fixed validation
days of the day's metric, excluding nulls with counts retained. Training
points are single days with changing policies. These are descriptive
curves. Four days and one initialization cannot estimate learning quality
or support comparisons, tuning, uncertainty estimates or early stopping.

## Implementation

- [deep_training.py](../src/ev_charging/deep_training.py) defines Pilot,
  which binds DQNConfig, algorithm and three immutable partitions. parse
  reconstructs the validated settings and spec derives the trusted model
  dimensions and initialization. contract records the station parameters,
  encoder version, action ordering, full tariff and generator settings.
  fingerprint pins the command's static source closure, Python and exact
  optional packages through the existing provenance verifier.
- fit constructs one learner per fit, continuing its optimizer, decision
  and target-copy counters, replay and RNGs across days. It stores one
  policy after every day. Validation and the final development review
  use frozen_check, which compares live parameters, counts, epsilon and
  policy RNG state before and after scoring. means reports the number
  of defined days and omissions alongside each equally weighted mean.
- [deep_frozen.py](../src/ev_charging/evaluation/deep_frozen.py) stores
  frozen policy identity as an immutable spec, JSON string, SHA-256 and
  evaluation seed. restore verifies the digest and architecture before
  creating detached weights. evaluate receives no learner reference.
  Its local choose function reads public settings, features and masks
  only. It resets its own per-day generator, tracks exact and near ties,
  uses no-grad and verifies unchanged parameter text and absent gradients
  after scoring. Reuse of the established recording checks preserves
  session denominators including rejected offers.
- canonical rejects NaN and infinity. save uses exclusive writes.
  checkpoint_name maps a completed day to a fixed basename. A successful
  run publishes manifest.json last. An update failure produces a separate
  failure record and stops. Treat any directory without a valid manifest
  as incomplete. verify requires an externally retained manifest digest,
  verifies provenance, settings, all listed hashes and filenames, restores
  every validation checkpoint and replays the final development checks.
  The SHA-256 pins protect against accidental changes. A digest received
  together with unknown files cannot by itself establish authorship.
- [The CLI](../experiments/run_deep_pilot.py) sets deterministic CPU
  execution, isolates output names and supports creation or verification.
  report renders independent panels, with curve drawing day-indexed SVG
  polylines, point tooltips, daily values and missing-data gaps. Curves
  have separate scales. Diagnostic panels average updates within a day.
  Each report is standalone with no network requests.
- [The tests](../tests/test_deep_training.py) cover configuration, seed
  roles, missing rates, policy immutability, evaluation isolation, day
  ordering, repeatability, both pipelines, wrong digests, corrupt files
  and failure publication. Tests use their own temporary directories.

### Checkpoint boundary

Checkpoints restore a frozen policy for inference at a specific day.
They contain no pickled objects or mutable optimizer/replay state. To
reconstruct **training** state, rerun the deterministic ordered prefix
from initialization. Direct mid-fit continuation is outside this checkpoint.
Separate timing.json contains performance samples. curves.json records
the training actions and metrics, exploration endpoints, near ties,
replay occupancy, every update and validation actions and metrics. It
also retains the final development results. Each update includes loss,
signed and absolute TD errors, gradient norm, Q and target magnitudes,
replay occupancy and hard-copy flag. Double bootstrap tie counts are
cumulative. No scientific record depends on time.

## Reproduction

From the repository root use the [existing isolated setup](PYTORCH_ENVIRONMENT.md).
The following examples need fresh output names. Existing runs are never
overwritten. Creation automatically checks the result by reloading it.
Keep the printed manifest SHA-256 separately.

```sh
PYTHONPATH=src .venv-torch/bin/python -B -m experiments.run_deep_pilot --name repeat_dqn --algorithm dqn
PYTHONPATH=src .venv-torch/bin/python -B -m experiments.run_deep_pilot --name repeat_double --algorithm double_dqn
```

To vary settings for another approved run, supply `--settings settings.json`
in place of `--algorithm`. The complete input schema is the manifest's
`pilot` object. It includes training, validation and development ID arrays,
algorithm and an agent object. Use hidden = [] for a linear control,
huber_delta = null for half-square, and exploration kind constant,
linear or exponential with retention only for exponential. The full
configuration, including a custom input's resolved values, is in the
manifest. No external config file is needed for the two default pilots.

The exact local checks for the first two fits are:

```sh
PYTHONPATH=src .venv-torch/bin/python -B -m experiments.run_deep_pilot --name 56_dqn_a --verify d1714d62797862f50e6a62a8826359418513433292c06798ae1eb7880108d3a0
PYTHONPATH=src .venv-torch/bin/python -B -m experiments.run_deep_pilot --name 56_double_dqn_a --verify 6724e4d912c8c8e202107e8be94b34008be4aa9f7c4f2a4ccb271b621a0c9a26
```

Open report.html locally under `results/demonstrations/deep_56_dqn_a/`
and `results/demonstrations/deep_56_double_dqn_a/`. Replicates use
the suffix b. These files are intentionally ignored, so another checkout
must regenerate them. The original digests include the original timing
file and do not apply to fresh runs.

## Recorded results

All four fits completed with 384 training decisions, 89 optimizer
updates, 11 target copies and 384 replay entries **per fit**. Each used
the same initialization and matched exogenous IDs. Each algorithm's four
policy files, curves.json and report.html were byte-identical across
its two fresh processes. Source verification covered 39 modules per fit.
Each original run also passed standalone digest verification. All
restored frozen actions, metrics, tie counts and curve means matched.
The reports each contained 16 SVGs and eight expandable sections.
No manual browser acceptance is claimed.

### Training and validation curves

Return in CU. Training days have different arrivals. Validation points
reuse the same two days. All observed intervals respected capacity.

| Day | DQN training | DQN validation mean | Double training | Double validation mean |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −253.986 | −415.205 | −253.986 | −415.205 |
| 2 | −953.577 | −415.205 | −953.577 | −415.205 |
| 3 | −388.254 | −415.205 | −382.547 | −415.205 |
| 4 | −578.239 | −395.233 | −607.183 | −395.233 |

| Agent and final pool | Bill CU | Battery kWh | Unmet kWh | Mean fulfillment | Completed/admitted | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN validation | 2.8875 | 4.5719 | 78.4691 | 4.72% | 0/6 | 0 |
| Double validation | 2.8875 | 4.5719 | 78.4691 | 4.72% | 0/6 | 0 |
| DQN development | 8.6625 | 13.7156 | 130.7661 | 9.54% | 0/9 | 0 |
| Double development | 7.8375 | 12.4094 | 132.0723 | 8.59% | 0/9 | 0 |

Bill and energy are daily means. Fulfillment averages daily admitted
fractions. Completion counts and violations are totals. No offers were
rejected in these evaluation pools. Development mean returns were
−662.493 and −668.199 CU, respectively. No admitted session completed
in the pilot training days either. Both frozen agents chose idle on all
early validation intervals. Replaying their actions showed 23 and 57
opportunities for non-idle charging on the two days at each checkpoint.
At day four the agents charged on zero and seven intervals respectively
across those validation days. Zero early bills reflected unserved
demand. Identical aggregate validation curves do not imply identical
models, a tie in performance, convergence or useful scheduling.

### Diagnostics and limitations

| Algorithm | Mean loss | Mean TD | Mean absolute TD | Peak absolute TD | Mean norm | Peak norm | Peak absolute Q | Peak absolute target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | 3.49465 | −3.48354 | 3.57376 | 220.493 | 0.57217 | 2.06342 | 4.43226 | 221.099 |
| Double DQN | 3.50148 | −3.48999 | 3.58277 | 220.477 | 0.56993 | 1.93566 | 4.49811 | 221.128 |

The scale gap between rare targets and predictions warrants future
investigation. No nonfinite updates occurred. No Double DQN bootstrap
ties or flagged near ties were recorded. The first DQN run took 0.148 s
for the four training episodes and 0.271 s for validation including
snapshot checks. Double DQN took 0.158 s and 0.268 s respectively.
Repeats took 0.145/0.276 s and 0.158/0.276 s. These sums exclude process
startup, initial learner construction, checkpoint writes, development
scoring and final reload. Use Step 5.4F for component timing. The
bounded infrastructure gate passed. Service was poor. No algorithm,
optimizer, architecture or exploration schedule is recommended from
these observations.
