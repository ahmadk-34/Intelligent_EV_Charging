# Phase 5 · Balanced study stop record

**17 December 2026, Step 5.7B.** The [locked protocol](DEEP_RL_STUDY.md)
requires a pause on absolute Q, absolute TD error or gradient norm over
100,000. The eighth finalist attempt crossed the Q threshold. All
screening results and the incomplete finalist evidence are retained.
There is no selected configuration, no confirmation sample and no
Step 5.8 comparison. The Phase 6 reserve remains sealed.

## Failure and interpretation

Double DQN C06, two chargers, second repetition (j = 1), master 5707,
run 101. Training day 418 of 512 used ID 61629 in the block starting at
61212. C06 changes only batch size from 16 to 32. The learner used
28 inputs, two 128-unit ReLU layers, 9 outputs, Adam 0.001, Huber 1,
512 replay entries, warm-up 32, update every 4 decisions and sync every
8 updates. Exploration fell from 0.8 to 0.1 over 192 decisions.
The physical model, nominal demand, γ = 1 and λ = 5 were fixed.

| Maximum recorded during the triggering day | Value |
| --- | ---: |
| Absolute Q, all output columns | 100282.443089 |
| Absolute TD error, sampled actions | 61876.647496 |
| Absolute target | 100229.450170 |
| Parameter gradient norm | 3210.802507 |

These are maxima over a day of minibatches. They need not occur on
the same row or update. The guard checks all raw outputs after each
training day. The target maximum is diagnostic. The Q maximum independently
triggered the stop. No inference about the sign, command feasibility or
exact first crossing follows from absolute maxima. The alarm indicates
unstable value scale, without proving mathematical divergence.

Lecture 6 pp. 7 and 23 motivate exploratory behavior and off-policy TD
control. Lecture 7 pp. 14 and 24 cover function approximation and action-out
values. For a live transition Double DQN uses

$$
a^*\in\arg\max_{a\in F(s')} Q_\theta(s',a),\qquad
y=r+\gamma Q_{\bar\theta}(s',a^*).
$$

The target is just r at termination. Selection and evaluation use
different weights but remain correlated through hard copies. This can
reduce maximization bias without bounding output magnitude (Lecture 8
pp. 19–20). With delayed departure costs, errors in a continuation
estimate can influence several preceding decisions. Uniform replay
changes the training distribution and reuses older trajectories
(Lecture 7 p. 43 and Lecture 8 p. 17). A Huber derivative clipped at 1
bounds each output derivative. Multiplication by the network Jacobian
can still yield large parameter gradients. Our batch size and threshold
are engineering choices. Approximation, bootstrapping and off-policy
sampling form the deadly triad (Lecture 7 p. 36 and Lecture 8 p. 18).
These are possible mechanisms. The evidence cannot attribute the
failure to one mechanism or to batch size. Joint output width grows
as 3 to the power of station size, but this alarm occurred with only
nine outputs.

The failed attempt directory is
`results/demonstrations/deep_balanced/finalist-double_dqn-C06-2-1/8c8ffe63ee0345ad891cf05196ca3d49/`.
It contains settings, ordered days, the day-256 frozen policy and
the failure message. The runner accumulates daily metrics and validation
rows in memory until a fit succeeds. The failed fit therefore has no
persisted daily trajectory, final model or completion manifest. The
midpoint policy cannot resume optimizer, target, replay and RNG state.
No retry or seed replacement occurred. Do not treat this as a machine
interruption or silently drop this candidate. A protocol amendment
requires review before continuing.

## Complete screening

Two matched training blocks × two station sizes × 14 configurations ×
two algorithms. Each fit used 192 training days and 16 nominal validation
days at 96 and 192. Score is final mean return in CU per charger per day,
equally weighting sizes and repetitions. SD is across two matched block
scores. F is pooled admitted energy fulfillment in percent. All candidates
met the screen eligibility rule. Bold scores advanced under the locked
rule. These adaptive screening scores do not estimate independent performance.

| Setting | DQN score | SD | F | Double score | SD | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C00 reference | −223.256 | 2.488 | 49.43 | **−199.623** | 6.317 | 58.01 |
| C01 Adam 0.0003 | **−196.115** | 2.027 | 58.04 | **−197.669** | 7.299 | 57.53 |
| C02 longer decay | −215.522 | 4.958 | 52.04 | −212.173 | 13.694 | 54.03 |
| C03 constant 0.30 | −209.156 | 20.080 | 54.09 | −226.520 | 18.597 | 48.25 |
| C04 Huber 10 | −256.900 | 12.465 | 40.03 | −210.667 | 23.149 | 53.64 |
| C05 replay 4096, warm-up 128 | **−203.417** | 13.085 | 55.97 | −203.872 | 24.081 | 55.33 |
| C06 batch 32 | −206.945 | 9.177 | 54.14 | **−197.526** | 5.621 | 57.20 |
| C07 sync 32 | −317.208 | 46.181 | 25.41 | −255.492 | 8.056 | 45.34 |
| C08 two 64-unit layers | **−206.801** | 9.440 | 55.42 | −233.632 | 23.942 | 47.33 |
| C09 half-squared | −234.264 | 15.099 | 46.90 | −209.410 | 13.523 | 54.74 |
| C10 update every 8 | −228.522 | 15.926 | 49.45 | −219.850 | 4.827 | 50.81 |
| C11 SGD 0.001 | −286.247 | 32.252 | 34.87 | −287.420 | 0.376 | 32.99 |
| C12 Adam 0.003 | −242.789 | 21.268 | 42.27 | −222.041 | 21.241 | 49.96 |
| C13 warm-up 128 | −226.531 | 6.967 | 48.06 | −208.657 | 13.730 | 54.29 |

Double C06 led C01 by only 0.143 CU per charger per day. DQN C08
advanced ahead of C06 by 0.144. The two-block dispersions preclude
strong claims about these small separations.

## Incomplete finalist panel

Seven completed two-charger fits on fresh blocks. Each half and final
score averages 32 matched validation days in CU per station per day.
Bill is CU/day. F and C are daily admitted fulfillment and completion
percentages. Shortage is battery kWh/day. Seconds include verification.
Rows are in execution order. The three-charger panel did not start.

| Agent | j | Half | Final | Bill | F | C | Shortage | Peak absolute Q | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN C01 | 0 | −240.69 | −260.26 | 78.96 | 74.8 | 53.9 | 36.26 | 679 | 21.47 |
| Double C06 | 0 | −342.66 | −401.61 | 36.84 | 48.4 | 26.1 | 72.96 | 3858 | 24.84 |
| DQN C05 | 0 | −327.69 | −330.66 | 60.40 | 62.5 | 58.2 | 54.05 | 387 | 21.72 |
| Double C01 | 0 | −249.22 | −249.24 | 80.70 | 76.5 | 61.3 | 33.71 | 721 | 23.06 |
| DQN C08 | 0 | −290.60 | −282.50 | 74.00 | 71.1 | 54.3 | 41.70 | 5094 | 18.28 |
| Double C00 | 0 | −285.62 | −345.44 | 63.21 | 61.7 | 38.4 | 56.45 | 14870 | 22.99 |
| DQN C01 | 1 | −242.85 | −342.47 | 60.79 | 59.9 | 55.0 | 56.33 | 664 | 21.18 |
| Double C06 | 1 | — | Failed | — | — | — | — | 100282 | — |

Six of seven completed rows had lower final reward than midpoint reward.
C06's low bill in repetition zero accompanied severe shortage. C00 also
exhibited elevated absolute Q in its completed Double fit. The partial
panel cannot support a finalist ranking, a causal interpretation, a bill
savings claim or the planned paired confirmation intervals.

## Evidence and verification

The study ran serially under CPython 3.12.13 and PyTorch 2.15.0.
The ledger charged 1192.33 seconds through the stop and 1221.57 seconds
including the independent artifact checks and full regressions. The
study directory held 147716482 bytes. Peak training RSS was 307511296
bytes. The resource limits did not cause the stop.

* 120 attempts, 119 completed, one failed, 28 finalist jobs unstarted.
  25088 completed-fit training days plus 418 days in the failed attempt.
  582471 updates and 4032 frozen evaluation days in completed fits,
  excluding the duplicate replay pass. No confirmation or baseline runs.
* Every completed fit reloaded both models and repeated all scored days,
  checking equality and immutable policy state. Post-stop checks verified
  42 source modules, all 119 manifests and 476 bound artifacts, restored
  238 models, checked day order, pairing and energy and reward accounting,
  and independently recomputed both algorithms' screening scores and SDs.
  No capacity violations in those records. The failed attempt cannot be
  audited to the same coverage.
* The two suites discovered 558 tests each. Core passed 489 with 69 skips.
  PyTorch passed 558. Synthetic bootstrap tests do not constitute a
  study bootstrap. The report template passed a JavaScript syntax check.
  No complete comparative report exists and browser acceptance is pending.
* CPU runtime and artifact usage above cover measured sessions in the
  study ledger. Existing production sources, historical evidence, academic
  files and virtual environments matched their pre-run aggregate digest.

### SHA-256 register

| Evidence | Digest |
| --- | --- |
| DEEP_RL_STUDY.md | `aa1ac96cb449b08d0a8804ca22bed9af03d5600b2cd11fca93a06947957609ac` |
| Protocol, source and allocation manifest | `11db14690aab8370ebb78f490f58d830997df831f07a0737e34015fc795e7777` |
| Screen jobs | `1885760d96cca8760316c5f3a5b870de3e200d5eba17884cd18b84d22abe9194` |
| Screen outcomes and advancement | `ae7a18f522c9be4624cb1d251de6a80c86c0a8f46aae11a8e018b690b9bdbabe` |
| Finalist jobs | `78358817308c5174b7add534613293830f41aedf5380a8f0c25ea94972c2d4d1` |
| Failed attempt message | `f867bbde3cb5480a8673127a45763a2f7fce29587af0847984ba31c1e090909e` |
| Failed attempt midpoint model, hashed after stop | `8b61311d56e7768a84804a2ba3e133ce25052f066a17597e44fcdc746328cffc` |

### Components and reproduction boundary

* `experiments/balanced_plan.py` defines Job, settings, ordered blocks,
  counts, eligibility and advancement. Job.describe binds the actual
  settings and stream assignments to the job ID.
* `experiments/balanced_scoring.py` checks scenario membership before
  generation, meters public policy decisions and scores immutable panels.
* `experiments/balanced_run.py` pins sources, publishes exclusive locks,
  meters attempts and cumulative time, checks learner identity, runs fits
  and verifies records. The original invocation was
  `PYTHONPATH=src .venv-torch/bin/python -B -m experiments.balanced_run`.
  Do not restart a failed scientific job. The runner refuses automatic
  reuse of failed attempts. Preserve the entire ignored study directory.
* `experiments/balanced_stats.py` implements paired weights, ratios,
  intervals and historical sensitivity checks. `balanced_analysis.py`
  and `balanced_report.py` contain downstream verification, hindsight,
  aggregation and standalone rendering code prepared during training.
  These have not been validated end to end against a completed study.
* `tests/test_balanced.py` covers the plan, selection, provenance locks,
  demand adapter and frozen scoring. `tests/test_balanced_stats.py` checks
  weighted resampling against direct synthetic draws, undefined values,
  pooled rates and the service rule.

Read-only verification from the repository root:

```sh
shasum -a 256 docs/DEEP_RL_STUDY.md results/demonstrations/deep_balanced/*.json
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv-torch/bin/python -B -m unittest discover -s tests -v
```
