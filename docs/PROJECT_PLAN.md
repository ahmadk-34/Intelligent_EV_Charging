# Development phases

Phases 0–4 are complete and committed. The [Phase 4 summary](PHASE4_SUMMARY.md)
documents the accepted checkpoint `e608d873`. Phase 5 execution and analysis
through Step 5.8 are complete. Scientific, technical and Safari approval
of the [checkpoint](PHASE5_SUMMARY.md) remains pending.
The 256 reserved scenario IDs are allocated to the Phase 6 held-out
evaluation. The remaining Phase 6 protocol, including the calibrated
service margin, must be fixed before that pool is touched.

The [approved Phase 1 formulation](MDP_FORMULATION.md) and its worked cases
provide the specification for Phase 2.
Steps 2.1 and 2.2 implement validated configuration and single-vehicle charging
physics with standard-library unit tests. Step 2.3 implements and tests the
[deterministic one-point environment](DECISIONS.md) with supplied sessions
and prices, action validation, metering, departure penalties, and replay.
Steps 2.4 and 2.5 add [synthetic daily inputs](DECISIONS.md#steps-24-and-25--synthetic-daily-inputs).
Tests cover tariff boundaries, seeded Poisson offers, and
full-day one-point replay. A separate diagnostic compares daily counts
with their theoretical distribution.

Step 2.6 established the [shared station environment](DECISIONS.md#step-26--shared-station-environment).
Verification covers joint action masks, simultaneous delivery,
slot assignment, departure accounting and seeded replay at 1, 2, 3 and 6
points.

Steps 2.7 and 2.8 add the [policy interface](ENVIRONMENT_INTERFACE.md),
stable action conversions and indexed execution. [Verification](../tests/README.md)
covers lifecycle boundaries, seeded physical and accounting checks, paired
admissions and timing diagnostics.

Step 2.9 implements [simulation recording and offline reports](SIMULATION_DEMONSTRATION.md).
Step 2.10 completed the technical review. All 91 automated tests passed.
All 480 stress episodes (240 primary and 240 paired) passed invariant
checks across 46,080 transitions, with zero admission mismatches.
All 18 demonstration files reproduced byte for byte. The project owner
visually inspected and accepted all three HTML reports in Safari. The
six-charger report also passed independent Chromium inspection at desktop
and mobile widths.

### Phase 3 completion

Steps 3.1 and 3.2 are approved. The
[scheduling contract and random feasible policy](BASELINE_POLICIES.md)
use the Phase 2 observations, permanent action indices and recorder.
The five development days check replay and constraint handling.
Steps 3.3 and 3.4 are approved. The
[deterministic policies](BASELINE_POLICIES.md#deterministic-policies)
allocate power by immediate battery gain or arrival priority. A preliminary
paired replay checks service, cost, physical bounds and runtime.

Steps 3.5 and 3.6 are approved. The
[deadline-aware policies](BASELINE_POLICIES.md#deadline-aware-policies)
prioritize either earliest departure or least continuous slack.
Five-policy development runs check matched admissions, service, cost
and changing urgency.

Step 3.7 is approved. The
[price-aware policy](BASELINE_POLICIES.md#price-aware-scheduling)
estimates future costs separately for each connected vehicle. The
[six-policy replay](BASELINE_POLICIES.md#six-policy-development-replay)
checks tariff use, service and shared-capacity conflicts.

Step 3.8 is approved. The
[privileged offline references](OFFLINE_OPTIMIZATION.md) bound and verify
economic cost and maximum delivery separately.

Step 3.9 is approved. The [development benchmark](BASELINE_BENCHMARK.md)
evaluated 240 scenarios across 12 families. All 1,920 online episodes
and 184,320 online transitions passed verification. All 480 continuous
flow optimizations were certified and all 480 executable offline
projections passed replay. Discrete optimality remains unresolved on
121 days for cost and 29 days for maximum delivery.

Step 3.10 is approved. All six online policies and the offline optimization
package passed final technical verification. All 199 tests passed,
including the flow certificate regression. The two original runs and
both [review runs](BASELINE_BENCHMARK.md#final-technical-verification)
produced identical deterministic scientific results. The project owner
provided visual acceptance. Phase 3 implementation is complete.

### Phase 4 progress

Step 4.1 is approved as a provisional experimental representation.
The [mathematical foundations](TABULAR_REPRESENTATION.md) explain the
one-charger partition, aliasing examples, permanent action columns and
storage bounds. The bin definitions are candidates for later validation.

[Step 4.2](TABULAR_REPRESENTATION.md#step-42-action-values-and-masked-selection)
is approved. The sparse table and
seeded policy use live feasible IDs. All 238 tests passed, including 17
new checks of storage, selection and station integration.

[Step 4.3](TABULAR_REPRESENTATION.md#step-43-masked-q-learning) is approved
for masked Q-learning. All 252 tests passed. Two diagnostic runs
matched across eight update episodes and one frozen evaluation each.

[Step 4.4](TABULAR_REPRESENTATION.md#step-44-masked-sarsa) is approved
for masked SARSA. All 267 tests passed. Each of two identical
diagnostic runs checked 768 updates, 760 successor commands carried into
execution, eight terminal rewards and one frozen evaluation.

[Step 4.5](TRAINING.md) is approved for shared one-point training, frozen
evaluation and versioned policy files. All 286 tests passed.
Both 24-episode development runs reproduced their actions and policies.
Frozen returns declined at successive checks.

[Step 4.6](TABULAR_RESULTS.md) passed report-based scientific review
and the project owner's Safari inspection. The [bounded search](TABULAR_STUDY.md) covered two
screens and fresh confirmation fits. All 295 tests passed. The
experimental fits and development replays respectively accounted for
11,040,000 and 9,216 learning updates.

[Step 4.7](COMPARISON_RESULTS.md) was accepted following scientific, technical
and owner visual review. The [comparison protocol](COMPARISON_PROTOCOL.md)
fixed ten learned policies, six baselines and 288 fresh scenarios.
Both offline objectives were certified on every day. Neither learner
outperformed any deterministic baseline at any load. Multi-point
learning, broader comparisons and project-wide final testing remain
open. No settings changed in response to these results.

Step 4.8 completed the final Phase 4 verification and prepared the Git
checkpoint. All 307 tests passed, including two new regression tests for
the hardened fit-path convention and trial-index identity check in the
comparison runner. The independent 288-day replay reproduced every
scientific record byte for byte, all 5,760 episodes and 552,960
decisions passed the simulator and reward invariants with residuals
below 1e-12, both offline objectives closed on all 288 days, and the
development, training, validation, reserved-test and comparison pools
are pairwise disjoint with none of the 256 reserved IDs used. Two
numeric transcription errors in the results document were corrected
against the original records. The [Phase 4 summary](PHASE4_SUMMARY.md)
collects the achievements, negative results, limitations, file changes,
reproduction commands and test counts.

### Phase 5 progress

Phase 5 implements the roadmap's "Reinforcement learning agents" entry
for the multi-point stations, where the approved plan already allows
considering DQN "if justified by the evidence". Phase 4 supplied that
evidence in two parts: the tabular table bound reaches 361.15 EiB at six
points, and the one-point comparison found no RL advantage in a setting
where Price-Aware already attains the certified cost optimum on 285 of
288 days. Phase 5 therefore moves to the station sizes where joint
commands and a shared cap make vehicle priority a real decision. This
reconciles with the approved roadmap; it does not extend it.

[Step 5.1](DEEP_RL_FOUNDATIONS.md) derives the curse of dimensionality for this MDP, records the
Lecture 7 and Lecture 8 results that bound any deep method here, and
implements a deterministic feature encoder for 1, 2, 3 and 6 points with
widths 18, 28, 38 and 68, plus a tested 68-wide padded layout. The joint
action counts 3, 9, 27 and 729 and the maximum feasible counts 3, 6, 17
and 435 are verified against the simulator, and feasibility is decomposed
into per-vehicle and shared-grid causes. All 344 tests passed, including
37 new ones. No neural-network dependency was installed, no DQN was
implemented and no network was trained. The approved physics, rewards,
simulator behavior and all Phase 4 records are unchanged.

[Step 5.2](DEEP_RL_FOUNDATIONS.md#step-52--provenance-network-mathematics-and-architecture)
added a dependency-closure provenance manifest that ignores unrelated added
files while detecting real dependency changes, a configurable action-out
value network with 18/28/38/68 inputs and 3/9/27/729 linear outputs, and
masked selection that no weight setting can bypass. Parameter counts at
two hidden layers of 128 are 19,331, 21,385, 24,987 and 119,385. All 404
tests passed, including 97 Phase 5 tests. Forward and backward passes are
checked against hand arithmetic and against central finite differences
over every weight. PyTorch installation was deferred at this checkpoint.
The original environment has no pip and the standard-library network
remains the reproducibility reference.

[Step 5.3](DEEP_RL_FOUNDATIONS.md#step-53--experience-replay-infrastructure)
added validated
immutable transitions with bit-packed feasibility masks, a bounded
circular replay buffer sampling uniformly without replacement from a
dedicated stream, and the adopted seeded uniform tie-breaking that
matches Phase 4. All 449 tests passed, including 142 Phase 5 tests.

**Step 5.4A** keeps the reviewed dimensions and fixes individual
urgency, observation validation, replay binding, numerical checks,
seed allocation and provenance. The Phase 4 comparison is preserved.
The 256 reserved scenarios remain outside all development checks.

The original throughput diagnostic projected 28.1 hours per six-point
fit at 2,000 days and batch 32. The audit repeat projected 28.50 hours
or 142.52 days for 120 such fits. The mixed historical training budget
would instead project to 68.29 days. See §17 of the foundations.

With numerical checks enabled the six-point reference projected 59.21
hours per full fit. This is a local timing extrapolation. All 471
regression tests passed. Historical comparison records and statistics
were reproduced.

**[Step 5.4B](PYTORCH_ENVIRONMENT.md)** verified isolated PyTorch 2.15.0,
CPU tensor arithmetic, autodiff, optimizer steps, exact local repeatability
and float32 MPS smoke checks. All 64 synthetic timing cases completed.
The original environment passed 474 tests with eight optional skips.
The isolated environment passed all 482. The held-out pool remains sealed.

**[Step 5.4C](DEEP_RL_FOUNDATIONS.md#20--step-54c--cpu-tensor-implementation)**
implements optional CPU float64 prediction, parameter interchange,
masked selection and fixed-target losses. Twelve models passed the
initial numerical checks. A constructed tanh input split a reference
tie despite a tiny arithmetic error. The expanded suite passed 502
tests with PyTorch and 475 with 27 optional skips in the original setup.

**[Step 5.4D — Independent backend audit](BACKEND_EQUIVALENCE.md)**
All 3,072 decisions on 32 development episodes matched. Both loss
gradients passed analytical and central difference checks. The exact
tie limitation remains. The isolated suite passed 507 tests.

**[Step 5.4E — Masked DQN](DEEP_CONTROL.md)**
The masked target, fixed gradients, replay clocks and optimizer fixtures
passed. The isolated regression suite passed 517 tests.

**[Step 5.4F — Station integration](DEEP_CONTROL.md)**
All sizes completed three short development days each. There were
1,152 feasible decisions and 260 updates. Service remained poor.
All 523 isolated tests passed.

**[Step 5.5 — Masked Double DQN](DEEP_CONTROL.md)**
The shared DQN learner now supports separate online selection and
target evaluation with its own bootstrap tie stream. The hand fixture
gave −3 and −7. All 530 isolated tests passed.

**[Step 5.6 — Reproducible deep pilots](DEEP_TRAINING.md)**
Both agents reproduced their checkpoints, scientific curves and HTML
reports exactly across repeated runs. Both completed zero validation
sessions after four training days. All 543 tests passed with PyTorch.
The core passed 482 tests and skipped 61 optional checks.

**[Step 5.7A — Development diagnostics](DEEP_DIAGNOSTICS.md)**
Two known terminal controls and 17 development fits checked learning,
replay coverage, optimization, service, throughput and restart behavior.
The two-charger results are exploratory. All 548 isolated tests passed.
Core passed 484 and skipped 64 optional tests.

**[Step 5.7B — Scientific stop](DEEP_STUDY_STOP.md).** The approved
[balanced study](DEEP_RL_STUDY.md) completed screening. Finalist fit 8
crossed the locked absolute Q limit. The [investigation](DEEP_STABILITY.md)
reproduced the alarm once. The [approved amendment](DEEP_AMENDMENT_APPROVAL.md)
kept the thresholds, disqualified Double DQN C06 and authorized the
28 unstarted assignments. Five pairs qualified. Both algorithms selected
C01 on fresh finalist validation and the selection was locked before
confirmation.

**[Step 5.8 — Independent internal confirmation](DEEP_RESULTS.md).**
All 80 statistical assignments were attempted once. Nine stopped early.
The incomplete two-point C00 panel prevents the aggregate primary
comparison. Completed panels support secondary analyses against all six
online policies, shifted demand, learning duration and station size.
The [review record](PHASE5_SUMMARY.md) includes reproduction commands,
technical verification and limitations. No new tuning, replacement
experiments or Phase 6 evaluation are authorized.

### Roadmap

| Phase | Work | Evidence for review |
| --- | --- | --- |
| 0. Project initialization | Review course materials, agree on scientific standards, verify Python, and establish the repository. | Working setup instructions, package import check, course requirements map, and decision record. |
| 1. Problem formulation and mathematical foundations | Specify observations, state, feasible actions, transitions, reward, objective, and horizon. Distinguish future information from forecasts available at decision time. | Reviewed mathematical formulation, explicit assumptions, units, and a worked scheduling example. |
| 2. Charging station simulation | Implement the approved dynamics and configurable inputs. Define behavior when available energy cannot satisfy all requests. | Seeded replay and tests for energy balance, grid capacity, arrivals, departures, and infeasible demand. |
| 3. Traditional baseline strategies | Select and justify non-learning schedulers that use the same observations and feasible actions as the agents. | Tested reference schedules and hand-calculated examples, including deadline conflicts. |
| 4. Reinforcement learning agents | Define the representation, assess its size and derive and test masked Q-learning and SARSA. Consider DQN if justified by the evidence. | Tested encoding and feasibility, justified method selection grounded in course material and research, tested updates and small-instance checks. |
| 5. Deep reinforcement learning, training and hyperparameter optimization | Separate training and validation scenarios, define the search space, budget, and selection criterion, and log trials. | Reproducible search record and frozen policies and settings for final evaluation. |
| 6. Scientific experiments and statistical evaluation | Prespecify hypotheses, paired test scenarios, independent training seeds, metrics, and uncertainty analysis. | Reproduction instructions, tables and figures, qualitative traces, failures, and interpretation of cost alongside service and feasibility. |
| 7. Interactive graphical user interface | Display approved scenarios, schedules, and evaluation measures through the same simulation and evaluation interfaces used in experiments. | A reproducible example whose displayed values agree with recorded metrics. |
| 8. Final report and presentation | Synthesize methods, evidence, comparisons to existing work, contributions, and limitations. | Formatted report, reproduction instructions, and a rehearsed 15-minute presentation. |
