# Development phases

Phases 0–3 are complete. The project owner approved all ten Phase 2 steps
(2.1–2.10) and all ten Phase 3 steps (3.1–3.10). Phase 4 has not started.
Final scenario parameters and the evaluation protocol remain open.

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

### Roadmap

| Phase | Work | Evidence for review |
| --- | --- | --- |
| 0. Project initialization | Review course materials, agree on scientific standards, verify Python, and establish the repository. | Working setup instructions, package import check, course requirements map, and decision record. |
| 1. Problem formulation and mathematical foundations | Specify observations, state, feasible actions, transitions, reward, objective, and horizon. Distinguish future information from forecasts available at decision time. | Reviewed mathematical formulation, explicit assumptions, units, and a worked scheduling example. |
| 2. Charging station simulation | Implement the approved dynamics and configurable inputs. Define behavior when available energy cannot satisfy all requests. | Seeded replay and tests for energy balance, grid capacity, arrivals, departures, and infeasible demand. |
| 3. Traditional baseline strategies | Select and justify non-learning schedulers that use the same observations and feasible actions as the agents. | Tested reference schedules and hand-calculated examples, including deadline conflicts. |
| 4. Reinforcement learning agents | Derive the update rules and assess representation size before choosing methods. Q-learning, SARSA, and, conditionally, DQN are candidates. | Justified selection grounded in course material and research, tested updates, and small-instance sanity checks. |
| 5. Training and hyperparameter optimization | Separate training and validation scenarios, define the search space, budget, and selection criterion, and log trials. | Reproducible search record and frozen policies and settings for final evaluation. |
| 6. Scientific experiments and statistical evaluation | Prespecify hypotheses, paired test scenarios, independent training seeds, metrics, and uncertainty analysis. | Reproduction instructions, tables and figures, qualitative traces, failures, and interpretation of cost alongside service and feasibility. |
| 7. Interactive graphical user interface | Display approved scenarios, schedules, and evaluation measures through the same simulation and evaluation interfaces used in experiments. | A reproducible example whose displayed values agree with recorded metrics. |
| 8. Final report and presentation | Synthesize methods, evidence, comparisons to existing work, contributions, and limitations. | Formatted report, reproduction instructions, and a rehearsed 15-minute presentation. |
