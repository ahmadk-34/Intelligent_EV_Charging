# Phase 4 summary · Tabular reinforcement learning agents

Phase 4 built, tuned, froze and comparatively evaluated two tabular
control agents for the approved one-point charging MDP. Steps 4.1–4.7
are approved. Step 4.8 completed the final verification recorded below,
and the project owner approved the scientific and technical verification
and accepted the revised HTML report visually. The 256 project-wide
final-test IDs remain unused and are now reserved for Phase 6. Phase 5
has not started.

## 1 · Headline result

**No reinforcement-learning advantage was found.** On 288 fresh matched
one-charger days, both frozen learners beat uniform Random at every load
and lost to every deterministic baseline at every load. Their lower
electricity bills relative to Price-Aware were accompanied by large
admitted-service deficits, and **no policy pair satisfied both the
service-equivalence rule and the lower-bill criterion** at any load.

| Nominal load, CU/day | Random | Work-conserving | Price-Aware | Q-learning | SARSA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean daily reward | −147.13 | −90.39 | −86.52 | −118.62 | −121.10 |
| Mean bill | 23.76 | 35.09 | 31.19 | 27.58 | 27.94 |
| Admitted energy served | 55.86% | 80.22% | 80.21% | 67.43% | 66.67% |
| Admitted sessions completed | 27.12% | 67.48% | 63.80% | 39.88% | 40.12% |

Full tables, paired intervals and certificates are in
[Step 4.7 results](COMPARISON_RESULTS.md).

## 2 · Scientific achievements

- **A derived and tested tabular representation.** The
  [one-point partition](TABULAR_REPRESENTATION.md) documents its state
  alphabet, aliasing examples, permanent action columns and storage
  bounds, and states explicitly that it is not a sufficient statistic.
- **Masked Q-learning and masked SARSA implemented from scratch.** Both
  respect the live feasible-action mask at selection and in the
  bootstrap target. Every update is covered by hand-calculated tests.
- **Reproducible training and frozen evaluation.** The
  [training infrastructure](TRAINING.md) separates behavior from
  evaluation, exports versioned JSON policies and re-loads them with a
  round-trip equality check after every checkpoint.
- **A staged hyperparameter study.** The
  [bounded search](TABULAR_STUDY.md) covered 40 configuration groups
  across 120 fits and 11,040,000 learning updates, with a prespecified
  advancement rule at each stage and five fresh confirmation fits for
  each finalist.
- **A preregistered comparative evaluation.** The
  [protocol](COMPARISON_PROTOCOL.md) fixed the population, streams,
  estimands, bootstrap design and service margin *before* any comparison
  day was generated, and its SHA-256 digest is pinned inside the run
  manifest so later edits would be detected.
- **Certified hindsight references on every day.** Both offline
  objectives closed on all 288 days: maximum delivery by equality on
  288, minimum penalized cost by equality on 200 and verified discrete
  search on 88. No relaxation bound is reported as an exact optimum.

## 3 · Negative and unfavorable results, preserved

- Neither learner outperformed any deterministic baseline, at any load.
- The Q-learning minus SARSA reward interval contains zero at all three
  loads: +2.54 [−2.37, 8.37], +2.47 [−5.28, 9.93], +4.78 [−6.62, 15.39].
  Phase 4 does not rank the two algorithms on this problem.
- The Step 4.5 development checks showed **declining** frozen returns at
  successive checkpoints. That was recorded, not discarded.
- The Step 4.6 selection of the Q-learning initial value was an
  inconclusive near-tie: 0 beat −25 by 0.34 CU/day with interval
  [−4.36, 5.03]. The prespecified reward criterion resolved it
  deterministically. **The choice was not randomized.**
- Only the four identical work-conserving policies ever qualified as
  "comparable" in service, which is an artifact of their shared behavior
  rather than evidence about any learner.
- Price-Aware itself failed the ±2 point service margin against
  Immediate, so the margin is strict enough to reject a policy the
  project considers good.

## 4 · Limitations

1. **One charger leaves little economic headroom.** Price-Aware attains
   the certified minimum penalized cost on 285 of 288 days and Immediate
   attains certified maximum delivery on all 288.
2. **Four of the six baselines are a single behavior** under this
   configuration and supply no independent replication.
3. **The 0.5× and 3× conditions are off-distribution transfer.** All
   training used nominal demand; only probes and this comparison vary
   the arrival rate.
4. **Neither frozen learner satisfies its convergence hypothesis.** Both
   use a constant α = 0.5, violating ∑αₜ² < ∞ (Lecture 6 pp. 15, 23);
   SARSA's constant ε = 0.3 is not GLIE (Lecture 6 p. 17). These are
   finite-budget empirical fits, not converged estimates.
5. **Intervals are descriptive.** Five training blocks give weak tail
   resolution, and the pointwise intervals omit model-selection
   uncertainty and multiplicity adjustment.
6. **The service margin is an uncalibrated team proposal**, not a
   customer-validated tolerance or a course requirement. It is retained
   as the historical Phase 4 value and must be calibrated before the
   final held-out evaluation, never after.
7. **Synthetic inputs.** Prices, arrivals and clipped stays limit
   transfer to real stations.
8. **Multi-charger contention is motivated but unproven.** It is where a
   learned scheduler could plausibly matter; nothing here predicts that
   it would win.

## 5 · File changes introduced by Phase 4

**New runtime source** — `src/ev_charging/agents/` (`tabular.py`
encoder, `action_values.py` sparse table and masked ε-greedy selection,
`q_learning.py`, `sarsa.py`, `model.py` persistence),
`src/ev_charging/scenarios.py` (seed partitions and scenario pools),
`src/ev_charging/training.py` (training loop and exploration schedules),
`src/ev_charging/evaluation/frozen.py` (no-update frozen evaluation).

**New experiment drivers** — `experiments/tabular_design.py`,
`tabular_measure.py`, `run_tabular_study.py`, `tabular_analysis.py`,
`tabular_report.py` and `tabular_report.html` for Step 4.6;
`experiments/run_comparison.py`, `comparison_stats.py`,
`analyze_comparison.py`, `comparison_report.py` and
`comparison_report.html` for Step 4.7.

**New configuration** — `configs/comparison_models.json`, the SHA-256
lock for the ten frozen policies.

**New documentation** — `docs/TABULAR_REPRESENTATION.md`,
`docs/TRAINING.md`, `docs/TABULAR_STUDY.md`, `docs/TABULAR_RESULTS.md`,
`docs/COMPARISON_PROTOCOL.md`, `docs/COMPARISON_RESULTS.md` and this
summary.

**New tests** — `tests/test_tabular.py`, `test_action_values.py`,
`test_q_learning.py`, `test_sarsa.py`, `test_model.py`,
`test_training.py`, `test_tabular_study.py`, `test_comparison.py`, plus
the `check_q_learning.py`, `check_sarsa.py` and `check_training.py`
diagnostic scripts.

**Modified** — `README.md`, `docs/PROJECT_PLAN.md`, `docs/DECISIONS.md`
and `docs/BASELINE_BENCHMARK.md`.

Generated artifacts stay in the Git-ignored `results/demonstrations/`
tree and are never committed.

## 6 · Step 4.8 verification results

| Check | Outcome |
| --- | --- |
| Automated test suite | **307 of 307 passed** |
| Independent frozen replay, 288 days | Byte-identical records |
| `analysis.json` and `report.html` | Reproduce exactly |
| Online episodes / decisions | 5,760 / 552,960, all verified |
| Learning updates during evaluation | **0** |
| Capacity violations, max excess | 0, 0.0 kW |
| Max charging-efficiency residual | 1.14 × 10⁻¹³ kWh |
| Max reward-identity residual | 7.96 × 10⁻¹³ CU |
| Max energy-balance residual | 1.14 × 10⁻¹³ kWh |
| Offline objectives certified | 288 / 288 both objectives, none unresolved |
| Frozen policy digests vs. lock | 10 / 10 match |
| Manifest source digests | 48 / 48 current |
| Preregistered protocol digest | Unchanged and pinned |
| Scenario pools (dev, train, val, test, comparison) | Pairwise disjoint |
| Reserved final-test IDs used | **0 of 256** |
| Report render, 500 px and 1,366 px | No page errors, responsive |
| Ignored: venv, PDFs, results, caches, `.DS_Store`, secrets | All ignored |
| Credential scan over 113 project files | No secrets found |

Two defensive fixes were applied to `experiments/run_comparison.py` in
Step 4.8 and are covered by new regression tests. Because the original
manifest pins that file's digest, the Step 4.7 run was repeated into a
separate directory; all 288 scientific records are byte-identical and
only wall-clock timers differ. See
[addendum B](COMPARISON_RESULTS.md#post-experiment-addendum-b--verification-artifacts).

## 7 · Reproduction commands

Run from the repository root with CPython 3.12.13.

```sh
# Automated correctness
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v

# Step 4.5 training and frozen-evaluation development replay
PYTHONPATH=src .venv/bin/python -B tests/check_training.py --name tabular_step45_replay

# Step 4.6 hyperparameter study (required before the comparison)
PYTHONPATH=src .venv/bin/python -B -m experiments.run_tabular_study --name tabular_step46
PYTHONPATH=src .venv/bin/python -B -m experiments.tabular_report --name tabular_step46

# Step 4.7 frozen comparison, verified replay, analysis and report
PYTHONPATH=src .venv/bin/python -B -m experiments.run_comparison --name tabular_step47_verified
PYTHONPATH=src .venv/bin/python -B -m experiments.run_comparison --name tabular_step47_verified --verify
PYTHONPATH=src .venv/bin/python -B -m experiments.analyze_comparison --name tabular_step47_verified
PYTHONPATH=src .venv/bin/python -B -m experiments.comparison_report --name tabular_step47_verified
```

Open `results/demonstrations/tabular_step47_verified/report.html` in a
browser with JavaScript enabled. The experiment commands refuse to
overwrite differing evidence, so use a fresh `--name` for a new run.

## 8 · Final test counts

307 tests across 25 modules. Phase 4 contributed 108 of them.

| Module | Tests | Module | Tests |
| --- | ---: | --- | ---: |
| test_tabular | 22 | test_optimization | 23 |
| test_action_values | 17 | test_deadline_policies | 20 |
| test_sarsa | 15 | test_price_aware | 20 |
| test_training | 15 | test_deterministic_policies | 19 |
| test_q_learning | 14 | test_single_charger | 18 |
| test_comparison | 12 | test_benchmark | 15 |
| test_tabular_study | 9 | test_station | 14 |
| test_model | 4 | test_arrivals | 11 |
| | | test_random_policy | 11 |
| | | test_station_interface | 10 |
| | | test_vehicle | 10 |
| | | test_config | 8 |
| | | test_demonstration | 6 |
| | | test_tariffs | 6 |
| | | test_recording | 5 |
| | | test_generated_scenario | 2 |
| **Phase 4 subtotal** | **108** | **test_station_days** | **1** |

## 9 · Decisions closed at the checkpoint

- **The 256 reserved scenario IDs are allocated to Phase 6.** They span
  10071–35353 within the shuffled study block and are reserved
  exclusively for the project-wide held-out evaluation. Phase 5 must not
  read, generate or score them.
- **The ±2 percentage-point comparable-service margin stands as the
  historical Phase 4 value.** It is preserved exactly as preregistered
  so Step 4.7 remains interpretable as executed, and is not changed
  retroactively.
- **That margin must be calibrated before the final held-out
  evaluation.** Any revision must be justified and written down *before*
  any reserved final-test day is generated or scored. A margin chosen
  after seeing held-out outcomes would invalidate the comparison it
  supports. The Phase 4 value carries no commitment to reuse.

## 10 · Open items entering Phase 5

- Multi-point representation and scalability, where grid contention
  makes vehicle priority a real decision.
- Whether function approximation is justified by the state-space size.
- The Phase 6 held-out protocol itself: metrics, aggregation,
  uncertainty method and the calibrated service margin, all to be fixed
  before the reserved pool is touched.
