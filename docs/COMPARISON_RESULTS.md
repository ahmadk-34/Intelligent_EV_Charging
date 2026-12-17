# Step 4.7 · Frozen tabular policies against six schedulers

**Ready for review.** The [locked protocol](COMPARISON_PROTOCOL.md)
defines the hypotheses, team service margin and analysis. This comparison
uses a new one-point partition. The 256 reserved project-wide test IDs
remain unused. No policies were fitted, retuned or selected by outcome.

## Six caveats that bound every number in this document

1. **No reinforcement-learning advantage was found.** Neither Q-learning
   nor SARSA outperformed any deterministic baseline at any load. Both
   beat only uniform Random. This is a negative result, reported as one.
2. **One charger leaves little economic headroom.** Price-Aware already
   attains the certified minimum penalized cost on 285 of 288 days, and
   Immediate attains certified maximum delivery on all 288. The one-point
   configuration offers a learned scheduler very little to win.
3. **Four baselines are one behavior.** Immediate, FCFS, EDF and LST
   issued identical command sequences on all 288 days. With a single
   point there is never a choice of which vehicle to prioritize, so
   those four rows are not four independent comparators.
4. **The Q-learning initial value came from an inconclusive near-tie.**
   In [Step 4.6](TABULAR_RESULTS.md#confirmation-and-recommendations) an
   initial value of 0 beat −25 by 0.34 CU/day across five confirmation
   blocks, with interval [−4.36, 5.03]. The prespecified reward criterion
   resolved the tie deterministically. The choice was **not** randomized,
   and the evidence did not separate the two settings.
5. **The 0.5× and 3× conditions are off-distribution transfer.** Every
   training episode used nominal demand. Only the validation probes and
   this comparison vary the arrival rate. The light and heavy columns
   therefore measure how a nominal-trained table generalizes to arrival
   rates it never saw, not in-distribution performance.
6. **Multi-charger contention motivates further work but is not
   evidence.** Competition for shared grid capacity is where a learned
   scheduler could plausibly matter, because priority between vehicles
   becomes a real decision. Nothing measured here establishes that
   reinforcement learning would win in that setting.

## Findings

Both learners had higher mean reward than Random and lower mean reward
than each deterministic comparator at all three loads. Their lower bills
relative to Immediate, EDF and Price-Aware accompanied large admitted
service deficits. **No pair met both the service-equivalence and lower-bill
criteria.** There is no evidence here of electricity savings by the
learners at comparable service.

### Mean daily reward in CU

Higher values are better. Each entry averages 96 independent days after
averaging the relevant five repetitions within each day. The last three
columns summarize the nominal daily distribution. SD uses days as units.

| Method | 0.5× | 1× | 3× | 1× median | 1× SD | 1× mean, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | −79.18 | −147.13 | −215.17 | −121.96 | 130.44 | [−173.59, −120.82] |
| Immediate | −47.82 | −90.39 | −128.20 | −52.98 | 97.99 | [−109.97, −71.15] |
| FCFS | −47.82 | −90.39 | −128.20 | −52.98 | 97.99 | [−109.97, −71.15] |
| EDF | −47.82 | −90.39 | −128.20 | −52.98 | 97.99 | [−109.97, −71.15] |
| LST | −47.82 | −90.39 | −128.20 | −52.98 | 97.99 | [−109.97, −71.15] |
| Price-Aware | −45.72 | −86.52 | −122.53 | −46.59 | 97.76 | [−106.19, −67.06] |
| Q-learning | −63.45 | −118.62 | −173.92 | −69.32 | 119.67 | [−142.73, −94.28] |
| SARSA | −65.99 | −121.10 | −178.69 | −78.84 | 119.56 | [−145.68, −96.75] |

Immediate, FCFS, EDF and LST produced identical action sequences on all
288 days. With a single point there is no simultaneous choice of which
car to prioritize. These four observations of the same behavior supply
no independent replication.

### Paired differences at nominal demand

Differences use the first method minus the second. Relative reward
changes divide by the absolute reference mean. Daily reward differences
and intervals are in CU. The HTML exposes 28 pairs per load in both
directions, including all eight paired endpoints and relative changes.

| Comparison | Reward difference | Pointwise 95% interval | Relative | Bill difference | Admitted fulfillment Δ, pp | Admitted completion Δ, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning − Random | +28.51 | [21.51, 35.97] | +19.38% | +3.82 | +11.57 | +12.76 |
| SARSA − Random | +26.03 | [17.68, 34.53] | +17.69% | +4.18 | +10.81 | +13.01 |
| Q-learning − Price-Aware | −32.11 | [−40.33, −24.43] | −37.11% | −3.61 | −12.78 | −23.93 |
| SARSA − Price-Aware | −34.58 | [−44.13, −26.05] | −39.97% | −3.25 | −13.54 | −23.68 |
| Q-learning − Immediate | −28.24 | [−36.63, −20.46] | −31.24% | −7.51 | −12.79 | −27.61 |
| SARSA − Immediate | −30.71 | [−40.49, −21.94] | −33.98% | −7.15 | −13.55 | −27.36 |
| Q-learning − SARSA | +2.47 | [−5.28, 9.93] | +2.04% | −0.36 | +0.76 | −0.25 |

For Q-learning relative to Price-Aware the bill interval was
[−5.24, −2.11] CU/day. The admitted energy and completion intervals
were [−15.51, −10.03] and [−30.12, −18.16] percentage points.
For SARSA they were [−5.75, −1.11] CU/day, [−17.32, −10.40] and
[−32.47, −15.60] points. Both learners missed the proposed ±2 point
margin on both measures. At nominal load even Price-Aware versus
Immediate reduced the mean bill by 3.90 CU while changing completion
by −3.68 points [−7.05, −1.18]. This fails to establish equivalence.

The Q-learning minus SARSA interval also crossed zero at 0.5×
[−2.37, 8.37] and 3× [−6.62, 15.39]. These estimates resolve neither
a reward ranking nor equivalence between the learners.

### Nominal physical and service accounting

Means per day use grid and battery kWh. Shortage covers admissions.
Service figures pool numerators and denominators over days and fits.
The two percentages in a cell refer to admissions and all offers.
Unit cost uses delivered battery kWh. The four identical policies share
a row. Total penalized cost equals negative reward at γ = 1.

| Policy | Bill CU | Grid | Battery | Shortage | Fulfillment | Completion | CU/kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.76 | 32.87 | 31.22 | 24.68 | 55.86% / 37.16% | 27.12% / 17.54% | 0.761 |
| Immediate, FCFS, EDF, LST | 35.09 | 47.20 | 44.84 | 11.06 | 80.22% / 53.37% | 67.48% / 43.65% | 0.783 |
| Price-Aware | 31.19 | 47.19 | 44.84 | 11.07 | 80.21% / 53.36% | 63.80% / 41.27% | 0.696 |
| Q-learning | 27.58 | 39.67 | 37.69 | 18.21 | 67.43% / 44.86% | 39.88% / 25.79% | 0.732 |
| SARSA | 27.94 | 39.23 | 37.27 | 18.63 | 66.67% / 44.35% | 40.12% / 25.95% | 0.750 |

Among admitted session outcomes, median shortage was 0 kWh for Immediate
and Price-Aware, 1.06 for Q-learning and 2.15 for SARSA. Their respective
upper quartiles were 8.22, 8.22, 19.23 and 18.98 kWh. These describe
the pooled empirical distribution across traces. Sessions were never
used as independent inferential units.

| Load | Empty days | Offers | Admitted | Rejected | Q-learning offered fulfillment | SARSA offered fulfillment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5× | 29 | 111 | 88 | 23 | 54.41% | 53.21% |
| 1× | 7 | 252 | 163 | 89 | 44.86% | 44.35% |
| 3× | 0 | 820 | 273 | 547 | 23.34% | 23.04% |

Admission counts are per unique scenario, invariant across policies.
Admitted energy fulfillment actually rose at 3× for both learners while
offered service fell. At 3×, 547 of 820 offers were rejected before
scheduling could serve them. Rejected demand does not enter the reward.
The load groups contain different days. Higher total energy requested
also changes the scale of reward.

## Hindsight and certification

The [offline reference](OFFLINE_OPTIMIZATION.md) knows all future offers.
In this one-point system fixed occupancy substantially limits the value
of that advantage. The public tariff and each admitted departure are
already known. Neither the solver nor its plans entered online selection.

| Load | Economic equality / search | Relaxed cost lower bound | Exact minimum cost | Exact maximum delivery | Unavoidable unmet | Q-learning gaps CU / kWh | SARSA gaps CU / kWh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5× | 82 / 14 | 45.6913 | 45.7177 | 24.2400 | 5.7953 | 17.73 / 3.98 | 20.27 / 4.43 |
| 1× | 64 / 32 | 86.3819 | 86.5115 | 44.8410 | 11.0594 | 32.11 / 7.15 | 34.59 / 7.57 |
| 3× | 54 / 42 | 122.3727 | 122.5263 | 73.9456 | 14.7154 | 51.39 / 11.32 | 56.17 / 12.14 |

All 576 continuous flows were certified. For delivery, feasible schedules
met the upper bound on 288 days. For penalized cost, 200 days closed by
equality and 88 by discrete search with verified paths. No unresolved
objectives remained. The difference between relaxed and discrete cost
averaged 0.1296 CU at 1×. Treating the fractional bound as an executable
schedule would overstate economic loss.

Immediate attained maximum delivery on every day. Price-Aware attained
the economic optimum on 285 of 288 days, including 36 empty days.
Its three misses were 40144, 40183 and 40213. It attained maximum
delivery on 278 days. The reward criterion can favor a small shortfall
when discrete commands require shifting more energy into expensive hours.

**Illustrative day 40156.** The prespecified nominal example had
51.0789 kWh admitted demand. Full delivery was possible. Price-Aware
spent 37.9500 CU and left 0.1351 kWh unmet. Its penalized cost of
38.6256 CU matched the discrete optimum, above the continuous lower
bound of 38.1207. That one small deficit still meant zero completed
sessions out of one. Q-learning fit 105 completed this request with
a bill of 39.2302 CU. The report also retains examples 40055 and
40204 under the same selection rule. None represents a population mean.

## Uncertainty, coverage and limitations

The 5,000 crossed bootstrap draws within each load preserve training
block pairs and common days. Repetition-averaged Random results travel
with their day. Means of the five learner fits had nominal sample SDs
of 4.14 and 7.44 CU/day respectively. Between-day variation is much
larger. Marginal intervals can overlap even when paired contrasts
exclude zero because all policies face the same demand shocks.

The nominal Q-learning fits selected 19 unseen pairs across 12,235
multi-action decisions, including four unseen keys. SARSA selected
22 across 12,158, also with four unseen keys. Unseen idle-only pairs
were 3/33,845 and 0/33,922 respectively. Low unseen rates cannot
guarantee sound action preferences within aggregated states. These data
do not isolate the effects of aliasing, training budgets or delayed
penalties.

Five training blocks limit uncertainty estimation. These pointwise
intervals omit previous selection uncertainty and multiplicity correction.
The crossed bootstrap can overstate interaction noise. The service margin
is a team proposal, retained unchanged as the historical Phase 4 value.
Any recalibration must be justified and recorded **before** the reserved
project-wide final-test days are generated or scored, never after.
The 256 reserved IDs are allocated to Phase 6. Synthetic prices,
arrivals, clipped stays and one
point limit transfer to real stations and competition for shared grid
capacity. This evaluation cannot establish convergence or general
algorithm superiority.

## Post-experiment addendum A · Theoretical grounding

This addendum was written **after** the comparison was executed. It adds
no analysis, changes no estimate and does not amend the preregistered
[protocol](COMPARISON_PROTOCOL.md), whose SHA-256 digest is recorded in
the run manifest and must stay valid. It records the course theory that
the measured outcome should be read against.

**Neither frozen learner satisfies its own convergence hypothesis.**
Lecture 6 p. 15 states the tabular SARSA theorem: convergence to
$q_*$ requires a GLIE policy **and** Robbins–Monro step sizes,
$\sum_t \alpha_t = \infty$ with $\sum_t \alpha_t^2 < \infty$.
Lecture 6 p. 23 states the Q-learning theorem: convergence requires
every action taken in every state infinitely often with the same step-size
conditions, and explicitly adds "no need for greedy behaviour".
Both selected settings use a **constant** $\alpha = 0.5$, so
$\sum_t \alpha_t^2$ diverges and neither theorem applies. The selected
SARSA additionally uses a constant $\varepsilon = 0.3$; Lecture 6 p. 17
notes that with a fixed $\varepsilon$ a run "is not GLIE, so it learns
the best $\varepsilon$-greedy policy, not the greedy optimum". The
selected Q-learning schedule decays $\varepsilon$ only from 0.6 to 0.1
and never to zero. These are finite-budget empirical fits, not converged
estimates, and this document never claims otherwise.

**The on-policy and off-policy distinction (Lecture 6 pp. 17, 21).**
Lecture 6 p. 21 defines on-policy learning as learning about the
behavior policy from its own experience (SARSA) and off-policy learning
as learning about a target policy from a behavior policy. Lecture 6
p. 23 shows the single changed term: SARSA bootstraps on the sampled
$A_{t+1}$, Q-learning on $\max_{a'} q(S_{t+1}, a')$. Here both are
evaluated greedily with $\varepsilon = 0$, so the distinction lives
entirely in what each table learned, not in how either was evaluated.
The measured Q-learning minus SARSA reward difference contains zero at
every load (+2.54 [−2.37, 8.37], +2.47 [−5.28, 9.93], +4.78
[−6.62, 15.39]). That is consistent with Lecture 6 p. 26, which states
there is no way to know in advance which of the two works better on a
given problem. This comparison does not resolve it for this problem.

**The infinite-visitation premise is only partly met.** Lecture 6 p. 23
requires every action in every state infinitely often. At nominal load
the frozen tables met 4 unseen state keys and 19 (Q-learning) or 22
(SARSA) unseen state–action pairs during evaluation. The rate is low,
but Lecture 7 pp. 5, 8, 18 explain the deeper issue: a partition shares
one value across observations that differ, so even a fully visited
aggregated key need not support a sound action preference. The approved
[representation note](TABULAR_REPRESENTATION.md) already records that
the one-point partition is not a sufficient statistic.

**Course requirement coverage.** `references/final_project.pdf` requires
appropriate evaluation metrics and a comparison of approaches, and a
discussion covering comparison and limitations. This step reports
penalized reward alongside bill, delivered energy, shortage, fulfillment
and completion against six non-learning schedulers and two certified
hindsight objectives, and states where the evidence fails. Reporting an
unfavorable comparison honestly satisfies that requirement; it does not
weaken the submission.

## Post-experiment addendum B · Verification artifacts

Step 4.8 hardened two defensive checks in
[`experiments/run_comparison.py`](../experiments/run_comparison.py):
fit directories are now built with the zero-padded `fit_000` convention
the study actually writes, and a loaded summary must carry the trial
index that was requested. Because the original manifest pins the
SHA-256 digest of that file, the original run directory can no longer
be re-analyzed with the current tree. Both artifacts are therefore kept
and clearly separated.

| Directory | Role | Status |
| --- | --- | --- |
| `results/demonstrations/tabular_step47` | Original Step 4.7 evidence | Preserved unchanged. Pins the pre-hardening source digest. |
| `results/demonstrations/tabular_step47_verified` | Step 4.8 re-verification | Reproducible with the current tree. Carries the revised report. |

The re-run is byte-for-byte equivalent in every scientific record. The
decompressed `days.jsonl.gz` of both directories has SHA-256
`603ec45c283092e82539ea8720e4f003ca44b5458698e1e4fe101e8df2526cb4`.
The only manifest difference is the digest of the one edited file. Of
the 2,532 differing leaves in `analysis.json`, **all** lie under
`selection_us_step`, the wall-clock selection timer that the protocol
already declares machine-dependent. No estimate, interval, certificate
or service verdict changed.

## Reproduction and verification

Use the repository root and CPython 3.12.13. The ignored Step 4.6 study
must be present. On a fresh checkout first reproduce it using the
[earlier instructions](TABULAR_RESULTS.md#reproduction-and-evidence).
The comparison checks all 176 earlier model hashes before loading the
ten selected policies against the independent hash lock. A mismatch
stops evaluation. Preserve existing directories and use a new
`--name` consistently for a fresh reproduction.

```sh
PYTHONPATH=src .venv/bin/python -B -m experiments.run_comparison --name tabular_step47_verified
PYTHONPATH=src .venv/bin/python -B -m experiments.run_comparison --name tabular_step47_verified --verify
PYTHONPATH=src .venv/bin/python -B -m experiments.analyze_comparison --name tabular_step47_verified
PYTHONPATH=src .venv/bin/python -B -m experiments.comparison_report --name tabular_step47_verified
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

For existing results skip the first command. The second recomputes every
scientific record and verifies the original timing file hash without
requiring new timing values to match. The final two experiment commands
refuse to replace different content. Open the local
`results/demonstrations/tabular_step47_verified/report.html` with
JavaScript. The original `tabular_step47` directory is retained as the
untouched first-run evidence described in
[addendum B](#post-experiment-addendum-b--verification-artifacts); its
manifest pins the pre-hardening source, so only the verified directory
re-analyzes against the current tree.
The run directory contains the allocation and model hashes in
`manifest.json`, daily scientific records in `days.jsonl.gz`, timers in
`timing.json`, input artifact hashes and duration in `complete.json`,
and numeric summaries and paired intervals in `analysis.json`.
The HTML embeds the display data and links these neighboring files.

On arm64 macOS the original run including checks took 26.46 s,
independent replay 26.63 s and statistical analysis 2.86 s. The Step 4.8
re-run took 25.47 s and its analysis 3.05 s. Nominal mean action times
in microseconds were 0.98 Random, 2.30 Immediate, 3.07 FCFS, 2.62 EDF,
2.59 LST, 4.21 Price-Aware, 3.89 Q-learning and 3.85 SARSA. These
measurements vary with local conditions.

All 5,760 online episodes, 552,960 decisions and 576 projected plans
passed replay and accounting checks. No capacity violations, invalid
commands or learning updates occurred. The ten tables and visit counts
matched their originals after every day. All 307 tests passed, including
the ten Step 4.7 tests and two Step 4.8 regression tests for the fit
path convention and the trial-index identity check. Headless Chrome
exercised controls at 500 and 1,366 px on the revised report.
Step 4.7 awaits project-owner visual review.

## Implementation guide

- [Model lock](../configs/comparison_models.json) maps fit IDs to SHA-256
  digests. [Runner](../experiments/run_comparison.py) fixes the population,
  repetitions, bootstrap controls and selected settings. `assignments`
  separates streams, `design` supplies solver caps, `frozen` verifies
  snapshots, and `snapshot` captures in-memory values and visits.
  `selectors` creates isolated policies. `coverage` counts unseen
  decisions. `simulate` reuses the public benchmark and offline proofs.
  `manifest` records provenance, `encode` preserves fractions as strings
  and `run` produces or checks the locked records.
- [Statistics](../experiments/comparison_stats.py) defines the additive
  columns and ratio denominators. `daily` reduces repetitions.
  `distribution` separates pooled ratios from day variation. `resample`
  draws days and paired blocks. `interval` interpolates percentiles.
  `difference`, `contrast` and `contrasts` compute directed effects.
  `service_rule` applies the joint margin. `certificates` counts proofs
  and `analyze_load` assembles each matrix and illustrative day.
- [Analysis driver](../experiments/analyze_comparison.py) uses `check_day`
  for assignments and accounting, `analyze` for checksums and summaries,
  and `publish` to prevent replacement of evidence.
- [Report builder](../experiments/comparison_report.py) recomputes
  estimates and counts exact matches in `report`. `render` safely embeds
  JSON in the [template](../experiments/comparison_report.html).
  `change` applies the load filter. `overview`, `scatter` and
  `distribution` show outcomes, `compare` and `paired` show contrasts,
  `proof` displays bounds, `example` and `replay` show the selected
  interval and sessions, and `timing` shows runtime and visits. Other
  helpers format tables, SVG coordinates, text, units and time.
- [Tests](../tests/test_comparison.py) use `fixture` for arithmetic
  examples. `EstimationTests` exercises paired inference, missingness
  and margins. `ComparisonTests` checks allocation, policy lock failures,
  development-only replay, corruption, uncertified bounds and safe output.
  `test_fit_directory_name_is_zero_padded` and
  `test_audited_record_must_be_the_requested_trial` pin the Step 4.8
  hardening of `fit_file` and the trial-identity check in `frozen`.
