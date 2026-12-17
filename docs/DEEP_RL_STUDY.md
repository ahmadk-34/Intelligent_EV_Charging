# Step 5.7 · Prospective deep RL study

**Balanced tier approved and finalized before any study data generation.**
The [development diagnosis](DEEP_DIAGNOSTICS.md) motivates the questions
and provides cost estimates. None of its outcomes enters a ranking,
confidence interval or independent validation sample. Pin this protocol, scenario ledger, source closure, software and
conditional job list before execution. Changes after seeing outcomes
require a dated amendment, disclosure and fresh data for affected claims.

## Questions and fixed conditions

1. Do additional decisions improve frozen reward and charging service?
   Expect delayed credit to need more than four days. Compare half and
   final checkpoints on identical days within a fit. Track divergence
   and reversals. This tests additional training under a fixed schedule,
   including changes in epsilon. Cross-stage differences confound budget,
   selection, seeds and scenarios.
2. Does separating selection and scoring change performance under
   contention? Double DQN may reduce maximization bias but correlated
   estimates can retain bias. Compare the same fixed settings and report
   both directions. Return differences alone cannot identify bias.
3. Are lower bills accompanied by comparable service against conventional
   schedulers? Could poorer service explain the savings? Does heavy
   demand widen deficits? More offers can increase rejections and make
   admitted service look better. Track both populations.
4. How does cost of computation grow from 3 to 729 joint outputs?
   Expect six chargers to be disproportionately expensive. Compare
   resource use alongside contention and service. Capacity per charger
   and demand also vary, so this is not an isolated causal size effect.

Freeze the [MDP](MDP_FORMULATION.md), 96 quarter hours, public features,
feasible commands, synthetic tariff, default arrival model for training,
efficiency 0.95, γ = 1 and penalty 5 CU per unmet admitted battery kWh.
Use separate networks for 1/2/3/6 chargers, grid limits 11/11/16.5/33 kW,
input widths 18/28/38/68 and output widths 3/9/27/729. Use the
[verified backend](BACKEND_EQUIVALENCE.md), CPU float64, deterministic
kernels and one thread. Keep the [approved learners](DEEP_CONTROL.md)
and [frozen policy contract](DEEP_TRAINING.md) fixed. Greedy evaluation
uses seeded uniform exact ties, no exploration, updates or replay.

## Candidate bank

Apply each included row to **both** algorithms. C00 is a fixed scientific
anchor, independent of subsequent selection. All overrides refer directly
to C00. The economical tier uses C00–C11, balanced C00–C13, comprehensive
C00–C15. These limited contrasts leave most interactions unidentified.

| ID | Settings or change | Rationale |
| --- | --- | --- |
| C00 | Two 128-unit ReLU layers, Adam 0.001, Huber 1, replay 512, warm-up 32, batch 16, update every 4 decisions, hard copy every 8 updates, linear ε 0.8 to 0.1 over 192 decisions | Retain the pilot recipe under longer budgets |
| C01 | Adam 0.0003 | Smaller parameter steps |
| C02 | Linear decay length floor(0.40 × 96 × training days) | Preserve exploration longer |
| C03 | Constant ε = 0.30 | Persistent coverage |
| C04 | Huber 10 CU | Increase influence of large errors |
| C05 | Capacity 4096, warm-up 128 | Longer memory with a broader initial sample |
| C06 | Batch 32 | Sampling noise and compute |
| C07 | Copy every 32 optimizer updates | Intermediate target lag |
| C08 | Two 64-unit ReLU layers | Smaller approximation and memory budget |
| C09 | Half-squared TD loss, no Huber clipping | Sensitivity to extreme residuals |
| C10 | One update per 8 decisions | Lower update density and fewer copies per day |
| C11 | Plain SGD 0.001 | Remove Adam's adaptive scaling and moments |
| C12 | Adam 0.003 | Faster learning or instability |
| C13 | Warm-up 128 only | Separate initial delay from C05 capacity |
| C14 | Plain SGD 0.003 | Second matched nominal step against C12 |
| C15 | Combine C02 and C04 | Test whether exposure and penalty sensitivity interact |

Use the existing decision-index schedule including its floor. Warm-up
counts stored decisions. Sync counts completed updates. For D decisions,
frequency f, batch B and warm-up W, updates equal
$\max(0,\lfloor D/f\rfloor-\lceil\max(B,W)/f\rceil+1)$.
Thus C00 has 4,601 updates at 192 days and 18,425 at 768 days.
Matching nominal learning rates cannot equalize Adam and SGD steps.
Report realized update counts, copies, parameter changes and elapsed
time. Compare fixed day budgets, without claiming equal compute.

## Allocation and advancement

Each fit starts from scratch. All day ranges below are inclusive.
Within a tier use the first specified repetitions indexed by j from
zero. Call `phase5_seeds(5707, offset+j)` for independent role streams
(initialization, exploration, ties, replay and evaluation). Match the
run index and chronological scenario sequence across settings, sizes
and algorithms. Shared random numbers need not give identical draws
after paths diverge. Replications use disjoint training blocks. Sizes
are paired strata, never independent extra replications.

| Stage | Offset | First training ID for repetition j | Training days per fit, economical / balanced / comprehensive | Frozen validation IDs |
| --- | ---: | --- | --- | --- |
| Screen | 0 | 60120 + 192j | 192 / 192 / 192 | 70120–70135 |
| Finalist | 100 | 60700 + 512j | 384 / 512 / 512 | 70200–70231 |
| Confirmation | 200 | 62750 + 896j | 512 / 768 / 896 | 70300–70363 |

Evaluate halfway and at the fixed end. During confirmation also evaluate
the final policy on 70400–70431 at 0.5× and 70500–70531 at 3× offer
intensity. Each load has its own days. Pair methods **within** load.
These robustness runs require a reviewed evaluation-only arrival
multiplier adapter and matching-offer tests before launch. Retain the
same physical model and tariff. No confirmation feedback enters tuning.

Even the largest training blocks end at 60695, 62747 and 69917.
Use only the enumerated Phase 5 partitions. Retire the entire development
pool including the diagnostic days, pilot training 60000–60003, pilot
validation 70000–70001 and test fixtures such as 60101 and 70100.
Check new IDs against the consumption ledger before generating any
day. Stop on overlap. Keep Phase 4 evidence separate and all 256
reserved Phase 6 scenarios sealed.

| Tier | Screen and finalist sizes | Screen settings × repetitions | Finalists per algorithm × fresh repetitions | Confirmation repetitions per size |
| --- | --- | --- | --- | ---: |
| Economical | 2 | 12 × 1 | 2 × 2 | 3 |
| Balanced | 2, 3 | 14 × 2 | 3 × 3 | 5 |
| Comprehensive | 2, 3, 6 | 16 × 3 | 4 × 4 | 8 |

* Screen separately within each algorithm. Rank by the final checkpoint's
  arithmetic mean daily reward per charger, first across validation days,
  then equally across repetitions and station sizes. Higher is better.
  Require the complete planned panel, zero violations, finite results,
  successful reload and positive aggregate energy delivery at each size.
  Retain zero-service and failed outcomes in reporting. Exact score ties
  use higher pooled admitted fulfillment then lower candidate number.
  If fewer qualify than required, stop for review.
* Refit the top K on the fresh finalist block. Apply the same rule using
  only finalist outcomes and lock one configuration per algorithm across
  sizes. No checkpoint picking, substitution or pooling of earlier scores.
  Publish the finalist ledger and its digest before confirmation.
* Confirm both locked settings and C00 for each algorithm on **all four**
  sizes using independent training repetitions and unseen validation days.
  Reuse a C00 result once when selected. Keep the anchor even if its
  service is poor. No alternative is promoted after opening confirmation.
  Report failure if support is insufficient. This is internal confirmation
  conditional on selection. It cannot replace Phase 6.

## Measurement and inference

For every checkpoint retain per-day return
$G=-\mathrm{bill}-5\,\mathrm{shortage}$, bill in CU, unmet battery
kWh, delivered and requested energy, admissions, offers, rejections,
completion counts, charging opportunities, non-idle share, command
histogram, peak and average grid power and violations. Report both
pooled ratios of sums and daily means of defined ratios for admitted
and all-offer completion and fulfillment. Count undefined denominators
explicitly. Unserved rejected demand stays in the offered denominator.
Keep exploration and training returns separate from frozen summaries.
Retain Q and TD scales, loss, gradient norms, update count, replay
occupancy, wall time, peak RSS and storage.

Define contention before acting as summed available individual discrete
maxima exceeding the grid cap. Report its frequency, energy utilization
and opportunity use. This measure depends on past decisions. Stratify
also by the same days' exogenous requested kWh per charger to avoid
interpreting policy-dependent subsets as matched. Report all sizes and
loads separately, including the unconstrained one-point control.

On confirmation days run [all six online baselines](BASELINE_POLICIES.md)
with unchanged defaults and public inputs. Repeat random feasible per
training block. Set e to the evaluation stream from
`phase5_seeds(5708, 200+j)` and use the integer seed
`Random(f"ev-eval-v1/{e}/validation/{day_id}").getrandbits(64)`
for RandomPolicy. Reuse deterministic schedules across blocks.
Verify identical offers, prices and constraints for each comparison.
Exclude offline information from every policy and selection rule.

**Primary contrast.** Compare final C00 Double DQN minus C00 DQN
daily reward per charger at default demand, equally weighted across
2, 3 and 6 chargers. Show all size-specific estimates. Secondary paired
contrasts include final minus halfway, locked minus anchor, locked
Double minus locked DQN, and each locked method minus each baseline
(especially least slack time). These last comparisons include tuning
effects. Display reward, bill and service together with paired differences.
Report distributions by seed, worst days and failures. Examine load
sensitivity separately. Costs alone cannot rank schedules.

For confirmation, resample repetition indices and day IDs independently
with replacement at their original counts, using the same draws on both
sides and across matched sizes. Recompute ratios from summed numerators
and denominators. Use 10,000 crossed bootstrap draws with Python
Random(570709), loads in default, low, high order, drawing blocks then
days per draw. Use sorted nearest-rank 2.5% and 97.5% endpoints. Count
undefined draws and withhold an interval if any draw is undefined.
Treat missing paired fits as incomplete evidence. Never count decisions,
checkpoints or replicated deterministic baselines as independent units.
The small seed count, reused days, selection uncertainty and multiple
secondary contrasts limit inference. Intervals describe uncertainty
conditional on this design. No multiple-comparison superiority claims.

Preserve the [historical Phase 4 rule](COMPARISON_PROTOCOL.md) exactly
as a descriptive sensitivity check. Both paired 95% intervals for pooled
admitted energy fulfillment and completion must lie wholly within ±2
percentage points, and the bill difference interval must be entirely
negative for a supported saving at comparable service under that rule.
Show offered service as well. Distinguish service deficits, improvements
and unresolved equivalence. Before **any** Phase 6 access, justify
acceptable lost battery kWh and missed completions in operational units,
translate to margins, assess achievable precision on nonreserved data,
fix populations, contrasts and multiplicity treatment, and obtain
approval of a dated protocol. No final margin has been chosen.

## Compute, completion and stopping

One CPU worker, one thread. Counts include both learners. Confirmation
has up to four fits per size and repetition. Counts below assume no
duplicate anchor. Frozen totals count each scoring pass once before the
identical reload check. They exclude traditional baseline runs.

| Tier | Screen + finalist + confirm | Max fits | Train days | Frozen days | Projected serial hours | Estimated GB | Hard hours / GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Economical | 24 + 8 + 48 | 80 | 32,256 | 10,496 | 1.05 | 0.48 | 3 / 2 |
| Balanced | 112 + 36 + 80 | 228 | 101,376 | 21,248 | 2.74 | 1.40 | 7 / 5 |
| Comprehensive | 288 + 96 + 128 | 512 | 219,136 | 39,936 | 8.12 | 3.49 | 20 / 12 |

For example balanced screening uses 14 settings × 2 algorithms × 2
sizes × 2 repetitions. Its phases project to 0.33, 0.25 and 2.16 hours.
For each size use the [48-day measurements](DEEP_DIAGNOSTICS.md)
with batch 32 and replay 4096. Estimate seconds per fit by

$$
1 + D_{train}\,t_{train}/48
+ D_{frozen}(t_{eval}+t_{report}+t_{verify})/8.
$$

One second covers setup and two saves. The last term includes restored
scoring and approximates report time as linear in evaluation days.
Estimate decimal MB per fit as two policy files (each 0.40, 0.44, 0.52
or 2.47 MB in size order) plus 0.010 per training day, 0.003 per frozen
day and 0.10 metadata. These are planning estimates for compact daily
records. Training trace serialization, Double DQN overhead, repeated
startup, sustained thermal effects, baselines, resampling, final charts
and retries may change totals. Budget caps include those activities.
Baseline scoring adds 4 × 128 × (5 + repetitions) episodes when the
five deterministic schedulers are cached. Measure overhead on the first
complete matched block at each size and reforecast before continuing.
Do not extrapolate a two-worker speedup from short jobs.

**Approved tier — balanced.** It repeats screening on two
shared grids and retains five confirmation repetitions. Six-charger
performance is a transfer test of settings with freshly trained weights.
Economical screening is highly seed-sensitive. Comprehensive includes
six-charger selection and more seeds at greater cost.

**Operational contract.** Pin immutable job IDs,
configuration and source hashes, seeds, ordered scenario IDs, stream
roles and runtime versions. Persist started, failed or interrupted
attempts separately. Write model, compact daily metrics, timings and
digests, then reload, replay frozen evaluations and reconcile accounting
before atomic publication of a per-fit completion marker. Store the
manifest digest separately. On restart validate all expected artifacts
and provenance against the plan. Skip only verified completed fits.
For infrastructure interruption allow one fresh rerun from the same
initial seed and ordered inputs in a new directory within the same
cumulative limits. Frozen JSON lacks optimizer, target, replay and RNG
state. It cannot resume a fit midstream.

Check budget before launching each fit and at daily boundaries. Reserve
time and space for verification. Stop at the selected cumulative elapsed
or disk limit or 4 GiB process RSS, on incompatible records, validation
leakage, nonfinite quantities, absolute Q or TD or gradient norm over
100,000, broken accounting or any infeasible action. Preserve partial
data, report every affected job and pause for review. No automatic
replacement seeds, relaxed thresholds or advancement from incomplete
blocks.

## Balanced execution lock · 17 December 2026

This section resolves operational details before any new scenario or fit.
The other tiers remain historical planning alternatives. The original
proposal SHA-256 was
`36b847467b7d487e5205462e6f2b8d24462a4b3320263157b24df66d0d7c1d7e`.

* C00–C13 only. C02 uses integer floor lengths 7372, 19660, 29491.
  The constant C03 is 0.30 throughout. Master 5707 and run offsets above
  govern both algorithms. Double uses its existing additional tie stream.
  Identical initializations apply within architecture and station size.
* The historical ledger excludes 0–35399, 40000–40287, 60000–60003,
  60101, 70000–70001 and 70100. Ordered screen blocks start at 60120
  and 60312, finalists at 60700, 61212 and 61724, confirmation at 62750,
  63646, 64542, 65438 and 66334. Keep the 896 stride with 768 actual days.
  All five validation blocks are as above. Only nominal demand is trained.
  Both shifted intensities are off-distribution transfer.
* 112 × 192 + 36 × 512 + 80 × 768 = 101376 days at most. Evaluate
  half/end on 16, 32 or 64 nominal days respectively plus 32+32 shifted
  days at confirmation end. Total 21248 before reload, 5120 baseline
  episodes. An identical selected C00 saves 20 fits per such algorithm.
  No substitutions or extra seed replicates. Check positive summed battery
  kWh per size across the final panel. For an exact score tie pool admitted
  kWh across the entire panel before dividing. Lock stage choices and
  resolved jobs by SHA-256 before opening each subsequent partition.
* Use Python Random.randrange for each bootstrap index, with replacement,
  five block draws before day draws. Use endpoints at zero-based indices
  249 and 9749. Report sample SD, and distinguish block variability from
  daily spread. Stratify offered kWh per point below versus at or above
  the within-load and size median. Illustrate the first day per load and
  size, repetition zero. Use the first day of each such cell for both
  certified fractional bounds and bounded discrete searches (20000 states,
  200000 transitions, existing size restrictions). No extrapolation from
  those cases. Run hindsight separately after selection and scoring.
* Training uses the approved masked TD targets. Greedy scoring uses only
  public observation and settings. At each checkpoint compare independent
  restoration with the entire frozen panel, including actions. Archive
  timed evaluation separately from replay equality. Resample neither
  seeds nor attempts on scientific failure. Use serial execution and
  retain an elapsed-time log including interruptions. Enforce 25200 s,
  5000000000 bytes and 4 GiB RSS with room for verification. If a retry
  would breach a cap, halt. Reserve computation for reporting and checks.
  The protocol digest refers to this frozen file. Results and any
  subsequent discussion are separate records.
