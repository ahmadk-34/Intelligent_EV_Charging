# Step 4.7 · Locked one-point comparison protocol

This protocol precedes comparison-day generation. Freeze the
[Step 4.6 recommendations](TABULAR_RESULTS.md) and evaluate once.
Reruns may check reproducibility only. No fitting, parameter selection,
seed replacement, post-hoc exclusions or use of the 256 project-wide
final-test IDs. All design choices here are team research decisions.

## Questions and hypotheses

1. Does each frozen learner improve mean daily reward over Random?
   We hypothesize that learning reduces shortage relative to Random.
   Primary contrasts are each learner minus Random and minus Price-Aware
   at nominal load. Report every pair in every load regardless of sign.
2. Can either learner lower bills relative to Immediate or EDF at
   comparable service? Lower service can explain a lower bill. Test the
   joint service rule below. Price-Aware may exploit the known tariff
   while retaining service. One point removes priority competition,
   so several work-conserving baselines may coincide.
3. How much shortfall is physically unavoidable, how far are policies
   from hindsight, and how does load affect offered service? Expect more
   rejections at high load. Describe load differences separately.

## Locked population and decisions

- Use 96 independent seeded synthetic days per condition, in order.
  Assign 40000–40095 to 0.5×, 40096–40191 to 1×, 40192–40287 to 3×.
  These disjoint blocks are exclusive to this comparison. The previous
  [study split](TABULAR_STUDY.md) occupies 10000–35399 including its
  project-wide reserve. Development occupies 0–9999. No document
  allocates the final reserve exclusively to Phase 4.
- Generate offers once per day with the approved Poisson profile,
  multiplier, independent attribute stream, clipped stays and published
  tariff. Use the [MDP](MDP_FORMULATION.md) with one 11 kW point,
  11 kW grid, commands 0/5.5/11 kW, 96 quarter-hours, efficiency 0.95,
  γ = 1 and λ = 5. Keep offer order, admissions until departure and
  final-interval charging fixed. Every online selector gets only public
  information. Verify all sessions and prices against the same snapshot.
- Run Immediate, FCFS, EDF, LST and Price-Aware once per day. Run
  uniform feasible Random five times. For zero-based overall day i
  and repetition j = 0…4 use seed 4700000 + 5i + j for Random and
  4800000 + 5i + j for both learners' independent tie generators.
  Common seeds pair fits by matching training block. Actual draws may
  diverge. No random stream continues across days.
- Use all five episode-2000 policies per method with greedy masked
  selection and uniform ties. Q-learning fits 105–109 used α 0.5,
  linear ε 0.6 to 0.1, initial 0. SARSA fits 110–114 used α 0.5,
  constant ε 0.3, initial −25 CU. Both use coarse bins. Require
  the [locked file hashes](../configs/comparison_models.json),
  validated study assignments, exact public configuration, discount,
  visit totals and encoder. Compare estimates and visit ledgers with
  their initial state during and after evaluation. No learning.
- Expect 20 online runs per day, 5,760 episodes and 552,960 decisions.
  Keep every day, including zero offers, with zero additive totals when
  appropriate. Show an illustrative day per condition closest to median
  positive admitted demand, breaking ties by smaller ID. Default to
  repetition one. No outcome-based example selection.

## Estimands and analysis

Use [approved measures](MDP_FORMULATION.md#13-evaluation-metrics-and-feasibility-reference)
and [benchmark conventions](BASELINE_BENCHMARK.md). Daily reward
is minus bill minus five times admitted battery shortage in kWh.
Measure grid and battery energy, both populations' shortfall, fulfillment
and completion, rejection counts and rates, both peaks, violations,
session deficits, CU per delivered battery kWh, and the fraction of
decisions with unvisited training keys and chosen pairs. Split active
and idle-only coverage. Time public selection including mask handling
in microseconds per decision, excluding diagnostics, reset and transitions,
without a dedicated warm-up. Retain Phase 3 numerical tolerances.

Weight each day equally after averaging repetitions. For rate endpoints
divide sums of repetition-averaged numerators by corresponding summed
denominators. Recompute ratios in every resample. Zero denominators
are undefined, never zero. Report valid counts, means, medians and sample
SD across daily summaries, separately from pooled rates. Report variation
of fit means on common days. Relative difference = 100 × (A − B)/|B|,
undefined for B = 0. Higher reward means lower penalized cost.

For each load report absolute paired differences and pointwise 95%
percentile intervals for reward, bill, battery delivery, unmet energy
and pooled fulfillment and completion for both populations. Use 5,000
crossed bootstrap draws per condition with Python Random(470095 + load
index starting at zero). Draw 96 day indices then five training block
indices with replacement, independently. Share day draws across all
policies. Keep the selected block indices fixed across sampled days and
paired across learners. Each Random day already averages five independent
streams. Its Monte Carlo variation travels with the day. No resampling
of individual intervals. Interpolate percentiles at (n−1)p.
This describes day and empirical training variability conditional on
the earlier search. Five blocks give weak tail resolution. Crossed
resampling can overweight interaction noise. Intervals exclude model
selection uncertainty and multiplicity adjustment. Interpret descriptively.

**Practical service rule.** For this comparison only, require both
paired 95% intervals for pooled admitted energy fulfillment and
completion to lie wholly within ±2 percentage points for comparable
service. This allows two fewer completions per hundred admissions
and two fewer battery kWh per hundred requested. The narrow margin
limits the amount of service a cheaper policy could sacrifice. It is
a proposed engineering tolerance without empirical customer calibration.
If either interval lies wholly below −2 points, flag a demonstrated
service deficit in that measure. Otherwise distinguish unresolved
equivalence from higher service. Only label a bill reduction as supported
at comparable service if both service checks pass and the paired bill
interval is entirely negative. Show absolute magnitudes even when
intervals exclude zero. This rule does not set the final project margin.

## Privileged references and checks

Use the [existing certificates](OFFLINE_OPTIMIZATION.md) for both
objectives on all days. Hindsight knows the full realized future.
Certify both continuous flows, replay projections and include every
online run and executable projection in the feasible pool. Close each
objective only by exact rational equality or verified discrete search.
Attempt search whenever either is open, for every day, capped at 20,000
states and 200,000 transitions per problem. Record limits or failures
with null unresolved optima. Keep relaxed bounds separate even if the
discrete proof succeeds. A cost lower bound L and feasible cost I give
reward loss in [J−I, J−L]. A feasible delivery D and relaxed upper U
give service loss in [D−E, U−E]. Collapse only certified intervals.
Average bounds across all days, including empty-day ties.

Save assignments, hashes and software metadata before running.
Reconcile every command, session, energy flow, bill, penalty, reward
and objective. Abort on inconsistencies. Retain raw records, timing,
certificates, summaries and report locally. Reproduce scientific
records by replay excluding timings, and run regression and output checks.
