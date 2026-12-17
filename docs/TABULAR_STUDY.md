# Step 4.6 protocol for tabular control

## Prospective design

Written before the pilot, replay and search. Preserve the [original
development evidence](TRAINING.md#development-diagnostic-results).
Its frozen means fell from −136.63 to −152.82 CU for Q-learning and
to −151.29 CU for SARSA. A smaller bill accompanied greater shortage.
No improvement is presumed. See the [course-grounded derivations](TABULAR_REPRESENTATION.md)
and [approved metrics](MDP_FORMULATION.md#13-evaluation-metrics-and-feasibility-reference).
This is a team experiment. None of its settings is a course requirement.

### Questions and hypotheses

1. Is the decline transient? More visits may improve validation return
   after an early decline. Compare frozen checkpoints along a fixed
   exploratory process with its uniform untrained reference.
2. Does zero initialization encourage choosing unseen actions over
   previously penalized ones? Compare initial values 0 and −25 CU
   at each resolution. The latter corresponds to the penalty on a
   5 kWh deficit, a scale probe that may still be optimistic for
   whole-day returns. Count unseen feasible alternatives, strictly
   preferred unseen choices and selected unseen pairs.
3. Do pooled states sacrifice distinctions, or are exact rows too sparse?
   Coarsening may improve reuse but hide urgent boundaries. Refinement
   may reduce aliasing while leaving more rows unseen. Measure coverage,
   visits and within-key variation in physical demand and remaining time.
4. Does exploration change frozen service? Vary the schedule at fixed
   learning rate. Separately change the learning rate at fixed schedule.
   Larger rates may respond quickly but produce more variable targets.
   Report mean absolute TD errors and variability across fits.
5. Do selected policies retain service under lighter and heavier traffic?
   Use frozen models only for load sensitivity. No robustness result
   enters the selection score.

### Fixed inputs and split

All runs use one 11 kW point, 11 kW grid, 0/5.5/11 kW commands, the
published synthetic tariff, 96 quarter-hours, efficiency 0.95, discount
1 and shortage penalty 5 CU per unmet admitted kWh. Use the approved
arrival model at multiplier 1 for training. Retain every empty day.
Preserve all generator, feasibility and reward definitions.

Reserve 0–9999 for development. Shuffle integers 10000 through 35399
inclusive once with Python Random(46017). Allocate consecutive slices
of that permutation in the following order. Record all IDs before
running any trial. Never construct a station or draw arrivals for the
reserved test slice.

| Slice | Count | Use |
| --- | ---: | --- |
| Training A | 15,000 | Three nonoverlapping blocks of 5,000 for budget and screening prefixes |
| Training B | 10,000 | Five fresh blocks of 2,000 for confirmation |
| Validation A | 48 | Matched budget and screening days |
| Validation B | 96 | Fresh matched confirmation days, also reused at alternate loads |
| Reserved final test | 256 | IDs only, sealed throughout Step 4.6 |

For a given stage and repetition use the same ordered scenarios for
both algorithms and all configurations. Every fit starts from scratch
with its own behavior seed, 600000 plus the deterministic trial index
in the ordered plan. Keep each stream continuous across days.
Use tie seed 460001 for every frozen nominal batch, reset once per
batch in fixed scenario order. Use the same convention at other loads.
Identical input seeds control exogenous variation. Divergent policies
can consume different random draws. Do not count matched days twice
when interpreting uncertainty.

### Stages and candidate choices

- Development only. Replay the Step 4.5 settings exactly, including
  behavior seed 7, tie seed 23, training 100–107 three times, probes
  108–111, linear 0.6 to 0.1 and alpha 0.2. Check every original daily
  action and metric and the final model. Keep the originals untouched.
  At 0, 8, 16 and 24 episodes examine greedy actions and a frozen
  exploratory replay at that block's last epsilon (initial 0.6 at zero).
  Also repeat with only the initial value changed to −25. This is
  explanatory work on four development days, excluded from selection.
- Budget. Three independent fits per algorithm, current bins, zero
  initial value, alpha 0.2 and constant epsilon 0.3. Evaluate after
  0, 100, 500, 2,000 and 5,000 episodes along each single trajectory.
  Constant exploration isolates exposure from scheduled decay. The
  untrained row ties all legal IDs. It is a shared random reference,
  with no independent fitting variation.
- Screen A. At 500 episodes cross alpha 0.05, 0.2, 0.5 and three
  schedules, each with three repetitions per algorithm. Use current
  bins and zero initialization. Constant 0.3, linear 0.6 to 0.1 over
  the full fit, or exponential max(0.1, 0.6 × 0.995^k) at zero-based
  episode k. Compare schedule packages, whose exploration totals differ.
- Screen B. For each algorithm fix its best A settings. Cross current,
  coarse and fine encoders with both initial values. Use 500 episodes
  and three repetitions per cell. Coarse uses four-step time blocks,
  energy edges 2.6125, 10.45, 20.9 kWh and deadline edges 1, 4, 16.
  Fine retains current settings except exact deadline edges 1–95.
  All retain pre-bin urgency, price bands and the exact live mask.
- Confirmation. Advance the two highest-scoring B cells per algorithm.
  Refit each on five new blocks for 2,000 episodes. Linear decay spans
  this new horizon, exponential retains its factor. Score on validation B
  at nominal load. Also evaluate at multipliers 0.5 and 3. Evaluate
  the uniform untrained reference on the same days for context.
  Recommend the better nominal mean per algorithm as a candidate
  for subsequent review, even if both perform poorly. Do not select
  a lucky repetition. Save all fits. No final-test evaluation.

### Scoring and inference

Maximize unrounded mean frozen daily reward over days then repetitions,
separately by algorithm and stage. Resolve exact ties by ascending
configuration ID. Use only validation A in screening and only nominal
validation B for final candidate selection. Never substitute price alone.
Report bills, unmet admitted kWh, pooled delivered/requested energy and
completion among admitted and all offers, rejected demand, peak power,
capacity violations, timing and empty days. Undefined ratios stay null.
Keep behavior returns separate from frozen returns. Report training
blocks and frozen checkpoints including unseen-state and pair rates
for multi-action choices and idle-only boundaries separately. A
strict optimistic preference requires an unseen maximizing ID above
every visited feasible estimate with at least one such estimate.

Compute sample SD and descriptive two-sided 95% Student t intervals
on independent fit means (critical values 4.303 for n=3 and 2.776
for n=5). For matched differences first subtract within the same
training block and validation day, then average days and form the
interval across blocks. Report 5,000 minus 100 and confirmation
winner minus alternative and untrained. These estimates condition
on the common validation days and tie stream. They omit validation
sampling uncertainty, adaptive selection and multiplicity. Screening
reuses days, small samples make normality fragile, and independent
policy seeds introduce noise. No transition-level inference, proof of
convergence, population ranking or claim of superiority.

### Resource limits and verification

Time a 100-day development-only calibration first. The Step 4.5
measurement of about 0.06 seconds per 24 days suggests about five
serial minutes for the 115,000 main training days before overhead.
Use up to four workers on the local MacBook. Limit to 115,000 main
training days, 96 replay days and the pilot, with a 30-minute wall
budget and a 2 GiB output target. Stop and report any failed audit
or incomplete stage without dropping trials. Exclude validation and
serialization from training timings. Report measured elapsed run time
separately. Verify all retained models, day counts, feasible selections,
empty days, energy, departures, bills and zero use of test IDs. Run
regression, analysis and HTML checks before review.
