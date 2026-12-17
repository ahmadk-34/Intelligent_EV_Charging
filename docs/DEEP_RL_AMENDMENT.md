# Step 5.7B · Proposed numerical failure amendment 1

**Draft for project-owner review, 17 December 2026. No permission to
resume is implied.** This amendment follows observed outcomes. It
cannot be represented as part of the original preregistration. The
[locked protocol](DEEP_RL_STUDY.md) stays byte-for-byte unchanged at
SHA-256 `aa1ac96cb449b08d0a8804ca22bed9af03d5600b2cd11fca93a06947957609ac`.
The [stop record](DEEP_STUDY_STOP.md) and [forensic review](DEEP_STABILITY.md)
remain distinct. Any approved revision must be hashed separately,
linked to the original lock, and frozen before another study fit.

## Why the original selection cannot proceed

The second two-charger Double DQN C06 fit crossed the raw absolute Q
limit on day 418. One forensic replay on its consumed prefix recovered
a positive, feasible, sampled idle prediction of 100282.443 CU. The
checkpoint bytes and alarm agree. No systemic implementation defect
was identified. The evidence retention gap has a versioned remedy.
The original complete-panel eligibility requirement cannot be met by
that candidate. Its first successful fit and its failure both remain
in the scientific record.

## Proposed rules for the existing finalists

1. Preserve screening and the original finalist assignments, seeds,
   order, validation blocks, checkpoints, objective and all three
   strict daily limits. If any minibatch has raw absolute Q, absolute
   selected TD error or gradient norm **greater than 100000**, retain
   its event and stop that fit at the existing day boundary. An exact
   100000 does not trip the rule. A nonfinite computation terminates
   immediately. Never use terminal bootstrapping or change the guard
   to a feasible-only guard. No clipping, optimizer change or new search.
2. A numerical failure in either size disqualifies the entire
   algorithm–configuration pair from recommendation. Apply symmetrically,
   including the observed Double C06 failure. No new candidate enters.
   Preserve every result and the assigned-slot denominator. No invented
   score, missing-value imputation or retry for a scientific failure.
   On another numerical failure, preserve the original pause for review.
   On a systemic implementation defect, stop and identify affected
   manifests and the necessary new evidence before proceeding.
3. Recommend finishing the 28 unstarted assignments exactly once, subject
   to approval and limits. Four are Double C06 stability observations
   only, one two-charger and three three-charger fits. They cannot
   restore eligibility. These are previously scheduled distinct jobs.
   The same block index is paired across sizes and methods.
   In the finalist panel there are three independent training
   blocks shared across **two** station sizes. Report failures by size,
   block and day, including all missing slots, without estimating a
   population failure probability from six dependent outcomes.
4. Require three successful independent repetitions at **each** finalist
   size, all six verified fits, complete validation days, finite values,
   positive aggregate delivered energy per size and no violations for
   every eligible recommendation. Average final daily return per charger
   equally across blocks and sizes. Resolve exact ties by higher pooled
   admitted fulfillment and then lower candidate number. Use only
   finalist evidence for ranking. Exclude the forensic replay entirely.
   If an algorithm has no eligible candidate, halt. With one eligible
   candidate, identify it explicitly as the sole eligible survivor.
5. Before confirmation, publish an immutable decision ledger containing
   all successes, failures, reasons, original job IDs, selection scores,
   amendment and code hashes. A separate review must verify the new
   dispatcher, cross-version manifests, resource ledger and interruption
   behavior. The current v1 runner deliberately refuses a failed marker.
   Never edit that marker to make it continue.
6. Confirmation remains sealed until explicitly authorized. Preserve the
   five matched repetitions, sizes, conditions, C00 primary contrast
   and locked analysis. A C00 failure precludes recommending it under
   the same rule. If an anchor fails, pause for explicit review of the
   fixed primary comparison. Never substitute a different anchor.
   A confirmation failure cannot trigger retuning, a replacement or a
   successful-only interval. An incomplete contrast remains unresolved.
   No Phase 6 scenario or service-margin calibration belongs here.

## Reporting and selection effects

The observed screen leader for Double DQN is now disqualified under the
proposal. Its 0.143 CU per charger screening lead over C01 was small.
This amendment conditions recommendations on observed stability and
changes the number of eligible alternatives asymmetrically. Successful
survivors may overstate reliability. Report original ranks, stability
outcomes and completed-fit descriptive results separately. Do not pool
the failed prefix with full-horizon scores. A later confirmation would
estimate performance conditional on this amended selection process,
without accounting for all selection uncertainty. Preserve C00 pairing,
the historical ±2 percentage point sensitivity check and the original
limitations on five blocks and multiple secondary comparisons.

## Budget reconciled before any possible continuation

| Phase | Attempts | Training days |
| --- | ---: | ---: |
| Completed screening | 112 | 21504 |
| Completed finalists | 7 | 3584 |
| Failed finalist | 1 | 418 |
| Unstarted finalists | 28 | 14336 |
| Confirmation if Double selects C00 | 60 | 46080 |
| Confirmation if Double selects C01 | 80 | 61440 |

DQN finalists are C01, C05 and C08, so its C00 anchor always requires
separate fits. The Double alternatives under this proposal are C01
and C00 if both remain eligible. The resulting maximum remaining work
is 88 or 108 fits, 60416 or 75776 training days. Including the failed
attempt, those paths total 208 or 228 study attempts and 85922 or
101282 training days. No spare attempt is assumed for the larger path.
A verified infrastructure interruption may be restarted from scratch
only under the existing rules and only within **all** remaining limits.

The authorized 418-day forensic replay is a separate diagnostic. Count
its cost and storage, never a new study repetition or a replacement.
If applying the day and attempt ceilings to **all** physical executions,
including this forensic pass, the larger path would reach 229 starts
and 101700 days. Confirm the separate diagnostic classification before
any continuation. Never change candidate selection to fit a budget.

* Original elapsed ledger 1221.569 s. Forensic run 23.803 s, peak RSS
  297680896 bytes. Exact combined logged sessions 1245.373 s. The two
  regression commands took about 24.25 additional wall seconds. Short
  read-only checks and preflight tests were outside those session clocks.
  Reserve the entire 600 seconds authorized for this review, inclusive
  of the reproduction and checks, for conservative future accounting.
  Charge 1821.57 seconds against 25200. At most 23378.43 seconds
  (6 h 29 min 38 s) remain under this reservation. No charged seconds
  were written into the original study directory.
* Original artifacts 147716482 bytes plus forensic 17219096 bytes =
  164935578 bytes counted against 5000000000. Remaining 4835064422.
  The original runner counts only its own directory. Any new dispatcher
  must sum **all** directories and session charges including retries.
* Observed two-charger finalist mean 21.93 seconds per fit. Scaling by
  the screening time ratio 9.77/8.38 for three chargers yields about
  680 seconds for the 10 + 18 remaining finalists before extra logging.
  Retain the original 2.16-hour 80-fit confirmation estimate, scaling
  to 1.62 hours for 60 fits. A planning allowance of 0.014 seconds
  per training day approximates the observed difference between
  forensic and earlier two-charger per-day timings. This is a rough
  proxy with different workloads. Combined remaining estimates are
  **2.04 hours for 88 fits or 2.64 hours for 108 fits**, before final
  analysis, conventional policies, verification, reports and possible
  interruptions. Six-charger instrumented timing remains unmeasured.
* At the observed forensic density (about 1718 bytes per update), raw
  journals could add roughly 2.49–3.12 GB to compact fit artifacts.
  Combined with the original 1.40 GB planning envelope and the forensic
  files, the upper projection approaches 4.54 GB. Larger masks, action
  lists and diagnostic tails could exceed it. Before launch validate
  storage forecasting and durable chunk compression on existing data.
  Require a verified aggregate byte counter, sufficient finalization
  reserve and reforecast after the first matched block at each size.
  Stop if the budget cannot support the full remaining panel. Never
  reduce repetitions, omit failed evidence or start an unapproved stage.

Only the single authorized forensic reconstruction and development
regression fixtures ran during this investigation. No study results have been reclassified.
