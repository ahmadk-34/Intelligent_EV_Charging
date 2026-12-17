# Step 5.7B · Numerical stability investigation

## Forensic plan fixed before reproduction

Question — can the locked Double DQN C06 trajectory reproduce the
day-418 alarm, and which sign and feasibility class contributed? Expect
the day-256 bytes and day-418 extrema to match on the original CPU
float64 stack. A mismatch limits any attribution. This is a single
forensic replay, excluded from all study panels and selection.

Read only the original started.json, days.log, half.json, failed.json
and provenance locks. Verify the 418-day prefix 61212–61629 before
creating a station. Master 5707, run 101, two chargers and every C06
setting remain fixed. Start at initialization, not the midpoint.
Omit detached validation, which has separate streams and no effect on
training. Do not construct confirmation days. Reproduce the existing
strict greater-than 100000 check on daily maxima of raw absolute Q,
absolute selected TD error and global gradient norm. Record first
crossing and daily extreme separately. Target magnitude is diagnostic.
Never advance to the next day after a crossing. Stop on any nonfinite
update, failed invariant, changed midpoint or resource alarm. Use an
exclusive sibling directory and a 420-second replay ceiling inside the
ten-minute diagnostic and cumulative seven-hour budgets. No second run.

### Expected scale and mechanisms

For admitted requests still outstanding or admitted later in the day,
let D be their outstanding battery demand in kWh. Let g be grid energy
per interval. With departures charged exactly once and γ = 1,

$$
G=-\sum c_t g_t-5(D-0.95\sum g_t)
  =-5D+\sum(4.75-c_t)g_t,\qquad -5D\le G\le 0.
$$

The inequalities use nonnegative prices at most 1.20 CU/grid kWh,
no overdelivery and no rejected-demand penalty. An admission requests
at most 100(0.80−0.10) = 70 battery kWh. Four intervals minimum parking,
a held slot after completion, no queue and end-of-day clipping allow
at most 24 admissions per point in 96 intervals. Only the last stay
can be truncated. Thus the day-wide feasible return and its conditional
expectations are bounded by [−8400n, 0] CU for n chargers. For 1, 2,
3 and 6 points the lower bounds are −8400, −16800, −25200 and −50400.
This bound applies to this generator and admitted demand, not arbitrary
user-supplied sessions. Unavailable actions have no feasible Q interpretation.
The affine output layer enforces neither inequality. The range is a
diagnostic, never a clipping or stopping rule.

For live successors with feasible set F, DQN uses the maximum frozen
value over F. Double DQN evaluates the frozen value at an online
maximizer over F, breaking exact ties with a separate stream. Terminal
targets are r. With detached y and e = y − Q(s,a), Huber's parameter
gradient is the batch mean of −clip(e,−δ,δ)∇Q. The bounded scalar
factor need not bound a growing network Jacobian. Report both networks'
L2 norms, replay exposure to departing shortages, signed errors and
pre-step raw values. Compare the triggering column with the sampled
action and current mask, not the successor mask.

The original [stop record](DEEP_STUDY_STOP.md) and
[protocol](DEEP_RL_STUDY.md) remain immutable. Lecture 7 pp. 24,
36 and 43 and Lecture 8 pp. 17–20 provide the existing grounding for
action-out approximation, off-policy replay, bootstrapping and delayed
target copies. The bound and diagnostic design above are project analysis.

## Findings · one reproduction only

**The extreme was positive, feasible, sampled idle.** The replay
matched the original day-256 serialized online model byte for byte
and reproduced all four day-418 maxima exactly. The original record
alone lost sign and column identity. The following attribution comes
from the deterministic reconstruction. The missing original daily
trace precludes comparing every original update.

| Update | Decision | Replay insertion | Original step | Action | Pre-step Q (CU) | Reward | Target | TD error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10017 | 40096 | 39634 | 81 | 0 | +100229.450 | −113.277 | +59587.273 | −40642.178 |
| 10021 | 40112 | 39633 | 80 | 0 | +100282.443 | 0 | +100229.450 | −52.993 |
| 10024 | 40124 | 39632 | 79 | 0 | +100122.923 | 0 | +99982.607 | −140.316 |

Decisions and insertions start at 1. Within-day steps and minibatch
rows start at 0. Training day 418 used seed 61629. All three offending
rows came from training day 413 (61624), steps 79–81, sampled out
of chronological order. All were live with mask bits 95, allowing
IDs 0, 1, 2, 3, 4 and 6. Column 0 commands (0,0) kW. The peak was row
13 in batch 10021. Idle was available and actually taken despite other
feasible choices. This does not establish whether that earlier choice
was exploratory. Only three raw cells crossed the Q limit.

The day ended at update 10025 as required by the original check.
In the peak row, a zero reward and an already excessive continuation
produced a target of +100229.450. Subtracting the current prediction
gives only −52.993 CU. A relatively small residual can accompany a
large absolute value error. The preceding target copy was at 10016.
The target for insertion 39633 equals the next insertion's idle prediction
at 10017. This is consistent with lagged bootstrapping through consecutive
states. It does not identify the original source of overestimation.

### Growth and replay evidence

Values below use pre-update minibatch outputs for the stated day and
post-update end-of-day Euclidean parameter norms. Maxima in separate
columns need not occur in the same batch.

| Day | Online norm | Frozen norm | Feasible Q min | Feasible Q max | Infeasible Q max | Peak gradient norm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 22.94 | 22.94 | −1.34 | 0.84 | 0.86 | 0.70 |
| 96 | 32.63 | 32.63 | −354.52 | 110.60 | 174.10 | 58.52 |
| 192 | 44.17 | 44.17 | −69.43 | 1959.12 | 2300.17 | 178.76 |
| 256 | 60.92 | 60.91 | −1243.23 | 6325.00 | 6936.18 | 413.66 |
| 320 | 84.38 | 84.36 | −82.62 | 20925.92 | 15851.85 | 975.94 |
| 384 | 108.09 | 108.11 | 3286.53 | 67635.48 | 27584.45 | 1937.31 |
| 417 | 120.14 | 120.11 | 7240.11 | 98838.00 | 50635.59 | 3380.69 |
| 418 | 120.49 | 120.50 | 7440.60 | 100282.44 | 51871.09 | 3210.80 |

The online norm grew from 22.926 at initialization to 120.493, about
5.26 times its initial size. The largest gradient norm over the run
was 4112.745 on day 408. Overall feasible predictions ranged from
−3053.893 to +100282.443, infeasible predictions from −833.498 to
+51871.095. Feasible predictions first exceeded +1000 on day 162,
+16800 on day 314 and +50000 on day 366. Any strictly positive true
feasible return is impossible. A transient small positive estimate at
initialization is expected with unconstrained affine outputs.

| Training days | Batches with every feasible Q positive / total | Mean absolute TD | Mean daily return | Pooled admitted fulfillment |
| --- | ---: | ---: | ---: | ---: |
| 1–96 | 0 / 2297 | 8.89 | −485.05 | 33.3% |
| 97–192 | 0 / 2304 | 41.50 | −248.18 | 72.0% |
| 193–256 | 237 / 1536 | 189.21 | −275.02 | 66.8% |
| 257–320 | 521 / 1536 | 556.74 | −359.65 | 55.0% |
| 321–384 | 969 / 1536 | 1718.34 | −491.11 | 31.9% |
| 385–418 | 816 / 816 | 3437.48 | −646.37 | 8.2% |

These are descriptive post-hoc windows on changing training days under
epsilon-greedy behavior. They do not provide paired frozen comparisons.
On day 418 the single training return was −685.95 CU, bill 8.30 CU,
delivery 9.30 kWh, unmet demand 135.53 kWh and one completion out of
five admissions. No capacity violation occurred in the 418 days.

* 40128 decisions, 10025 optimizer updates, 1253 target copies.
  The first update followed decision 32, then every fourth decision.
  Of 320800 sampled rows, 3333 were terminal. All terminal targets
  matched the immediate reward exactly.
* There were 1108 insertion rows with a departure shortage above
  1e−12 kWh. Replay touched 1106 of them, drawing 8876 penalty rows
  (2.77% of samples). 4261 batches contained none. 8853 of 8876 penalty
  samples (99.74%) had absolute error above the Huber threshold of 1.
  High coverage rules out wholesale omission of penalty transitions.
  It does not establish correct credit assignment. Terminal and
  penalty counts overlap and cannot be added.
* For a full buffer the per-update inclusion probability is 32/512.
  About 128 updates occur during a full residence, giving approximately
  eight expected uses. Start-up and end effects change individual exposure.
  The three crossing rows were sampled 8, 7 and 10 times respectively
  in the order in the first table.

## Independent source review

| Component | Check and conclusion |
| --- | --- |
| Station and deep_episode | The step charges before releasing departures. One post-charge shortage penalty enters the scalar reward. No penalty is added in learning. The terminal step closes the day. |
| replay.py | Transition enforces current feasibility, successor width, idle availability on live rows and empty terminal masks. FIFO replacement and uniform sampling without replacement use a private RNG. The verifier checked distinct insertions within every batch and ages within the active buffer. |
| dqn.py | targets initializes from immediate rewards and processes only live successors in no_grad. The target copy supplies masked maxima for DQN. The loss gathers feasible current commands. Observed maximum absolute Q covers all columns. |
| double_dqn.py | The online mask precedes maximization. Exact ties consume only the bootstrap RNG. Frozen gathering uses that same feasible index. The bootstrap seed comment about tags 0–4 is stale. Actual role tags are 1–5. Bootstrap shares low bits with evaluation but uses different high bits. The full seeds here are distinct. |
| torch_network.py | Raw scores must be finite. Masking fills a copy with negative infinity. The batch mean uses one selected column per row. Huber threshold 1 limits the output derivative, with no parameter-gradient clipping. |
| Optimizer and sync | Adam receives only online parameters, fixed LR 0.001 and fresh gradients after zero_grad. Target parameters are independent, detached and copied after every eighth completed optimizer step. All observed learning rates, copy events, target detachment and copy equality passed. |
| balanced_run.py | The day-level all-column monitor behaved as specified. Its in-memory trace is lost when fit raises before data.json publication. The original runner also treats caught exceptions as failed attempts. Distinguish verified infrastructure interruptions from scientific failures before any continuation. |

**Verdict.** No demonstrated systemic error in Bellman construction,
masking, terminal handling, reward accounting, sampling, optimizer
application or copying invalidates the previous fits. There is an
evidence-retention defect in the original runner. The data support
a persistent positive prediction instability affecting actual feasible
backups. Interference through shared features, correlated targets,
weak relative corrective gradients on extreme residuals and amplification
through repeated bootstrapping are plausible. No intervention isolated
these mechanisms. This single trajectory cannot establish a batch-size
effect, universal divergence or an algorithm ranking.

## Versioned diagnostics and verification

* `experiments/stability_v2.py` adds an exclusive Journal. durable
  persists standalone records. emit writes a chain-linked JSON line
  followed by flush and fsync. fail binds the failure to the last
  digest. records checks the chain, rejecting damage and accepting
  an unterminated last line only in explicit interrupted-prefix mode
  without a failure marker. A hard kill may leave an incomplete prefix
  without a failure marker. Neither case can produce a success marker.
* Observer.attach records initial norms and streams. meter associates
  insertion numbers and actual shortages with live replay objects.
  targets calls the original target method once and recomputes raw
  pre-step outputs without gradients or random draws. _update delegates
  learning to the original method and verifies the peak, LR, target
  detachment and synchronization. ObservedDQN and ObservedDouble
  attach this observer to the original classes. recorded_day mirrors
  the station loop and records complete service and reward accounting.
  stop_if_unstable records first and peak update indices at the original
  end-of-day boundary. The observer cannot choose or modify an action.
* Each stats vector contains count, minimum, mean and maximum. Empty
  classes are null. Norms start with the global L2 norm followed by
  per-layer weight and bias norms. prefix stores cumulative within-day
  return, cost, delivery, admissions, completions, rejections and unmet
  kWh through the current update. witness identifies the largest
  raw magnitude with signed value, mask, sampled action and TD data.
  above_limit retains all offending output cells. Trainable and frozen
  parameter norms follow the step. No optimizer restart is implied.
* `experiments/forensic_c06.py` validates hashes and the exact consumed
  prefix before building stations. It refuses an existing output
  directory and publishes only forensic evidence. The preserved run is
  under `results/demonstrations/deep_stability_v2/`. Do not rerun.
* `experiments/verify_stability.py` reads the journal, verifies provenance,
  checks decision and target-copy clocks, reward and energy identities,
  sampled insertion membership, witness actions and the original alarm.
  From the root run
  `PYTHONPATH=src .venv-torch/bin/python -B -m experiments.verify_stability`.
* `tests/test_stability_v2.py` tests interruption, corruption, torn lines,
  exclusive creation, strict threshold behavior and observer neutrality.
  On development days 42 and 117 both implementations matched their
  originals exactly in actions, metrics, optimizer updates and state,
  model bytes, replay RNG and policy streams. The first corruption test
  changed no bytes because the key was followed by another key. Correcting
  the fixture and explicitly checking the target bytes fixed that test.

### Evidence register

| Item | SHA-256 |
| --- | --- |
| Original balanced tree, canonical relative path to file digest map | `5b428fc4c6316e1c44246d96605085991ee0e35e0a5672c4a31038b4eda56aa6` |
| Forensic trace.jsonl | `97e6f22536d3735edb36d37a505db06909bc8fba1599c7ec14a324bb80bd039e` |
| Forensic failed.json | `6739cf0be0881a58e9dc70df8fb6d154ea3a010da1e13128e6c43bb0b00e7f1c` |
| Forensic usage.json | `f5e824943b07e2f43ae7717884f968bc8463a23e375ad4318d8dfc89a1a24157` |

The local chain and independent hashes detect accidental damage. They
are not external signatures. Original hashes are in the stop record.
Both suites discovered 563 tests. The isolated environment passed 563.
Core passed 492 with 71 optional skips. The [amendment proposal](DEEP_RL_AMENDMENT.md)
covers resource accounting and the next decision.
