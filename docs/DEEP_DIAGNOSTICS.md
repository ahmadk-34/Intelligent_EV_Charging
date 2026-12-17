# Step 5.7A · Development diagnosis and calibration

## Protocol fixed before execution

**Question.** Why did both short pilots complete zero validation sessions?
Can they learn a known terminal decision, how does behavior change with
more data, and what resources would a separate study require? Treat all
data here as exploratory. No advancement, tuning or confirmation uses
these outcomes. Keep [the MDP](MDP_FORMULATION.md), public encoding,
mask, published prices, day boundary, efficiency 0.95, discount 1 and
penalty 5 fixed. Do not regenerate pilot scenarios. Check the saved
artifacts and summaries directly.

### Mechanisms to distinguish

Page numbers are one-based PDF pages. The hypotheses, measurements and
numerical thresholds below are project choices.

* Lecture 6 p. 23 and Lecture 8 pp. 11, 24 motivate a one-step TD target.
  If a marginal grid kWh offsets a departure shortage, its eventual
  gain is $5(0.95)-c_t$ CU, at least 3.55 at the highest tariff.
  Its current reward contribution before departure is $-c_t$, versus
  zero for idle. Its **estimated** advantage is
  $-c_t g+\gamma(\hat V_{\rm charge}'-\hat V_{\rm idle}')$.
  An inaccurate continuation can favor idle. Marginal energy can
  instead displace another session or later cheaper charging. The
  single-session gain does not solve the station problem.
* Lecture 7 pp. 14, 24 and Lecture 8 p. 11 motivate checking value and
  feedback scales. At 40 kWh unmet, the penalty is 200 CU versus at most
  3.30 CU in a two-point interval. For TD residual e, our Huber derivative
  has magnitude $\min(|e|,\delta)$. At 200 and threshold 1 it is 1/200
  of the half-square derivative. This bounds an output derivative, not
  the gradient norm or Adam step. A higher threshold may restore signal
  or amplify noise. Compare residuals and norms across thresholds, not
  raw loss as a common utility.
* Lecture 7 p. 43 and Lecture 8 pp. 17–18, 22 motivate uniform replay.
  With M entries and K positive-penalty rows, expected count per batch
  is $BK/M$ and the no-penalty probability is
  $\binom{M-K}{B}/\binom{M}{B}$. A row can be replayed many times or
  never sampled. Measure actual sampled IDs, reuse and TD saturation.
* Lecture 6 p. 7 and Lecture 7 p. 24 motivate separating exploration
  from forced idle. With m feasible IDs including idle, random charging
  probability is $(m-1)/m$. If idle uniquely maximizes, behavior charges
  with probability $\epsilon(m-1)/m$. Few visits to non-idle columns
  restrict direct feedback. Count actual exploration draws on opportunities.
* Lecture 7 pp. 36, 46 and Lecture 8 pp. 18–20 explain the feedback
  loop and lagged targets. After D stored decisions there are
  $\max(0,\lfloor D/f\rfloor-\lceil\max(B,W)/f\rceil+1)$ updates
  at frequency f and warm-up W, and $\lfloor U/C\rfloor$ copies.
  One-step information may propagate slowly through many decisions.
  This is not a bound on neural generalization. More copies may speed
  propagation or destabilize learning. Double DQN separates online
  choice and frozen scoring, but cannot remove delayed credit assignment.

### Controlled check and matched fits

1. One 50 kWh vehicle arrives at step 95, leaves at 96 and needs
   2.6125 battery kWh. The last price is 0.30. For commands 0, 5.5, 11
   the rewards are −13.0625, −6.94375 and −0.825 CU. Full power uniquely
   maximizes return. Use three terminal transitions from the real simulator
   in catalogue order for 60 cycles. For both agents use zeroed affine
   weights, SGD 0.05, half-square, capacity/batch/warm-up 3, update
   every decision, hard copy every 8 updates. Expect full power and
   maximum error below 0.01 CU. A failure blocks the longer runs.
   This balanced supervised terminal subproblem isolates the update
   from exploration, delayed backup and extrapolation.
2. Both algorithms use one matched initialization, master 5701, run 0.
   Fit on development IDs 8000–8191 in order. Evaluate frozen greedy
   checkpoints at days 4, 32, 96, 192 on development IDs 8500–8507.
   Use two chargers, default offers, (128,128) ReLU, Adam 0.001,
   capacity 512, warm-up 32, batch 16, frequency 4, copy every 8
   updates, Huber 1 and linear epsilon 0.8 to 0.1 in 192 decisions.
   Compare this reference to three separate one-change probes per
   algorithm. Use 9,216 decisions for decay, or Huber 10, or copy
   every 64 updates. No crossed tuning grid. A single run cannot
   estimate initialization uncertainty. Protect matched validation
   days for future work by using only the development pool here.
3. Log daily costs, rewards, energy, admitted and all-offer fulfillment
   and completion, unmet kWh, violations, actions, charging opportunities,
   contention (sum of individually admissible maxima exceeds cap), exact
   replay coverage of shortage rows, Huber saturation, Q/target peaks,
   signed and absolute TD errors, loss and gradient norms. Keep learning
   and frozen diagnostics separate. Count a positive departure shortage
   above 1e−12 kWh. Count active intervals, not active plugs. Compare
   identical ordered offers, acknowledging policy-dependent feasibility.
4. Calibrate uninstrumented DQN on all four sizes, master 5701 run 1,
   48 days 8600–8647, replay 4096, warm-up 128, batch 32, other
   settings as reference. Evaluate 8500–8507 at the end. Contrast
   batch 16/capacity 512 on six chargers with the same warm-up and days.
   Time training, frozen evaluation, writes, reporting and reload checks.
   Count file bytes, recursively sized resident replay entries and process
   peak RSS. Compare two independent short three-point fits (runs 2,3,
   8 days 8700–8707) in serial and two spawned processes, including
   worker startup. Require identical scientific outputs. No parallel
   speedup assumption. CPU float64, deterministic algorithms, one thread.
5. Stop new work at 540 elapsed seconds, allowing cleanup within about
   ten minutes. Abort on nonfinite quantities, accounting errors, illegal
   actions, failed verification or absolute Q, gradient norm or absolute
   TD over 100,000 (engineering alarm, not a theoretical stability test).
   Keep incomplete attempts. Only a final hash-checked completion record
   permits skipping a fit. Restart incomplete fits from the initial seed
   in new directories. Never infer optimizer or replay state from a
   frozen checkpoint.

## Results and interpretation

### Reading the measurements

For the [approved targets](DEEP_CONTROL.md), write $F'$ for the next
feasible IDs and $\bar\theta$ for the last copied weights. On a live
transition the two target rules are

$$
y_{\rm DQN}=r+\gamma\max_{a\in F'}Q_{\bar\theta}(s',a),\qquad
y_{\rm Double}=r+\gamma Q_{\bar\theta}(s',a^*),\quad
a^*\in\arg\max_{a\in F'} Q_\theta(s',a).
$$

On termination $y=r$ for both. No maximization touches an empty mask.
Here $r=-c_t g_t-5u_t$ with grid kWh $g_t$ and departing unmet
battery kWh $u_t$. At $\gamma=1$ a later penalty has full weight in
the finite daily return. An earlier sampled transition still needs
the next estimate to reflect that penalty. Lecture 8 pp. 18–20
motivates this distinction. With detached targets and $e_i=y_i-Q_i$,
the batch gradient under our Huber convention is
$-B^{-1}\sum_i \mathrm{clip}(e_i,-\delta,\delta)\nabla_\theta Q_i$.
Loss saturation here always refers to the derivative magnitude.
The measured loss itself keeps growing. A small average loss can
coexist with severe shortage when few rows contain departure feedback.

### What the original pilots establish

Read the saved Step 5.6 files without rerunning their generators.
Across four training days DQN chose idle 345/384 times and Double DQN
349/384 times. Those totals include forced idle. Both saw 18 admissions,
completed none and had only 89 optimizer steps and 11 target copies.
The final epsilon floor applied from decision 192. Peak absolute
predictions were 4.43 and 4.50 CU versus targets 221.10 and 221.13.
In each fit 43/89 updates had at least one absolute error above 1.
This lower bound on affected batches cannot recover the sample-level
Huber fraction. The pilot files lack penalty labels per replay draw
and exploration branch logs.

The original [frozen trace check](DEEP_TRAINING.md) found zero active
decisions in 80 opportunities at each of the first three reviews,
then only seven active intervals over two days and no completion
among six admissions. Seven full 11 kW intervals can supply at most
18.2875 battery kWh together. Actual delivery was 9.14375 kWh across
the two days versus about 166.08 requested. This establishes severe
undercharging. It cannot identify which unserved sessions were
individually feasible or prove a single cause.

### Control and real-station checks

Both affine controls learned the unique full-power action. After 178
updates the predictions were −13.062500, −6.943750 and −0.825000 CU
(maximum absolute error below 4e−13). This confirms the direction
and size of the basic update under balanced terminal supervision.
The test removes delayed credit, neural interference and exploration,
and cannot test the difference between bootstrap rules.

The 8 exploratory fits each made 18,432 decisions and 4,601 updates.
No numerical alarm or constraint violation fired. The 8 fixed review
days together had 37 admissions from 50 offers. Day-level rates below
are equally weighted arithmetic means over defined days. Completions
are counts over the same 37 admissions. Changes in demand remaining
can change opportunities even with the same exogenous days.

**Frozen return curves in CU/day.** The default row extends the Step
5.6 settings with new seeds. The other three rows change exactly the
named factor. There is one training initialization per curve.

| Agent | Probe | Day 4 | Day 32 | Day 96 | Day 192 | Completed at each review |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| DQN | Reference | −641.1 | −527.1 | −411.5 | −424.7 | 0, 3, 14, 13 |
| DQN | Longer exploration | −696.9 | −551.5 | −393.1 | −432.7 | 0, 2, 14, 12 |
| DQN | Huber 10 | −566.5 | −328.9 | −321.1 | −316.2 | 2, 14, 21, 21 |
| DQN | Copy every 64 | −677.7 | −704.3 | −654.4 | −704.3 | 0, 0, 2, 0 |
| Double | Reference | −671.2 | −400.5 | −318.5 | −333.9 | 0, 16, 20, 19 |
| Double | Longer exploration | −701.2 | −597.1 | −342.8 | −372.6 | 0, 7, 19, 18 |
| Double | Huber 10 | −535.6 | −364.1 | −448.5 | −364.9 | 2, 18, 7, 16 |
| Double | Copy every 64 | −601.1 | −704.3 | −615.4 | −704.3 | 0, 0, 3, 0 |

**Day 192 frozen service.** Energy is admitted shortage in battery
kWh/day. F and C are mean daily fulfillment and completion percentages
(admitted/all offers). Active is non-idle over feasible charging
opportunities. Conflict counts are out of 768 intervals.

| Agent / probe | Bill CU | Unmet | F % | C % | Active | Conflict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN reference | 46.78 | 75.58 | 50.3 / 34.2 | 37.5 / 27.4 | 252/319 | 124 |
| DQN longer | 47.17 | 77.11 | 49.7 / 33.7 | 34.4 / 24.6 | 214/298 | 125 |
| DQN Huber 10 | 71.74 | 48.90 | 68.1 / 48.0 | 58.3 / 43.9 | 291/296 | 93 |
| DQN copy 64 | 0 | 140.86 | 0 / 0 | 0 / 0 | 0/406 | 176 |
| Double reference | 64.76 | 53.83 | 64.3 / 44.6 | 51.7 / 37.7 | 327/352 | 105 |
| Double longer | 54.19 | 63.68 | 57.5 / 40.5 | 48.5 / 36.2 | 259/332 | 138 |
| Double Huber 10 | 56.53 | 61.67 | 58.0 / 41.4 | 44.6 / 34.7 | 277/340 | 134 |
| Double copy 64 | 0 | 140.86 | 0 / 0 | 0 / 0 | 0/406 | 176 |

The following day 192 frozen command counts use permanent order
0,1,2,3,4,6. IDs 5,7,8 always exceed this grid cap.

| Probe | DQN | Double DQN |
| --- | --- | --- |
| Reference | 516,46,11,48,0,147 | 441,24,39,83,0,181 |
| Longer exploration | 554,26,33,0,0,155 | 509,16,55,11,5,172 |
| Huber 10 | 477,0,64,0,10,217 | 491,55,0,0,0,222 |
| Copy 64 | 768,0,0,0,0,0 | 768,0,0,0,0,0 |

### Training diagnostics

Means are across equal-sized optimizer batches. Q and target columns
give absolute peaks. The norm is the Euclidean parameter gradient norm.
Cross-threshold loss magnitudes have different meaning.

| Agent / probe | Q | Target | TD mean | Mean abs TD | Peak abs TD | Loss | Norm mean / peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN reference | 327.9 | 501.6 | −3.30 | 8.56 | 400.5 | 8.25 | 20.3 / 82.1 |
| DQN longer | 654.5 | 572.0 | −2.27 | 12.66 | 685.1 | 12.35 | 21.2 / 98.6 |
| DQN Huber 10 | 414.9 | 614.5 | −1.16 | 6.40 | 283.0 | 46.78 | 158.5 / 672.9 |
| DQN copy 64 | 113.6 | 498.8 | −6.14 | 6.55 | 491.8 | 6.33 | 4.6 / 35.7 |
| Double reference | 405.1 | 508.1 | −2.98 | 9.84 | 464.0 | 9.52 | 23.3 / 78.9 |
| Double longer | 364.2 | 478.8 | −2.82 | 7.99 | 349.1 | 7.69 | 17.5 / 60.0 |
| Double Huber 10 | 486.9 | 618.2 | −1.04 | 7.45 | 332.6 | 56.17 | 191.7 / 707.2 |
| Double copy 64 | 166.5 | 498.5 | −5.85 | 6.53 | 488.6 | 6.29 | 6.5 / 48.9 |

**Evidence by mechanism.**

- Over their first four days both new reference agents encountered
  19 penalty intervals out of 384. Of 1,424 sampled rows, 70 carried
  a penalty, representing 16 unique penalty intervals. 37/89 batches
  had none. Every penalty sample was in Huber's saturated region.
  Only 152 total samples (DQN) and 149 (Double) were saturated.
  Feedback was sparse, delayed and disproportionately clipped.
- By day 192 reference replay had touched 519/529 and 512/520 distinct
  penalty intervals. Of 73,616 draws each, penalty draws were 2,210
  and 2,173. Respectively 2,200 and 2,158 exceeded threshold 1.
  Exposure alone does not imply correct credit assignment to preceding
  actions. Higher threshold reduced these fractions to 1,727/1,960
  and 1,822/2,052, while substantially increasing gradient norms.
- On the first 204 training opportunities for each reference fit,
  54 used exploration, including 43 non-idle choices. Total non-idle
  counts were 80 and 62. Thus exploitation charged on just 37/150
  and 19/150 opportunities. Longer decay explored 153/201 opportunities
  for each agent and charged on 116 each, yet both early frozen policies
  completed zero sessions. Exploration and learned greedy use differ.
- Four days provide 89 updates and 11 copies. At day 192 there were
  575 copies with C=8 or 71 with C=64. Both delayed-copy runs ended
  completely idle even though mean loss was small. A zero bill cannot
  be interpreted as economic improvement. Both reference runs recovered
  some service by day 32 and regressed from day 96 to 192. Duration and
  target lag matter in these trajectories, with no evidence of monotone
  convergence. The original pilot cannot be causally decomposed from
  these fresh runs. Differences across the two algorithms, a single
  seed and eight reused days do not justify a winner.

## Calibration and reproducibility

The 17 fits and two controls finished in 122.10 seconds on Apple M3 Pro,
CPython 3.12.13 and PyTorch 2.15.0, measured after module import. The
fits performed 43,057 updates excluding controls. No grid violations
were recorded. Each time below is seconds for one fit, with eight frozen
days scored once and again from disk. Report includes replaying commands
and writing data. Verification includes rereading and hashing. Total
includes additional bookkeeping. Plot generation is separate.

| Chargers | Setup | Train | Days/s | Frozen | Save | Report | Verify | Total | Frozen conflicts / 768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .148 | 1.666 | 28.81 | .122 | .006 | .016 | .122 | 2.12 | 0 |
| 2 | .152 | 1.874 | 25.62 | .185 | .007 | .020 | .140 | 2.43 | 155 |
| 3 | .154 | 2.193 | 21.89 | .158 | .008 | .027 | .157 | 2.76 | 260 |
| 6 | .199 | 13.924 | 3.45 | .863 | .038 | .231 | .871 | 16.23 | 230 |
| 6 small | .208 | 10.334 | 4.64 | .883 | .038 | .232 | .915 | 12.64 | 230 |

| Chargers | Replay rows | Replay MiB | Process peak MiB | Policy bytes | Fit bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4096 | 3.20 | 296.9 | 395275 | 784497 |
| 2 | 4096 | 4.25 | 301.8 | 436670 | 827150 |
| 3 | 4096 | 5.32 | 304.6 | 510910 | 901434 |
| 6 | 4096 | 9.19 | 332.2 | 2463678 | 2860575 |
| 6 small | 512 | 1.13 | 332.2 | 2465027 | 2860653 |

Replay is a recursive object-size estimate of a tuple of resident
transitions, excluding allocator overhead and the ring container.
Peak resident memory is the cumulative process high-water mark including
libraries and earlier jobs. Equal peaks do not imply equal live usage.
Six chargers require 729 outputs and are substantially slower here.
The small contrast changes capacity and batch together. One observation
per setting cannot separate their effects or predict thermal throttling.

Two small matched jobs took 1.724 s serially and 2.624 s with two
spawned workers (52% longer, roughly 285 MiB peak each plus parent).
Both paired scientific hashes matched. Startup dominates such short
jobs, so plan serially until representative sustained scaling is measured.
Use the [prospective budget model](DEEP_RL_STUDY.md) for planning only.

### Reproduction and component guide

From the repository root, use the isolated environment. The second
command only reads completed fits and creates the local curves.

```sh
PYTHONPATH=src .venv-torch/bin/python -B -m experiments.diagnose_deep
PYTHONPATH=src .venv-torch/bin/python -B -m experiments.deep_diagnostic_report
```

* In `experiments/diagnose_deep.py`, Job and jobs define the fixed
  fit list. control builds the terminal check. opportunity counts action
  IDs and conflicts. Trace.begin resets the daily shadow station,
  select mirrors exploration, observe attaches insertion IDs to actual
  shortage events, and targets measures the sampled residuals before
  mutation. TracedDQN and TracedDouble attach those observers. They add
  timing overhead, so throughput uses the uninstrumented learners.
* describe replays frozen commands. checked validates job, source and
  output hashes. run isolates attempts. execute times, saves, reloads
  and verifies each fit. main sets the shared deadline, checks controls
  and compares worker modes. Timing on a restart includes skips and
  cannot replace fresh timing. A valid complete.json is published by
  rename only after successful checks. Missing markers allow a fresh
  fit. Damaged records stop reuse. These local checks detect accidental
  changes, without providing authentication against malicious rewriting.
* In `experiments/deep_diagnostic_report.py`, main aggregates verified
  records and panel draws common-scale charts and numerical tables
  at actual review days. Open the ignored local file
  `results/demonstrations/deep_57_diagnostics/curves.html`. Training
  means cover disjoint blocks. Frozen means use repeated review days.
* `tests/test_diagnose_deep.py` checks development partitioning,
  incomplete and corrupted records, known terminal actions, equality of
  instrumented and ordinary updates and parameters, timeout recovery and
  completed-fit reuse. Both suites discovered 548 tests. Core passed 484
  with 64 optional skips. The isolated environment passed all 548.
