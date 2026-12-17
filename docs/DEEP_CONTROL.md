# Masked deep control

## Step 5.4E · Derivation before implementation

Page numbers refer to the local PDFs, counting the title as 1. Lecture 3
p. 28 derives Bellman optimality. Lecture 6 pp. 7 and 23 connect
epsilon-greedy behaviour with an off-policy maximum. Lecture 7 pp. 14,
24, 36, 43 and 45–46 cover gradients, action-out values, the deadly
triad, replay, optimizers and DQN. Lecture 8 pp. 9–11 and 16–19 explain
autodiff, the stopped target, correlated data and target networks.
The equations below specialize these ideas to our [MDP](MDP_FORMULATION.md).
The clock, mask conventions, seeds, counters and pilot constants are
engineering choices. No hyperparameters have been selected scientifically.

Write $F(s)$ for the feasible permanent IDs at a live boundary. With
time in the state, conditional expectation over physical transitions gives

$$
Q^*(s,a)=\mathbb E[R+ \gamma V^*(S')\mid s,a],\quad
V^*(s')=\begin{cases}0&\text{terminal}\\
\max_{b\in F(s')}Q^*(s',b)&\text{live}.\end{cases}
$$

This describes the physical model. The network sees the lossy public
encoding $x$ and predicts all catalogue entries at once. Reusing the
[verified backend](BACKEND_EQUIVALENCE.md), replace the expectation with
a sample, and replace the continuation with a frozen approximation.

$$
y_i=\begin{cases}r_i&d_i=1\\
r_i+\gamma\max_{b\in F_i'}q_{\bar\theta}(x_i',b)&d_i=0,\end{cases}
\qquad \delta_i=y_i-q_\theta(x_i,a_i).
$$

The reward already subtracts the bill and 5 CU per unmet admitted battery
kWh on departure. Use it once. The horizon is 96 intervals, so the
approved undiscounted $\gamma=1$ accumulates one finite day. Filter live
rows before inference. Multiplying an empty maximum by zero is undefined.
The target is detached. Only online parameters receive gradients.

Let $G$ be the exact feasible maximizing set of the online network.
Every feasible ID has exploration mass $\epsilon/|F|$ and each member
of G additionally gets $(1-\epsilon)/|G|$. Other IDs have zero mass.
Keep RNGs for exploration and tie-breaking separate. Reuse the existing
constant, linear or exponential schedule with its index measured in
completed decisions and clamped to its last index. Replay stores public
vectors, packed masks, selected ID, reward and termination. Uniform
sampling without replacement reduces adjacency but the same experience
can be used again in later updates.

Use $L=B^{-1}\sum_i\ell(-\delta_i)$ with fixed targets. Half-square
gives $\nabla L=-B^{-1}\sum_i\delta_i\nabla q_\theta(x_i,a_i)$.
Huber replaces the TD error in this gradient by its clipped value.
SGD subtracts the learning rate times this gradient. Adam uses moving
averages of the gradient and squared gradient, bias correction and a
stabilized denominator. Its defaults here are 0.9, 0.999 and $10^{-8}$.
Use no momentum in SGD and no weight decay or gradient clipping. Log the
unmodified Euclidean gradient norm. Scalar losses, TD errors, absolute
estimates and gradient/parameter finiteness guard against numerical
failure. Very large finite estimates can still signal soft divergence.
Replay mixes old policies with greedy bootstrapping and function
approximation. This is the deadly triad. Lagged targets limit immediate
feedback without guaranteeing stability or convergence.

Copy online parameters at construction into independent target storage.
After each stored decision numbered t starting at 1, update once when
$t\bmod f=0$ and replay has at least the warm-up count and batch size.
After each successful optimizer update numbered u, hard-copy online
weights when $u\bmod C=0$. Both counters persist across days. No target
calculations or copies advance the environment counter.

**Worked check.** For reward −1.65, next target scores [−3,−1.5,999]
and mask [true,true,false], the target is −3.15. With old prediction
−4 the TD error is 0.85, half-square is 0.36125 and its derivative is
−0.85. An isolated bias with SGD rate 0.2 becomes −3.83. A terminal
reward −0.30 yields exactly −0.30 even if all next scores would be huge.

### Implementation and gate

[The agent](../src/ev_charging/agents/dqn.py) keeps all schedules in
DQNConfig, reuses Exploration and the five phase5_seeds roles, and calls
features_tensor at the CPU boundary. DQN.select consumes only current
features and mask. epsilon reads the decision clock. observe appends
a validated transition, checks readiness at max(batch,warmup), samples
and invokes _update. targets drops terminal rows before _continuation.
_synchronize copies tensors without aliasing. Update records replay
occupancy, counts, loss, signed/absolute TD errors, absolute value and
target peaks, gradient norm and whether this step copied parameters.
The seconds counter separates stage costs. A failed update latches the
failure, including counters, and the run must be discarded. There is no
claim of optimizer rollback after a nonfinite step.

[Fixtures](../tests/test_dqn.py) verified the worked result, huge
infeasible scores, mixed targets and terminal-only batches, disjoint
storage, schedule and sampling clocks, SGD, Adam and failure handling.
The first targeted run exposed an incorrect call to ReplayBuffer.ready.
Using its single threshold argument fixed the call. All ten new tests
and all 517 isolated regressions then passed. No optimizer was selected
by performance.

## Step 5.4F · Integration protocol

**Question.** Can an online learner complete a day without violating the
station invariants, and what is the cost on this computer? Expect feasible
actions, real parameter changes, no terminal bootstrap and correct
post-update copies. Use three consecutive development days (42, 117,
731) per size, the default published prices and arrivals, one independent
learner per size, two ReLU layers of 128, Huber 1, Adam 0.001, capacity
512, warm-up 32, batch 16, update every 4 decisions, copy every 8
updates, linear epsilon 0.8 to 0.1 over 192 decisions, master 5405.
This is a bounded systems diagnostic with 1,152 decisions. No tuning.

Reuse the station's public encoding and metrics. At each interval
independently reconcile the bill with price times grid kWh, battery
gain with efficiency times grid kWh, energy conservation, departure
penalty and observed reward. Audit all sessions at day end through
the existing recording checks. A terminal successor has no next actions.
Reject capacity violations. Measure elapsed monotonic time, including
episode creation and logging but excluding learner setup. Separate
time spent in simulation, encoding, action choice, replay, target
construction, forward/loss, backward/norm, optimizer/checks/copies and
in-memory recording. Time JSON serialization separately. Report wall time
residuals rather than forcing components to sum. Peak process RSS is
cumulative, including libraries. A proportional budget extrapolation
assumes comparable update rate and workload, with no claim about learning.

### Observed station integration results

[train_day](../src/ev_charging/deep_episode.py) keeps an episode trace
outside the agent, calls reconcile for interval accounting, then uses
the established episode_record checks and summary definitions.
TrainingDay keeps diagnostics and clocks. station checks a positive
scenario allow-list before arrival generation. Only encoded observations
and masks reach select. Only public transitions reach replay. Tests
inspect the arguments, replay chain, final mask, accounting, deterministic
repeat and wrong-role rejection. Run the [integration diagnostic](../tests/check_deep_integration.py)
with `PYTHONPATH=src .venv-torch/bin/python -B -m tests.check_deep_integration`.
measure checks learning, timings and clocks. main emits provenance and
per-day results. The local record is
`results/demonstrations/torch_step54f/integration.json`.

Each size used run index N, completed 288 decisions and 65 updates,
copied after updates 8 through 64 in increments of 8 and recorded
three terminal transitions. All learned and target parameters were
independently stored and both networks changed. Zero capacity violations.
The [integration regressions](../tests/test_deep_episode.py) and full
isolated suite passed (523 tests). No development result sets a service
standard. The one- and two-charger learners completed **zero** sessions.

| N | Completed/admitted | Delivered kWh | Unmet kWh | Return CU | Peak gradient norm | Peak absolute Q |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0/5 | 23.51 | 95.80 | −500.46 | 1.814 | 3.384 |
| 2 | 0/13 | 87.52 | 323.05 | −1671.37 | 2.021 | 3.860 |
| 3 | 1/18 | 176.88 | 410.93 | −2173.78 | 1.606 | 3.312 |
| 6 | 10/51 | 776.26 | 842.17 | −4747.90 | 2.100 | 3.591 |

Elapsed milliseconds across three days on this M3 Pro, fixed run order
1, 2, 3, 6, one CPU thread, no discarded warm-up. The first case includes
cold overhead. Logging includes trace aggregation and the daily audit.
Optimizer time includes safety checks and copies. Serialization is extra.

| Stage | 1 | 2 | 3 | 6 |
| --- | ---: | ---: | ---: | ---: |
| Simulator | 5.19 | 6.18 | 8.56 | 91.24 |
| Encoding | 3.03 | 4.34 | 7.38 | 129.13 |
| Selection | 65.18 | 23.37 | 26.26 | 67.65 |
| Transition construction and checks | 2.48 | 3.17 | 3.96 | 16.13 |
| Replay insertion | 0.21 | 0.21 | 0.22 | 0.33 |
| Replay sampling | 0.30 | 0.27 | 0.27 | 0.45 |
| Target calculation | 10.93 | 11.84 | 14.52 | 128.24 |
| Forward and loss | 13.73 | 14.74 | 17.42 | 133.20 |
| Backward and norm | 29.36 | 11.69 | 12.05 | 24.46 |
| Optimizer | 15.04 | 14.69 | 15.63 | 44.54 |
| Logging | 0.61 | 0.57 | 0.57 | 0.81 |
| Other | 1.39 | 1.32 | 1.33 | 2.36 |
| Total | 147.45 | 92.39 | 108.18 | 638.55 |
| Setup outside total | 9.95 | 9.84 | 11.47 | 54.95 |
| JSON encoding outside total | 0.23 | 0.22 | 0.22 | 0.23 |
| Cumulative peak RSS (MiB) | 281.8 | 282.4 | 283.1 | 300.0 |

**Projection only.** Multiply the mean of days two and three (24 updates
each, after warm-up) by 2,000. This gives about 1.07, 1.15, 1.33 and
6.80 minutes per fit. Extrapolating each individual six-point day gives
6.70–7.69 minutes. At the two-day mean 120 serial six-point fits would
take about 13.6 hours before validation, checkpoints and startup. No such
jobs ran. This is a short timing sample, not a confidence interval.
Replay was not yet full and the schedule, hardware load, action
distribution, tensor conversion and CPU thermal behavior may change.
The profile highlights mask processing and feature encoding as well as
network computation. No speedup against earlier full-fit projections
is inferred because batch size and update cadence differ.

## Step 5.5 · Decoupled selection and evaluation

Lecture 6 p. 29 explains maximization bias, and p. 31 illustrates two
tables. Lecture 8 p. 20 explicitly supplies Double DQN using online
selection and target evaluation. The following inequality is our
derivation. For noisy estimates X of feasible actions, pointwise
$\max_a X_a\ge X_b$ for each fixed feasible b. Taking expectations and
then maximizing over b gives $\mathbb E\max_a X_a\ge\max_a\mathbb E X_a$.
Even unbiased estimates can thus yield an optimistic maximum.

For live rows define

$$
a^*\sim\mathrm{Uniform}(\arg\max_{a\in F'} q_\theta(x',a)),\qquad
y=r+\gamma q_{\bar\theta}(x',a^*).
$$

Terminal rows retain y = r. Both networks run under no-grad here.
For a fixed pair of predictions, this score cannot exceed the DQN
target-network maximum with nonnegative discount. This ordering says
nothing about actual error or policy quality. Lagged copies are
correlated. Neither unbiasedness nor convergence follows.

**Independent fixture.** With reward −1, discount 1, online values
[−1,−4,1000], target values [−6,−2,999] and only IDs 0 and 1 feasible,
DQN takes −2 and gives −3. Double DQN chooses 0 and evaluates −6,
giving −7. Equal online maxima use a dedicated reproducible draw in
ascending ID order. A singleton consumes no draw. This tie convention
and its private stream extend the course equations for this simulator.

[The subclass](../src/ev_charging/agents/double_dqn.py) overrides only
initialization and _continuation. Vectorized maxima identify exact ties.
Only those rows call the bootstrap RNG in batch order. The seed retains
the tie seed's high bits with unused low tag 5, disjoint from roles 0–4.
This separates mutable streams without claiming statistical independence.
bootstrap_ties and bootstrap_near count affected rows. The inherited
targets routine removes terminal rows and disables all differentiation.
[Seven fixtures](../tests/test_double_dqn.py) confirmed −3 versus −7,
detachment, tie draws, terminal handling, masking, independent parameters,
synchronization and repeatability. All 530 isolated tests passed.
