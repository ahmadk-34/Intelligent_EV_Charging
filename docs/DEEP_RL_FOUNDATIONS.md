# Phase 5 · Deep RL foundations, features and network architecture

Step 5.1 covers sections 1–5 (representation). Step 5.2 adds sections
6–12 (provenance, network mathematics, framework, architecture, masked
selection, verification and limitations). Step 5.3 adds sections 13–18
(replay mathematics, interfaces, tie-breaking, worked examples,
computational feasibility and limitations). Step 5.4A corrects the
representation, validation, numerical safeguards and provenance. The
network remains a standard-library reference. Step 5.4B verified the
[isolated setup](PYTORCH_ENVIRONMENT.md). Section 20 covers Step 5.4C
and its initial equivalence checks. No deep agent has trained.

## Step 5.1 · Representation

**Representation only.** This step derives why the
approved tabular method cannot reach the multi-charger stations, defines
a deterministic numerical feature map for 1, 2, 3 and 6 points, and
pins the joint-action feasibility interface a future network must obey.
At Step 5.1 no neural-network dependency was installed, no DQN was
implemented and no network was trained. The approved physics, reward, simulator behavior and
every Phase 4 experimental record are unchanged.

Lecture citations give the exact PDF page. The lecturer's results are
labelled **theory**; everything we chose is labelled **our decision** and
is revisable.

---

## 1 · Mathematical foundations

### 1.1 Why the table stops here

**Theory.** Lecture 7 p. 4 states the problem in one line: "Too many
states to visit them all." Page 5 lists Backgammon at about $10^{20}$
states and Go at $10^{170}$, and notes that a table "is sparse (most
actions make no sense in most states), huge, and may not fit in memory."
Page 6 gives the generalisation argument: a table holding rows 99 and 100
learns nothing about 100 from a hundred visits to 99, because "they are
just two rows." Page 11 asks the same thing as an exercise.

**Our situation.** Phase 4 already computed the exact cost of the product
construction for our own encoder. These are analytical upper bounds from
the approved [tabular representation](TABULAR_REPRESENTATION.md), not
visit counts:

| Points | Grid kW | Permanent columns | Live row bound | Dense cells | Float64 payload |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11 | 3 | 28,896 | 86,688 | 0.66 MiB |
| 2 | 11 | 9 | 8,697,696 | 78,279,264 | 597.22 MiB |
| 3 | 16.5 | 27 | 2,618,006,496 | 70,686,175,392 | 526.65 GiB |
| 6 | 33 | 729 | 71,395,395,969,772,896 | 52,047,243,661,964,441,184 | 361.15 EiB |

These are alphabet bounds. Even the three-point dense allocation
(526.65 GiB) exceeds the intended laptop budget. Across the ten frozen
one-point fits, **642** coarse keys were observed out of a single-schedule
alphabet of 2,808 (§6.4).

A 2,000-day fit provides 192,000 updates. The two-point row bound is
about 45 times that budget. This motivates studying generalization.
It cannot tell us how many states are reachable or visited. Infinite
visitation is one premise of the tabular result on Lecture 6 p. 23.

### 1.2 The curse of dimensionality, stated for this MDP

**Our derivation.** Let $B$ be the number of distinct per-point keys the
Phase 4 encoder can emit and $C$ the number of shared keys (clock $\times$
tariff). Ordering $N$ physical points multiplies independently:

$$\text{rows}(N) = C\,B^{N},\qquad \text{columns}(N) = 3^{N},\qquad
\text{cells}(N) = C\,B^{N}3^{N} = C\,(3B)^{N}.$$

Both factors are exponential in $N$. Adding one charging point multiplies
the table by $3B$. The table in §1.1 is this formula evaluated at
$N=1,2,3,6$. No refinement of the bin edges changes the exponent; it only
changes $B$. These bounds motivate the approved approximation study.

Two further consequences follow and both are visible in the Phase 4
evidence:

- **Aggregation loses detail.** To keep $B$ small enough to visit,
  Phase 4 selected *coarse* bins for both algorithms. The approved MDP
  §11 already warns that aggregation needs its own proof, and that 0.1
  and 1.0 remaining battery kWh in one bin produce different costs and
  different shortages. Phase 4 did not resolve that.
- **Nothing transfers between station sizes.** A one-point table has no
  row addressable by a two-point state. Every station size would need its
  own table trained from scratch.

### 1.3 Continuous numerical features

**Theory.** Lecture 7 p. 7 replaces the table with a parameterised
function, $v_w(s)\approx v_\pi(s)$ or $q_w(s,a)\approx q_\pi(s,a)$, and
notes that "a table for a million states needs a million numbers. A
linear function of 20 features needs 20 weights, and every update moves
the values of many states at once." Page 7 also defines the agent state
$S_t=u_\omega(S_{t-1},A_{t-1},O_t)$, with $S_t=O_t$ in the simplest case.

**Our decision.** We take $S_t=O_t$: the feature vector is a function of
the current public observation alone, with no recurrent carry. The
approved MDP §11 argues the process is Markov in the full modeled state
for fixed known schedules, so a sufficient encoding of the current
observation is the right target. We state plainly that our encoding is
*lossy*: it bins nothing, but it does drop vehicle identity and compresses
each vehicle to ten numbers. §5 records what that loses.

Replacing the table by a feature map changes the asymptotics completely:

| Points | Tabular dense cells | Feature dim | Network outputs | MLP parameters | Cells per parameter |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 86,688 | 18 | 3 | 19,331 | 4.5 |
| 2 | 78,279,264 | 28 | 9 | 21,385 | $3.7\times10^{3}$ |
| 3 | 70,686,175,392 | 38 | 27 | 24,987 | $2.8\times10^{6}$ |
| 6 | $5.2\times10^{19}$ | 68 | 729 | 119,385 | $4.4\times10^{14}$ |

The approved design uses a separate exact-width action-out network per
size. Two hidden layers of 128 illustrate scale and remain configurable.
At one point 19,331 parameters are fewer than the default 86,688 dense
cells, but more than the coarse 2,808 × 3 = 8,424 cells and the 1,579–1,627
stored pairs per frozen coarse fit. Counts alone omit dictionary,
optimizer and activation overhead and say little about policy quality.

### 1.4 Action-value approximation and the approximator families

**Theory.** Lecture 7 p. 8 orders four families — tabular (one entry per
state), state aggregation (groups of states share a value), linear
($v_w(s)=w^\top x(s)$, with tabular and aggregation as special cases) and
differentiable/non-linear — along an axis labelled "more generalisation,
fewer promises." Lecture 7 p. 23 gives control with approximation,
$q_w(s,a)=x(s,a)^\top w$, with the SGD update

$$\Delta w=\alpha\big(q_\pi(s,a)-q_w(s,a)\big)\nabla_w q_w(s,a),$$

and states the ceiling: "control reaches the best your approximator can
do. A perfect approximator gets you the optimum; anything less, and it
doesn't." The "FROM CLASS" note on the same page is explicit that from
linear functions onward the lecturer stops promising the optimum.

**Our reading.** Phase 4's coarse encoder is *state aggregation*, which
Lecture 7 p. 8 places strictly inside the linear family. Phase 5 therefore
does not abandon a method that was working; it moves one step along an
axis the course already laid out, trading promises for generalisation.
Any Phase 5 result must be reported against the approximator ceiling, not
against the true optimum.

### 1.5 Linear versus non-linear

**Theory.** Lecture 7 p. 10 compares the families directly: linear
generalises "reasonably" but "needs good features"; non-linear nets scale
well and are flexible but make no promises at all, and do not need
hand-picked features. Lecture 7 p. 35 records that with tabular features
(one weight per state) the update is plain regression and there is no
divergence.

**Our decision and its honest cost.** We hand-build the features in §2
rather than learning them. Two reasons, both ours:

1. The physics is known. Urgency is a ratio of energy still required to
   energy still deliverable; it does not need to be discovered from data.
   Supplying it directly is the "good features" Lecture 7 p. 10 asks for.
2. A hand-built, documented, unit-tested map is auditable. A learned
   representation would make a negative Phase 5 result impossible to
   attribute between representation and algorithm.

The cost is that we may encode the wrong thing, and the network cannot
repair a feature we failed to provide. We therefore keep the raw
quantities alongside the derived ones so a wider map stays available.

### 1.6 Action-in versus action-out

**Theory.** Lecture 7 p. 24 is the decisive slide:

- **Action in**: $q_w(s,a)=w^\top x(s,a)$. One weight vector, features of
  the state–action *pair*.
- **Action out**: $q_w(s)=Wx(s)$, one output per action, with
  $q_w(s,a)=x(s)^\top w_a$. Only the chosen action's row moves,
  $\Delta w_b=0$ for $b\neq a$.

The slide's own table says action-in shares the weights and action-out
shares the features; for **continuous** actions action-in is easier and
action-out is "hard"; for **small discrete** actions action-in "works"
and action-out is "common (e.g. DQN)". The slide refuses to rank them in
general: "Which is better in general? Unclear."

Lecture 8 p. 11 defines deep Q-learning as a network
$q_\theta:O_t\mapsto\mathbb{R}^m$ for $m$ actions — action-out — and adds
"We could also pass state and action as input." Its NOTE is the property
that matters to us: "Only the output of the action taken gets feedback on
this step. The other outputs are left alone."

**Our decision: action-out, with a stated reservation.** Our action set is
discrete and permanent, so Lecture 7 p. 24 puts us in the "small discrete"
row where action-out is standard. Action-out also evaluates all $m$ joint
commands in one forward pass, which matters because the greedy step must
score every feasible command behind a mask (§3).

The reservation is real and we record it now rather than after a failed
run. At six points $m=729$, which is not "small." Combined with the
Lecture 8 p. 11 note that only the taken action's output receives
feedback, a 729-output head may receive extremely sparse per-output
training signal. Action-in would share one weight vector across all
commands and could generalise across *similar* commands — for example
$(11,0,0,0,0,0)$ and $(0,11,0,0,0,0)$ — which action-out treats as
unrelated outputs. §5 lists this as the principal open risk of Step 5.1,
and the encoder in §2 is deliberately independent of this choice: the
same state features serve both, since action-in simply concatenates a
command encoding.

### 1.7 Joint charging actions

**Our derivation.** The approved MDP §7 defines a centralized command
$a=(a_1,\dots,a_N)$ with $a_i\in\{0,5.5,11\}$ kW, giving $3^N$
unconstrained possibilities. Feasibility is a conjunction of two
independent conditions:

$$\mathcal A(s)=\Big\{a:\underbrace{0\le a_i\le L_i\ \forall i}
_{\text{per-vehicle}}\ \wedge\ \underbrace{\textstyle\sum_i a_i\le K_t}
_{\text{shared grid}}\Big\},$$

with $L_i=0$ on a vacant or satisfied point, which is what forbids
charging a vehicle already at target. The idle vector is always feasible,
so $\mathcal A(s)$ is never empty away from the terminal boundary.

The joint command is a genuine coupling, not $N$ independent decisions:
the cap $\sum_i a_i\le K_t$ cannot be factorised across points. This is
precisely the structure that was *absent* at one point and that Phase 4
identified as the motivation for multi-charger work.

### 1.8 State-dependent feasible-action masks

**Theory.** The course does not supply a masking theorem; Lecture 7 p. 24
and Lecture 8 p. 11 both assume a fixed action set.

**Our decision.** The mask is a hard constraint applied *outside* the
approximator. §3 defines a function that maps any vector of $m$ network
scores to $-\infty$ on every infeasible index before any maximisation.
Consequences we accept deliberately:

- Infeasibility is enforced by construction, not learned. No weight
  setting can make an infeasible command selectable.
- The bootstrap target must mask too. The approved MDP §7 already
  requires masking "for greedy selection, exploration, and next-state TD
  targets," and Phase 4's tabular agents already do this.
- Masked outputs receive no gradient on that step, which compounds the
  sparse-feedback concern of §1.6.

### 1.9 Generalisation, aliasing and the deadly triad

**Theory — generalisation.** Lecture 7 p. 6 shows generalisation is an
*assumption*, not a guarantee: "Mathematically, it isn't guaranteed.
Practically, it's excellent." Its caveat warns that "generalisation needs
care far from the data." Lecture 7 p. 9 adds that RL data is not i.i.d.,
that the policy affects the data it receives, and that targets are
non-stationary through changing policies, bootstrapping and
"a world so large that you're never quite in the same state."

**Theory — aliasing.** Lecture 7 pp. 5, 8 and 18 cover shared values
across distinct observations. Nearby features need not imply similar
returns. Exact collisions are also possible. For example, two blocked
vehicles with the same SoCs and deadline but different battery capacities
can encode identically despite different absolute departure shortages.
We make no Markov sufficiency claim for the feature vector.

**Theory — the deadly triad.** Lecture 7 p. 36 is explicit: algorithms
combining **bootstrapping**, **off-policy learning** and **function
approximation** may diverge; "any two of them are fine"; and the
watch-out, "Off-policy shows up even when you don't plan it: replay old
data, and you're off-policy." Lecture 7 p. 38 adds that "No means not
guaranteed: it may still work, but it can diverge." Lecture 8 p. 18 closes
the loop for us: "With replay (as in DQN) we combine all three corners."

**What this means for Phase 5, stated before we build anything.** A DQN
on this problem would hold all three corners simultaneously: TD
bootstrapping, a replay buffer (off-policy), and a neural network
(function approximation). The tabular convergence theorem does not apply.
Instability is possible. Target networks (Lecture 8 p. 19) are planned
for Step 5.4 after backend verification. Double DQN (p. 20) addresses
maximization bias in Step 5.5.

Phase 4 already established the discipline here: both frozen tabular
settings violated their own convergence hypotheses because a constant
$\alpha$ breaks the Robbins–Monro condition (Lecture 6 pp. 15, 23). Phase
5 must report finite-budget evidence and any instability explicitly.

---

## 2 · Multi-charger observation representation

Implemented in [`src/ev_charging/agents/features.py`](../src/ev_charging/agents/features.py).

### 2.1 Published constants

All normalisers come from published station settings, never from a
scenario. With the approved values:

| Symbol | Meaning | Value |
| --- | --- | ---: |
| $H$ | decision epochs per day | 96 |
| $\Delta$ | interval length, hours | 0.25 |
| $\eta$ | charging efficiency | 0.95 |
| $P$ | point power rating, kW | 11 |
| $K$ | shared grid cap, kW | 11 / 11 / 16.5 / 33 |
| $N$ | physical points | 1 / 2 / 3 / 6 |
| $c^{\max}$ | published tariff maximum, CU/kWh | 1.2 |
| $\varepsilon=\eta P\Delta$ | battery kWh gained in one full-power interval | **2.6125** |

$\varepsilon$ is the natural energy quantum of this MDP and the unit in
which §2.3 measures demand. Phase 4's approved energy bin edges
(2.6125, 10.45, 20.9, 41.8 kWh) are exactly $1,4,8,16$ multiples of it,
so the two representations measure demand on the same scale.

### 2.2 Global block — 8 features

Emitted once per observation, in this fixed order.

| # | Name | Equation | Unit | Range |
| ---: | --- | --- | --- | --- |
| 0 | `time_fraction` | $t/H$ | — | $[0,1)$ |
| 1 | `time_sin` | $\tfrac12\!\left(\sin\frac{2\pi t}{H}+1\right)$ | — | $[0,1]$ |
| 2 | `time_cos` | $\tfrac12\!\left(\cos\frac{2\pi t}{H}+1\right)$ | — | $[0,1]$ |
| 3 | `price_norm` | $c_t/c^{\max}$ | — | $[0,1]$ |
| 4 | `price_rank_remaining` | $\dfrac{\#\{k\ge t: c_k\ge c_t\}}{H-t}$ | — | $(0,1]$ |
| 5 | `grid_capacity_ratio` | $K/(NP)$ | — | $(0,1]$ |
| 6 | `grid_full_power_slots` | $\lfloor K/P\rfloor/N$ | — | $[0,1]$ |
| 7 | `terminal` | 1 at $t\ge H$, else 0 | — | $\{0,1\}$ |

*Our decisions.* Features 1–2 give the clock a cyclical encoding so late
evening and early morning are near each other, which a bare $t/H$ ramp
cannot express. Feature 4 is a *published-tariff* statistic: it answers
"how cheap is now relative to the rest of today," which is exactly the
quantity the approved Price-Aware baseline reasons about. MDP §6 states
the deterministic tariff schedule is equally available to all online
methods, so this is public information, not a forecast of anything
stochastic. Features 5–6 describe relative grid capacity. Both are
constant at a given station size and cannot uniquely identify it.

### 2.3 Per-charger block — 10 features per point

Emitted for physical points $i=0,\dots$ in **ascending slot index**, which
is the approved arrival order: MDP §8 assigns each arrival to the lowest
free point. Ordering is therefore meaningful and deterministic, never
permuted.

For an occupied point write $e_i$ for remaining requested battery kWh,
$x_i$ for current SoC, $C_i$ for usable capacity, $h_i$ for remaining
eligible intervals and $R_i$ for the published vehicle rating. Let
$\mathcal P$ be the ordered command levels of the product catalogue.
The largest command with all other points idle and its battery gain are

$$p_i^*=\max\{p\in\mathcal P:p\le\min(R_i,P,K)\},\qquad
\varepsilon_i=\eta(p_i^*\Delta).$$

For positive gain, $n_i=e_i/\varepsilon_i$ is the fractional number of
such intervals needed. Idle is always available at a live station. This
calculation isolates one vehicle. The joint mask enforces competition.

| # | Name | Equation | Unit | Range |
| ---: | --- | --- | --- | --- |
| 0 | `occupied` | $\mathbf 1\{\text{vehicle present}\}$ | — | $\{0,1\}$ |
| 1 | `satisfied` | $\mathbf 1\{e_i\le 0\}$ | — | $\{0,1\}$ |
| 2 | `state_of_charge` | $x_i$ | — | $[0,1]$ |
| 3 | `demand_fraction` | $e_i/C_i$ | — | $[0,1]$ |
| 4 | `demand_steps_norm` | $\min(n_i/H,\,1)$ | — | $[0,1]$ |
| 5 | `steps_left_norm` | $h_i/H$ | — | $(0,1]$ |
| 6 | `power_limit_norm` | $p_i^*/P$ | — | $[0,1]$ |
| 7 | `urgency` | $\min(n_i/h_i,2)/2$ for positive gain | — | $[0,1]$ |
| 8 | `infeasible` | $\mathbf 1\{\varepsilon_i>0,\ e_i>h_i\varepsilon_i\}$ | — | $\{0,1\}$ |
| 9 | `must_charge` | $\mathbf 1\{(h_i-1)\varepsilon_i<e_i\le h_i\varepsilon_i\}$ | — | $\{0,1\}$ |

**A vacant point emits ten exact zeros.**

**Exclusive classes in encoder version `station/2`.** Exclude vacant
and satisfied slots first. For positive demand and zero executable power
the class is **blocked**. Feature 6 is zero, feature 4 uses a zero
sentinel, urgency is one, and both flags are zero. With positive power,
the two flags above distinguish **infeasible** and **must charge**.
Both flags zero then means **can wait**. A satisfied slot has zero
demand, needed time, urgency and flags, even when its rating is zero.

Compare remaining kWh directly with $h_i\varepsilon_i$ and
$(h_i-1)\varepsilon_i$ using Phase 4's multiplication order. No rounding
or epsilon changes either threshold. Equality at the first permits
completion, equality at the second permits waiting. Tests check the
adjacent representable floats on each side. The normalized ratio 0.5
marks full-window saturation. In example C, 0.478469 still requires
charging now. Clipping merges distinct degrees of infeasibility.

For 12 kWh, eight intervals and a 7 kW rating, the largest command is
5.5 kW. Even alone the point can supply only $8(0.95)(5.5)(0.25)=10.45$
battery kWh. At a rating of 4 kW, idle is the only legal command.

### 2.4 Empty versus occupied-but-satisfied

The brief requires these be distinguishable, and they are, on two
features that no other state combines:

| State | `occupied` | `satisfied` | `demand_fraction` | `steps_left_norm` |
| --- | ---: | ---: | ---: | ---: |
| Vacant point | 0 | 0 | 0 | 0 |
| Occupied, at target | 1 | 1 | 0 | $h_i/H>0$ |
| Occupied, demand left | 1 | 0 | $>0$ | $>0$ |

Both forbidden-to-charge states leave only the idle command (§3), but they
differ physically: a satisfied vehicle still *holds its point* until its
declared departure (MDP §8 step 5), so no arrival can use that point. The
network must be able to tell them apart to anticipate future capacity, and
`steps_left_norm` tells it exactly how long the point stays blocked.

### 2.5 Terminal observations

At $t=H$, only an empty, unpriced station with no feasible commands
and an all-false mask is valid. Its vector has a single one at index 7.
Before encoding, the policy checks the published tariff, grid capacity,
remaining horizon, ratings and reconstructed demand. Reconstructing SoC
can round, so that consistency check alone permits eight floating-point
spacings at the battery capacity. Every mask entry must be Boolean and
match the independently reconstructed per-point and grid restrictions.
The feasible command list must match in catalogue order.

### 2.6 Dimensions and the layout decision

| Points | Exact width $8+10N$ | Padded width $8+10\times 6$ |
| ---: | ---: | ---: |
| 1 | **18** | 68 |
| 2 | **28** | 68 |
| 3 | **38** | 68 |
| 6 | **68** | 68 |

Both layouts are implemented and tested. The padded vector is exactly the
exact vector followed by zero blocks, which the tests assert.

**Approved architecture.** Use separate exact-width networks for three reasons.

1. **The output head is irreducibly per-size.** An action-out network
   needs $3^N$ outputs. Index 7 in the 2-point catalogue is
   $(11.0, 5.5)$; index 7 in the 6-point catalogue is
   $(0,0,0,0,11,5.5)$. ID 4 at six points has the final pair $(5.5,5.5)$.
   The two-point ID 7 is permanently indexed even though its request
   exceeds that station's cap. A shared trunk would still need separate heads.
2. **Padding wastes most of the input at small stations.** At $N=1$,
   50 of 68 inputs are permanently zero.
3. **A shared trunk is an untested confound.** Phase 5 must first
   establish whether DQN beats the baselines at a *single* station size.
   Adding cross-size weight sharing at the same time would make a
   negative result unattributable.

The padded layout is retained for testing. At the same time and tariff,
empty two- and six-point stations both have grid ratios $(0.5,0.5)$ and
six zero blocks. Their vectors coincide. A shared model would require
explicit station identity or a physical-slot mask.

### 2.7 Information boundary

The encoder reads exactly two things: the current `StationObservation`
and the `PublicStationInfo`. It never receives a scenario seed, a future
offer, an offline schedule, a session identifier or a reserved test ID.
`price_rank_remaining` reads the *published deterministic tariff*, which
MDP §6 makes available to every online method. The test suite asserts
that an identical observation encodes identically under stations whose
hidden future arrival streams differ.

---

## 3 · Joint action representation

### 3.1 Counts, verified

The encoder reuses the simulator's permanent catalogue
(`PublicStationInfo.action_space`) and its index conventions
(`action_from_index`, `action_index`) without redefining them. Verified
in `tests/test_features.py`:

| Points | Grid cap | Permanent $3^N$ | Maximum simultaneously feasible |
| ---: | ---: | ---: | ---: |
| 1 | 11 kW | **3** | **3** |
| 2 | 11 kW | **9** | **6** |
| 3 | 16.5 kW | **27** | **17** |
| 6 | 33 kW | **729** | **435** |

The maxima are attained when every point holds a vehicle with the full
11 kW capability and unmet demand, so only the shared cap binds. At one
point the cap never binds, which is why 3 = 3 and why there was no
competition for Phase 4 to learn.

### 3.2 Two independent causes of infeasibility

`feasibility()` returns a `FeasibilityBreakdown` with three vectors:

- `vehicle_ok[j]` — every component of command $j$ respects its own
  point's limit $L_i$, which is $0$ on a vacant or satisfied point.
- `grid_ok[j]` — the requested total respects $\sum_i a_i \le K$.
- `feasible[j]` — the conjunction, and zero everywhere at the terminal
  boundary.

The dataclass refuses to construct if any action marked feasible violates
a stated limit, and the tests assert `feasible` equals the simulator's own
`action_mask` at every step of full episodes at all four station sizes.
`grid_binding` counts commands excluded by the cap *alone*, which isolates
contention from per-vehicle availability:

| Example | Feasible | Blocked by grid alone | Blocked by a vehicle limit |
| --- | ---: | ---: | ---: |
| 2 points, both full capability, 11 kW cap | 6 / 9 | **3** | 0 |
| 2 points, one satisfied, 11 kW cap | 3 / 9 | 0 | **6** |
| 3 points, one urgent + one satisfied + one vacant | 3 / 27 | 0 | 24 |
| 6 points, four occupied (one at 5.5 kW), 33 kW cap | 18 / 729 | **0** | 711 |

The six-point row makes a point worth keeping in view: with only four
points occupied and one limited to 5.5 kW, the maximum request is
$11+11+5.5=27.5$ kW, below the 33 kW cap, so **contention does not
appear automatically** just because the station is large. It appears when
enough points simultaneously hold vehicles that can draw full power.

### 3.3 Infeasible commands cannot be selected

`masked_scores(scores, mask)` maps every infeasible index to $-\infty$
before any maximisation, and `best_feasible_index` takes the argmax of
that masked vector with a lowest-index tie-break. Every finite feasible
score exceeds the masked value. The helpers reject incorrect lengths,
non-Boolean masks, all-false masks and nonfinite scores. A
test scores every infeasible command at 99 and every feasible command at
0, then asserts the selected index is feasible.

---

## 4 · Worked examples

All values below are produced by the implementation and checked against
hand arithmetic in the test suite. Throughout, $\varepsilon=2.6125$ kWh,
$t=40$ (price 0.6 CU/kWh, $c^{\max}=1.2$), and the global block is
$(0.416667,\,0.75,\,0.066987,\,0.5,\,0.857143,\,\cdot,\,\cdot,\,0)$.

The clock values check out by hand: $2\pi\cdot 40/96$ is $150°$, so
$\sin=0.5\Rightarrow 0.75$ and $\cos=-\sqrt3/2\Rightarrow 0.066987$. The
tariff rank counts 48 of the 56 remaining intervals at or above 0.6
CU/kWh, giving $48/56=0.857143$.

### A. One connected vehicle, $N=1$, $K=11$

$C=60$ kWh, $x=0.30$, $z=0.80$, $e=30$ kWh, $h=20$, $L=11$ kW.
$n=30/2.6125=11.4832$ intervals, $n/h=0.5742$.

`[1, 0, 0.3, 0.5, 0.119617, 0.208333, 1, 0.287081, 0, 0]`

Feasible 3/3. Not urgent: it needs 11.5 of its 20 remaining intervals.

### B. Vacant point, $N=1$

`[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]` — feasible actions $\{(0.0,)\}$ only.

### C. Urgent vehicle — same energy, less time, $h=12$

$n/h=11.4832/12=0.9569$; $n>h-1=11$, so `must_charge` fires while
`infeasible` does not.

`[1, 0, 0.3, 0.5, 0.119617, 0.125, 1, 0.478469, 0, 1]`

### D. Infeasible vehicle, $h=10$

$n=11.4832>10$: the request can no longer be met at any power.

`[1, 0, 0.3, 0.5, 0.119617, 0.104167, 1, 0.574163, 1, 0]`

### E. Occupied but satisfied, $e=0$, $x=z=0.8$, $h=20$

`[1, 1, 0.8, 0, 0, 0.208333, 1, 0, 0, 0]`

Feasible actions $\{(0.0,)\}$ — the same mask as the vacant point B, but
a different vector: the point stays blocked for 20 more intervals.

### F. Two competing vehicles, $N=2$, $K=11$ kW

Slot 0 as in C; slot 1 has $C=80$, $x=0.20$, $e=48$ kWh, $h=12$,
$n=18.37>12$, so slot 1 is already infeasible.

```
globals  0.416667, 0.75, 0.066987, 0.5, 0.857143, 0.5, 0.5, 0
slot0    1, 0, 0.3, 0.5, 0.119617, 0.125, 1, 0.478469, 0, 1
slot1    1, 0, 0.2, 0.6, 0.191388, 0.125, 1, 0.765550, 1, 0
```

Feasible 6/9. No vehicle limit binds; the cap alone removes
$(5.5,11)$, $(11,5.5)$ and $(11,11)$. **This is the contention that one
point could not produce**: both vehicles need power now, and the station
can give full power to only one.

### G. Three chargers under the 16.5 kW cap

Slot 0 urgent as in C, slot 1 satisfied, slot 2 vacant.

```
globals  0.416667, 0.75, 0.066987, 0.5, 0.857143, 0.5, 0.333333, 0
slot0    1, 0, 0.3, 0.5, 0.119617, 0.125, 1, 0.478469, 0, 1
slot1    1, 1, 0.8, 0, 0, 0.3125, 1, 0, 0, 0
slot2    0, 0, 0, 0, 0, 0, 0, 0, 0, 0
```

Feasible 3/27, all from slot 0. `grid_full_power_slots` is
$\lfloor 16.5/11\rfloor/3=1/3$: only one point can take full power at a
time even though three exist. The cap never binds here because only one
point is chargeable.

### H. Six chargers under the 33 kW cap

Slots 0–3 occupied (slot 2 limited to 5.5 kW, slot 3 satisfied), slots
4–5 vacant.

```
globals  0.416667, 0.75, 0.066987, 0.5, 0.857143, 0.5, 0.5, 0
slot0    1, 0, 0.3, 0.5, 0.119617, 0.125,    1,   0.478469, 0, 1
slot1    1, 0, 0.2, 0.6, 0.191388, 0.416667, 1,   0.229665, 0, 0
slot2    1, 0, 0.5, 0.3, 0.095694, 0.083333, 0.5, 0.574163, 1, 0
slot3    1, 1, 0.8, 0,   0,        0.3125,   1,   0,        0, 0
slot4    0, 0, 0,   0,   0,        0,        0,   0,        0, 0
slot5    0, 0, 0,   0,   0,        0,        0,   0,        0, 0
```

Feasible 18/729 — exactly $3\times3\times2\times1\times1\times1$ from
the per-point alphabets. Grid-blocked: **0**, because the maximum
request $11+11+5.5=27.5$ kW is under the 33 kW cap. Slot 2 shows the
half-power case: its 12 kWh needs $12/(0.95\cdot5.5\cdot0.25)=9.19$
intervals but only 8 remain, so it is infeasible despite a modest demand.

### I. Terminal observation, $N=1$, $t=96$

`(0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)`

Feasible 0/3: no command exists. The same holds at every station size.

---

## 5 · Limitations and unresolved decisions

1. **No convergence guarantee exists for the intended Phase 5 method.**
   Lecture 7 p. 36 and Lecture 8 p. 18 together put DQN inside the deadly
   triad. Step 5.1 fixes the representation; it cannot make the eventual
   algorithm sound.
2. **The 729-output head is the main architectural risk.** Lecture 7
   p. 24 calls action-out common for *small* discrete action sets and
   Lecture 8 p. 11 notes only the taken action's output is trained. We
   chose action-out anyway for mask compatibility and single-pass
   scoring. Action-in remains a possible future alternative.
3. **The feature set is a hypothesis, not a validated design.** No
   ablation has been run. We do not know whether `price_rank_remaining`,
   the cyclical clock pair, or the two threshold flags earn their place.
4. **The encoder is lossy.** Vehicle identity, arrival time and the
   history of each session are dropped. Two stations with identical
   current physics but different histories encode identically.
5. **Slot ordering is positional, not permutation-invariant.** Because
   arrivals fill the lowest free point, the ordering is meaningful, but
   the network must learn each slot position separately. A
   permutation-invariant architecture is a plausible alternative that we
   have not evaluated.
6. **Constant features at a fixed station size.** `grid_capacity_ratio`
   and `grid_full_power_slots` do not vary within a configuration. They
   carry information only for a padded or shared model.
7. **No learned deep policy has been evaluated.** No claim is made
   that these features are sufficient for good control, or that deep RL
   will beat the Phase 3 baselines. Phase 4 found no RL advantage at one
   point; Phase 5 starts from that result, not from an assumption that
   more capacity will reverse it.
8. **Contention is not guaranteed by station size.** Example H shows a
   six-point station where the cap never binds. The Phase 5 scenario
   design must verify that the chosen demand multipliers actually produce
   contention, or the multi-charger premise goes untested.

### Finding: the Phase 4 `--verify` path is brittle to additive files

`experiments.run_comparison.manifest()` records
`sorted(Path("src/ev_charging").rglob("*.py"))` and `--verify` compares
the **whole** manifest dictionary. Adding `agents/features.py` to the
package therefore makes `run_comparison --verify` report
"Comparison inputs changed", even though that module is imported by no
Phase 4 code path.

The Phase 4 evidence is intact, and this was checked rather than assumed:

| Check | Result |
| --- | --- |
| `days.jsonl.gz`, `manifest.json`, `timing.json` digests | All match `complete.json` |
| All 48 recorded source digests | Unchanged |
| Difference from the verified manifest at 5.4A | Five Phase 5 source additions only |
| Imports of `agents.features` from Phase 4 code | None |
| `experiments.analyze_comparison --name tabular_step47_verified` | **Passes** |

`analyze_comparison` iterates the digests it recorded and so verifies
exactly the files that produced the records; that is the stronger check
and it passes. `run_comparison --verify` additionally asserts the package
contains no other file, which is a reproducibility check about the tree,
not about the records.

Keep the Phase 4 verifier unchanged. Phase 5 hashes the static import
closure and separately declared inputs (§6.2).

---

## Step 5.2 · Provenance, network mathematics and architecture

**Architecture only.** No replay buffer, no target network, no training
loop, no reserved Phase 6 scenario. Nothing was installed.

---

## 6 · Experimental provenance

### 6.1 Phase 4 evidence is preserved and replayable

Nothing in Phase 4 was edited. The protocol, runners, statistics,
report builder, model lock and both run directories are untouched, and
`docs/COMPARISON_PROTOCOL.md` still carries the digest its manifests
pin. A regression test asserts that digest so Step 5.2 cannot drift it.

The Phase 4 runner records its sources by globbing
`src/ev_charging/**/*.py` and comparing the **whole** dictionary, so
`run_comparison --verify` now reports "Comparison inputs changed"
because the package gained five Phase 5 modules that Phase 4 never
imports. That is a statement about the directory, not about the records.

**Historical replay uses the committed snapshot.** Phase 4 was committed
as `e608d873` on `main`. Exact historical CLI verification requires
that revision, the original Python environment and the ignored
`tabular_step46` and `tabular_step47_verified` directories. A fresh
checkout lacks those local artifacts. Supply verified copies separately
or follow the original regeneration instructions in
[the comparison results](COMPARISON_RESULTS.md).

In the active tree compare all 48 original hashes and non-source fields,
replay the locked cases through the existing scientific functions,
compare decompressed rows with both runs, and regenerate the statistics
in memory. The directory-wide equality check remains intentionally stricter.

### 6.2 A dependency-closure manifest for Phase 5

[`src/ev_charging/provenance.py`](../src/ev_charging/provenance.py)
records a static approximation to the project dependencies.

`closure(entries)` walks the transitive import graph from the run's
entry modules using :mod:`ast`. Nothing is imported, so recording has no
side effects and cannot execute project code. Only project packages are
followed; the standard library is pinned by the recorded interpreter
version instead. A module imported inside a function still counts,
because the analysis is syntactic rather than runtime.

A manifest records:

| Field | Content |
| --- | --- |
| `schema` | `provenance/1`, refused if unrecognised |
| `entries` | the entry modules the run executes |
| `modules` | module name → SHA-256, for the whole import closure |
| `configs` | declared configuration and protocol files → SHA-256 |
| `inputs` | declared input artifacts → SHA-256 |
| `python`, `implementation` | interpreter version and implementation |
| `platform_system`, `platform_machine` | OS and architecture |
| `packages` | required distribution names and exact versions declared by the runner |
| `git` | revision, branch and whether the tree was dirty |

`compare()` returns a `Drift` with four blocking categories and informational notes.

- **`changed`** — a recorded dependency's content differs. Invalidates.
- **`missing`** — a recorded dependency or declared file is gone.
  Invalidates.
- **`added`** — the entry points import something that was not recorded,
  so the dependency set itself grew. Invalidates.
- **`environment`** blocks replay on interpreter, OS, architecture,
  missing distribution or version mismatch. The verifier reads installed
  metadata with `importlib.metadata.version` without importing packages.
- **`informational`** reports Git branch, commit and dirty status. These
  alone leave `ok` true. An unrelated file can change that status.

Regular parent package initializers and their imports enter the closure.
A runner must declare its numerical dependencies and call `verify`
before execution. This check cannot detect a library omitted by the runner.

### 6.3 The distinction, demonstrated

The current static closure for `experiments.run_comparison` contains 43 modules.

| Scenario | Drift | Record still valid? |
| --- | --- | ---: |
| Clean tree | none | **yes** |
| Unrelated module added to the package | none | **yes** |
| `agents/tabular.py` edited | `changed: ev_charging.agents.tabular` | no |
| A new import added to the runner | `changed: …run_comparison`; `newly required: …agents.features` | no |
| Declared config edited | `changed: config:…` | no |
| Interpreter version differs | `environment: python …` | no |

Tests exercise edits and unrelated additions in temporary packages via
the `roots` argument. They never rewrite production sources.

Note what is **not** claimed: the closure pins source text, not
behaviour. A dependency could change the numerical result through a data
file nobody declared, so `configs` and `inputs` must be declared
deliberately. Static analysis also cannot see a module reached only
through `importlib` with a computed name; Phase 5 code must not do that.

### 6.4 The tabular bound is not a count of reachable states

The Phase 4 figures in section 1.1 are **alphabet bounds**: products over
the key fields, computed without running anything. The approved
[tabular note](TABULAR_REPRESENTATION.md) says so explicitly — "These are
analytical upper bounds, independent of how many states are visited" —
and its own derivation is loose by construction, since it "overcounts
incompatible combinations" such as a positive request with one interval
left that cannot wait.

Reading the Phase 4 visit ledgers gives the measured counterpart. Across
all ten frozen confirmation fits, each trained on 2,000 days (192,000
updates):

| Quantity | Value |
| --- | ---: |
| Per-point key count $M$, coarse partition | 117 |
| Clock × tariff pairs $C$, single schedule | 24 |
| **Analytical alphabet, coarse, single schedule** | **2,808** |
| Analytical alphabet, coarse, union over paths | 8,424 |
| **Measured distinct keys reached, union of 10 fits** | **642** |
| Share of the single-schedule alphabet | **22.86 %** |
| Distinct state–action pairs per fit | 1,579 – 1,627 |

These fits left 77.14% of the coarse alphabet unobserved. Among the
possibilities are incompatible combinations, generator restrictions,
finite sampling and policy choices. The union of visits cannot distinguish
these causes. Multi-point tabular reachability remains unmeasured.

---

## 7 · Mathematics of the value network

### 7.1 Parameterized action values

**Theory.** Lecture 7 p. 7 replaces the table with
$q_w(s,a)\approx q_\pi(s,a)$. Lecture 7 p. 14 states the objective and
its stochastic gradient: minimise
$J(w)=\mathbb E_{S\sim d}[(v_\pi(S)-v_w(S))^2]$ with

$$\Delta w=\alpha\big(G_t-v_w(S_t)\big)\nabla_w v_w(S_t),$$

"step size, times the error, times the gradient." Lecture 7 p. 45 gives
the action-out neural Q-learning form we will eventually use, with the
stop-gradient on the target, and warns that $L(w)$ "is not a real loss:
it just happens to have the right (semi-)gradient."

**Our parameterisation.** For a station with $N$ points we learn
$q_\theta:\mathbb R^{d_N}\to\mathbb R^{3^N}$, where $d_N$ is the Step 5.1
exact feature width. One forward pass scores every permanent command.

### 7.2 Fully connected layers, weights, biases, activations

**Theory.** Lecture 8 p. 7 is the decisive slide: "Stack linear layers,
and you still get something linear: you must break the linearity with an
activation function," with the one-hidden-layer form

$$v_\theta(S)=W_2\tanh(W_1S+b_1)+b_2,\qquad
\theta=\{W_1,b_1,W_2,b_2\}.$$

Its TRY IT makes the algebra explicit: $W_2(W_1 s)=(W_2W_1)s$ collapses
to a single linear map, so without a non-linearity depth buys nothing.

**Our network.** With $L$ layers, $a^{(0)}=x$ and for $\ell=1\ldots L$

$$z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)},\qquad
a^{(\ell)}=\begin{cases}\phi(z^{(\ell)}) & \ell<L\\[2pt]
z^{(\ell)} & \ell=L\end{cases}$$

$W^{(\ell)}\in\mathbb R^{n_\ell\times n_{\ell-1}}$,
$b^{(\ell)}\in\mathbb R^{n_\ell}$. **The output layer is affine**, with
$\phi$ one of

$$\mathrm{relu}(z)=\max(0,z),\qquad
\tanh(z)=\frac{2}{1+e^{-2z}}-1 .$$

*Our decision.* ReLU is the default: it is cheap, its derivative is
exactly 0 or 1, and it does not saturate for large inputs. All Step 5.1
features lie in $[0,1]$, so no input scaling is needed. `tanh` is
retained as a configurable alternative because Lecture 8 p. 7 uses it and
because a bounded activation is a reasonable control if ReLU units die.
**Neither is selected on evidence; no experiment has been run.**

### 7.3 Forward propagation, worked by hand

Take $d=2$, one hidden layer of 2 ReLU units, 2 outputs, with

$$W^{(1)}=\begin{pmatrix}1&-2\\0.5&0.25\end{pmatrix},\
b^{(1)}=\begin{pmatrix}0.5\\-1\end{pmatrix},\
W^{(2)}=\begin{pmatrix}2&-1\\0&3\end{pmatrix},\
b^{(2)}=\begin{pmatrix}-0.5\\1\end{pmatrix}.$$

**Case 1, $x=(1,2)$ — the ReLU cutoff.**

$$z^{(1)}=\begin{pmatrix}1\cdot1-2\cdot2+0.5\\
0.5\cdot1+0.25\cdot2-1\end{pmatrix}
=\begin{pmatrix}-2.5\\0\end{pmatrix},\quad
a^{(1)}=\begin{pmatrix}0\\0\end{pmatrix},\quad
q=b^{(2)}=\begin{pmatrix}-0.5\\1\end{pmatrix}.$$

Both units are off, so the output is the bias alone.

**Case 2, $x=(2,0.5)$ — the linear region.**

$$z^{(1)}=\begin{pmatrix}1.5\\0.125\end{pmatrix}=a^{(1)},\qquad
q=\begin{pmatrix}2(1.5)-1(0.125)-0.5\\0(1.5)+3(0.125)+1\end{pmatrix}
=\begin{pmatrix}2.375\\1.375\end{pmatrix}.$$

Both are asserted exactly in `tests/test_network.py`.

### 7.4 Backpropagation, worked by hand

**Theory.** Lecture 7 p. 44: "the gradient comes from backpropagation."
Lecture 8 p. 9 covers computational graphs and autodiff, and p. 10 notes
the backward sweep "costs about the same as the forward pass, whatever
the number of parameters."

**Derivation.** For a scalar loss $L$, write
$\delta^{(\ell)}=\partial L/\partial z^{(\ell)}$. The chain rule gives

$$\frac{\partial L}{\partial W^{(\ell)}}=\delta^{(\ell)}\big(a^{(\ell-1)}\big)^{\!\top},
\qquad
\frac{\partial L}{\partial b^{(\ell)}}=\delta^{(\ell)},
\qquad
\delta^{(\ell-1)}=\Big(\big(W^{(\ell)}\big)^{\!\top}\delta^{(\ell)}\Big)
\odot\phi'\big(z^{(\ell-1)}\big).$$

At the output, $\delta^{(L)}=\partial L/\partial q$. **Deep Q-learning
sets this to zero everywhere except the action taken** (Lecture 8 p. 11:
"Only the output of the action taken gets feedback on this step. The
other outputs are left alone"). The earlier layers still receive signal
*through* that single output.

**Worked example**, case 2 above with $\partial L/\partial q=(1,0)$:

$$\frac{\partial L}{\partial W^{(2)}}
=\begin{pmatrix}1\\0\end{pmatrix}(1.5,\ 0.125)
=\begin{pmatrix}1.5&0.125\\0&0\end{pmatrix}$$

Only the taken action's row is non-zero. Then
$(W^{(2)})^\top\delta^{(2)}=(2,-1)$, and since both pre-activations are
positive $\phi'=(1,1)$, so $\delta^{(1)}=(2,-1)$ and

$$\frac{\partial L}{\partial W^{(1)}}
=\begin{pmatrix}2\\-1\end{pmatrix}(2,\ 0.5)
=\begin{pmatrix}4&1\\-2&-0.5\end{pmatrix}.$$

Asserted exactly in the tests, and independently checked against central
finite differences ($\varepsilon=10^{-6}$) over **every weight** of a
4→5→4→3 tanh network.

In case 1 the second preactivation is exactly zero. We choose a ReLU
derivative of zero there. Both hidden derivatives and the first layer
gradient vanish on this input. This does not establish a permanently
inactive neuron.

### 7.5 Half-squared error and Huber

$$L_{\mathrm{half}}=\tfrac12(\hat q-y)^2,\qquad
\frac{\partial L}{\partial\hat q}=\hat q-y$$

$$L_{\delta}=\begin{cases}
\tfrac12(\hat q-y)^2 & |\hat q-y|\le\delta\\[2pt]
\delta\big(|\hat q-y|-\tfrac12\delta\big) & \text{otherwise}
\end{cases}
\qquad
\frac{\partial L_\delta}{\partial\hat q}=
\begin{cases}\hat q-y & |\hat q-y|\le\delta\\
\delta\,\mathrm{sgn}(\hat q-y)&\text{otherwise}\end{cases}$$

Huber is $C^1$: both pieces give $\pm\delta$ at $|\hat q-y|=\delta$.

*Our decision — and why this MDP needs it.* The reward is
$R_{t+1}=-k_t-\lambda u_t$ with $\lambda=5$ CU per unmet battery kWh, and
**the penalty lands in a single interval at departure**. A transition
carrying a 40 kWh shortfall contributes $-200$ CU while an ordinary
interval contributes a fraction of a CU. Under MSE a single such sample
produces a gradient two orders of magnitude larger than its neighbours.
Concretely, for a prediction error of $-100$, MSE gives gradient
magnitude 100 while Huber with $\delta=1$ gives 1. Both are implemented;
neither is selected, because that is an experiment.

### 7.6 SGD and Adam

**Theory.** Lecture 7 p. 14 gives plain SGD; p. 45 lists "an optimiser
(SGD, RMSProp, Adam)" as an ingredient of neural Q-learning. Lecture 8
p. 17 contrasts momentum and related accelerations with "plain SGD."

Plain SGD is $\theta\leftarrow\theta-\alpha\,\partial L/\partial\theta$.
Adam keeps per-parameter first and second moment estimates,

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta\leftarrow\theta-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

*Our position.* **Step 5.2 implements no optimiser.** The gradient
interface returns per-parameter gradients, which is all either rule
needs. Phase 4 found that a constant step size broke the Robbins–Monro
condition (Lecture 6 pp. 15, 23); Adam's adaptive step does not restore
it, so a Phase 5 result will again be a finite-budget empirical fit. The
optimizer choice is deferred to later development and validation.

### 7.7 Capacity, parameter counts and complexity

**Theory.** Lecture 8 p. 29: in RL "larger networks typically do better
overall too. But they are also more susceptible to the deadly triad (van
Hasselt et al., 2018)," and "more capacity isn't free: it's one more
thing to tune." The same slide gives an operational test: "log the
largest predicted value during training. If it climbs far above any
return the task can give, you are seeing soft divergence."

**Parameter count.** For widths $n_0,\dots,n_L$,

$$P=\sum_{\ell=1}^{L}\big(n_{\ell-1}n_\ell+n_\ell\big).$$

With two hidden layers of 128 — **an illustration, not a selection**:

| Points | Inputs | Outputs | Parameters | Output layer's share |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18 | 3 | 19,331 | 2.0 % |
| 2 | 28 | 9 | 21,385 | 5.5 % |
| 3 | 38 | 27 | 24,987 | 14.1 % |
| 6 | 68 | 729 | 119,385 | **78.8 %** |

At six points the output layer holds four fifths of the model. Combined
with Lecture 8 p. 11 — only one of 729 outputs is trained per step — this
is the quantitative form of the section 1.6 reservation. The linear
control (no hidden layer) is also implemented, costing
$d_N\cdot3^N+3^N$ parameters: 57, 261, 1,053 and 50,301.

**Complexity.** A forward pass costs $\sum_\ell n_{\ell-1}n_\ell$
multiply–adds. At six points a forward pass has 118,400 multiply–adds.
A packed float64 copy of 119,385 parameters needs 0.91 MiB. Python
objects and containers require additional memory.

**Return bounds under the current defaults.** With fixed grid cap $K$,
the bill satisfies $B\le K\Delta\sum_t c_t\le24K\max_t c_t$.
The schedule contains 32 intervals at 0.30, 48 at 0.60 and 16 at 1.20
CU/grid kWh. Its daily average is 0.60.

| Points | Cap kW | Grid kWh ceiling | Fixed tariff CU | All intervals at peak CU |
| ---: | ---: | ---: | ---: | ---: |
| 1, 2 | 11 | 264 | 158.40 | 316.80 |
| 3 | 16.5 | 396 | 237.60 | 475.20 |
| 6 | 33 | 792 | 475.20 | 950.40 |

The default [arrival generator](../src/ev_charging/environment/arrivals.py)
uses capacity at most 100 kWh, initial SoC at least 0.10, target 0.80 and
a minimum stay of 60 minutes. Each admission requests at most 70 battery
kWh. The [station](../src/ev_charging/environment/station.py) starts
empty, admits only to free points and retains satisfied vehicles until
departure. Consecutive starts at one point are at least four steps apart.
Only the last stay can be shortened by horizon clipping. At most
$1+\lfloor95/4\rfloor=24$ starts fit per point. Offered counts can
exceed this bound, but rejected demand is excluded from the penalty.

Thus admitted shortage $U\le 24N\cdot70=1680N$ battery kWh and
$0\le -G_0=B+5U\le14.4K+8400N$ CU at $\gamma=1$. These are loose
real-arithmetic bounds for the stated defaults. Recompute them if
distributions, occupancy rules, horizon, tariff or penalty change.
The largest observed penalized cost was **729.70 CU** in 5,760 Phase 4
online episodes. Use it as a scale reference (Lecture 8 pp. 18, 29).
An estimate beyond that observation alone does not prove divergence.

### 7.8 Generalization limits

Lecture 7 p. 6 already warned that generalisation "isn't guaranteed" and
"needs care far from the data." Lecture 7 p. 9 adds that RL data is not
i.i.d., that the policy shapes its own data, and that targets are
non-stationary. Lecture 7 p. 23 caps the achievable result at "the best
your approximator can do."

The network may make large errors on rare inputs. Measure how often
contention and simultaneous urgency occur before attributing effects to
them. Report contended-day performance alongside the aggregate.

---

## 8 · Framework evaluation

### 8.1 The environment as it stands

| Property | Observed |
| --- | --- |
| Interpreter | CPython 3.12.13, arm64 |
| Virtual environment | `.venv`, created with `--without-pip` |
| `site-packages` | **empty** |
| `pyproject.toml` dependencies | `[]` |
| Third-party imports in Phases 1–4 | none |

Phases 1–4 are pure standard library. The environment has **no package
installer at all**, so adding PyTorch means bootstrapping pip first.
That is a material change to the environment every committed experiment
was produced in.

### 8.2 PyTorch assessment

**In favour.** Autodiff removes hand-written gradients (Lecture 8 p. 10
recommends exactly this); mature optimisers including Adam (Lecture 7
p. 45); vectorised batched forward passes; the standard choice for DQN,
so the implementation is legible to readers.

**Costs.** The new environment requires separate package management.
Threading, hardware and backend versions can affect numerical results,
especially near a tie among 729 scores. The reference implementation
remains available for independent mathematical verification.

### 8.3 Decision

The project owner approved an isolated optional PyTorch backend subject
to numerical verification. Step 5.4A installs nothing. The original
`.venv` and standard-library reference remain intact.

- Use a separate ignored `.venv-torch/` after installation authorization.
- Keep core dependencies empty and verify a supported, patched release
  against CPython 3.12 and macOS arm64 before choosing a pin.
- Record and verify each required numerical distribution's exact version.
- **CPU is the reproducibility reference.** Apple Silicon MPS would be an
  optional acceleration *investigation* only. We do not promise identical
  numerical behaviour between CPU and MPS, and any MPS result must be
  reported as a separate configuration, never merged with CPU results.
- Equivalence would be demonstrated before use: the stdlib network and
  the PyTorch port must agree on forward passes and gradients to a stated
  tolerance on fixed weights.

No other dependency is proposed. No plotting, array or data-frame library
is needed: Phases 2–4 produce their HTML reports from the standard
library alone.

---

## 9 · Network architecture

[`src/ev_charging/agents/network.py`](../src/ev_charging/agents/network.py).

### 9.1 Shape

`NetworkSpec(inputs, outputs, hidden, activation, seed)` fully determines
the architecture and its initial weights. `for_station(chargers, inputs,
…)` builds the per-size network, taking the feature width from the
caller. Selection utilities import mask helpers from the feature module.
The arithmetic itself takes numerical vectors.

| Points | Inputs | Outputs | Hidden (configurable) |
| ---: | ---: | ---: | --- |
| 1 | 18 | 3 | any tuple, default (128, 128) |
| 2 | 28 | 9 | ” |
| 3 | 38 | 27 | ” |
| 6 | 68 | 729 | ” |

`hidden=()` gives the purely linear Lecture 7 p. 23 model, kept as an
experimental control: it isolates what the non-linearity contributes.

### 9.2 Output layer

The output layer is **affine with zero initial bias**. This matters
physically: every reward here is $-k_t-\lambda u_t\le0$, so every action
value is at most zero. A non-negative output activation could not
represent the function at all. A test sets the output bias to
$(-120,-95.5,-0.25)$ and asserts those values come back.

Zero initial biases do not force zero outputs. A zero estimate is
optimistic for a strictly negative expected return.

### 9.3 Initialization

The reference draws from a private seeded generator. ReLU hidden weights
use variance $2/n_{in}$. For symmetric inputs ReLU halves the second
moment. The factor two compensates approximately under independence
assumptions. Tanh and output weights use $1/n_{in}$, which differs from
Glorot's $2/(n_{in}+n_{out})$ for unequal widths. No stability guarantee
follows from these initialization choices.

### 9.4 Separate networks per station size

The approved heads have distinct catalogue widths. ID 7 means $(11,5.5)$
at two points and $(0,0,0,0,11,5.5)$ at six. `for_station` supports
only 1, 2, 3 and 6 points.

**No hidden sizes are selected and no optimality is claimed.** The
defaults exist so tests have something to construct.

---

## 10 · Masked selection

`select(network, features, mask)` applies the Step 5.1 mask to the
network's outputs *before* any maximisation:

1. Reject a mask whose length differs from the output width.
2. Reject non-boolean mask entries.
3. Reject an all-false mask — **a terminal observation has no action**,
   and must not silently return the idle command.
4. Score all outputs, drive infeasible indices to $-\infty$, take the
   argmax with a lowest-index tie-break.

Every finite feasible score exceeds $-\infty$, so the maximizer
must be a feasible index when the mask is valid. A test gives every
infeasible command a bias of $+999$ and every feasible one $-999$, then
asserts the selection is feasible.

`select_batch` handles batched observations with matching masks,
rejecting length mismatches and empty batches. `masked_values` exposes
the masked vector for a future TD target, which the approved MDP §7
requires to be masked as well.

The lowest-index helper is a deterministic numerical diagnostic.
The policy uses seeded uniform selection over exact feasible maxima (§15).

---

## 11 · Verification

**404 of 404 tests pass**, including 97 Phase 5 tests (37 features, 39
network, 21 provenance). Phase 4's `analyze_comparison` still verifies
its records.

| Area | Evidence |
| --- | --- |
| Dimensions, all four sizes | 18/28/38/68 inputs; 3/9/27/729 outputs |
| Parameter counts | formula, literals and `len(parameters())` agree |
| Hand-calculated forward | ReLU cutoff and linear region, exact equality |
| Hand-calculated backward | both layers, exact equality |
| Gradient correctness | central finite differences over every weight |
| Finite outputs | all sizes, several input vectors |
| Negative Q-values | asserted directly |
| Gradient reaches every layer | asserted; dead-ReLU zero case also asserted |
| Masked selection | infeasible scored +999 and still not selected |
| Batching | batch equals row-by-row; mismatches rejected |
| Invalid shapes, non-finite, booleans | rejected |
| Reproducible initialization | same seed identical; instances independent |
| Encoder and simulator integration | 96-step episodes at all four sizes |
| Historical provenance | protocol digest pinned; Phase 4 files present |
| Future provenance | unrelated addition ignored; real edit detected |

---

## 12 · Step 5.2 limitations

1. **Nothing is trained.** No claim is made that this architecture can
   learn this task.
2. **No hidden size, activation, loss or optimiser is selected.** Every
   default exists only so tests can construct an object.
3. **The 729-output head remains the main risk**, now quantified: 78.8 %
   of parameters at six points, with one output trained per step.
4. **Runtime.** Section 17 reports the original timing diagnostic and
   the audit repeat. Accelerated throughput remains unmeasured.
5. **Numerical safety.** The reference checks weights and biases,
   preactivations before nonlinearities, activations, final predictions,
   intermediate and parameter gradients, loss inputs, residuals and both
   loss outputs. A nonfinite value aborts evaluation. For example, ReLU
   could otherwise map a NaN to zero through a failed comparison.
   Float64 equivalence across implementations requires separate tests.
6. **Provenance pins source text, not behaviour.** Undeclared data files
   and `importlib` with computed names both escape it.
7. **Reachable-state counts are unmeasured at 2, 3 and 6 points**, since
   no multi-point tabular encoder exists. The multi-point rows in
   section 1.1 are upper bounds of unknown tightness.
8. **Policy ties.** Both phases sample exact ties uniformly. Generator
   consumption differs, so equal seeds need not yield identical actions.

---

## Step 5.3 · Experience replay infrastructure

**Infrastructure only.** No TD target, no target network, no Double DQN,
no training loop. Nothing was installed. No reserved Phase 6 scenario
was touched.

---

## 13 · Mathematics of experience replay

### 13.1 Consecutive transitions are correlated

**Theory.** Lecture 7 p. 9: "Experience is not i.i.d.: successive time
steps are correlated," the agent's policy shapes the data it receives,
and targets are non-stationary. Lecture 8 p. 16 states the consequence
for deep learning directly: supervised deep learning "assumes gradients
are sampled i.i.d., and mini-batches usually work better than single
samples," whereas "online RL updates on every new step, and consecutive
updates are strongly correlated" — "like learning about a whole city
from one street."

The same slide quantifies it on a regression task: fed in trajectory
order, the last pass swings between about 1.2 and 3.3 times the best
achievable error; shuffled, the final error is within 1 % of it.

**Our case is worse than the lecturer's illustration.** Within one
charging day the clock advances monotonically, so `time_fraction`,
`time_sin` and `time_cos` move smoothly across 96 consecutive
transitions; the tariff is a step function of the same clock; and a
single connected vehicle persists across its whole stay, so its ten
features drift slowly rather than resampling. Consecutive transitions
are therefore nearly deterministic functions of one another. An online
update sequence would sweep once through morning, then afternoon, then
evening, exactly the failure mode Lecture 8 p. 16 draws.

### 13.2 Experience replay and sample reuse

**Theory.** Lecture 7 p. 43 gives the mechanism in four steps:

1. Store experience $D=\{S_0,A_0,R_1,S_1,\dots,S_t\}$.
2. Sample transitions $(S_n,A_n,R_{n+1},S_{n+1})$ with $n\le t$.
3. Apply an SGD update,
   $\Delta w=\alpha\big(R_{n+1}+\gamma v_w(S_{n+1})-v_w(S_n)\big)\nabla_w v_w(S_n)$.
4. "Repeat; old data is re-used."

Lecture 7 p. 41 supplies the motive for reuse: "Gradient descent is
simple and appealing, but not sample efficient." Lecture 7 p. 44 lists
experience replay among the techniques that transfer easily to deep
networks.

**Sample efficiency for us.** One simulated day yields 96 transitions.
Online learning consumes each once. With a buffer of capacity $C$ and a
batch of $B$ drawn per step, each stored transition is seen about
$B\cdot C/C=B$ times on average before eviction at steady state — more
precisely, expected reuse is $B$ times the number of steps it survives,
divided by the buffer size. The practical point is that reuse is a
multiplier on a simulator that costs real time to run.

### 13.3 Uniform random sampling and mini-batches

**Theory.** Lecture 7 p. 43's chart contrasts "in the order the data
came" with "shuffled, like a replay buffer." Lecture 8 p. 17 states that
replay and Dyna-style planning "reduce the correlation between
consecutive updates, and support mini-batch updates instead of plain
SGD." Lecture 8 p. 22 notes that "DQN samples from replay uniformly" and
that prioritising by $|\delta|$ is an alternative.

**Our decisions.**

- **Uniform sampling.** Step 5.3 implements uniform sampling only.
  Prioritised replay (Lecture 8 p. 22) changes the sampling distribution
  and therefore needs importance weights to stay unbiased; adopting it
  now would add a confound before a baseline exists.
- **Without replacement within a mini-batch.** A transition cannot
  appear twice in one gradient step, so no single sample is silently
  double-weighted. Mini-batches may overlap and their data can be correlated.
- **A dedicated stream.** The buffer owns a private generator (§15).

### 13.4 Capacity and warm-up

Neither parameter is fixed by the course; both are **our decisions**,
and both are deferred rather than chosen here.

**Capacity** trades decorrelation against staleness. A buffer of $C$
transitions at 96 per day holds roughly $C/96$ days of experience. Too
small, and consecutive samples remain correlated; too large, and the
buffer is dominated by a policy the agent has long since abandoned —
which makes the off-policy corner of §13.5 worse. The implementation
takes any positive capacity and evicts strictly oldest-first.

**Warm-up** is the minimum stored experience before the first learning
step. Updating against a near-empty buffer means repeatedly fitting a
handful of highly correlated transitions, which is the correlated regime
replay exists to avoid. `ReplayBuffer.ready(warmup)` exposes the gate;
no value is selected.

### 13.5 Replay is what makes the learning off-policy

**Theory.** Lecture 7 p. 43 warns plainly: "Beware: the data is
off-policy if the policy changes." Lecture 7 p. 36's watch-out is
blunter: "Off-policy shows up even when you don't plan it: replay old
data, and you're off-policy." Lecture 7 p. 39 asks it as exercise 13 —
which ingredient of the deadly triad does experience replay add? The
answer is off-policy learning.

A transition stored at step $n$ was generated by the policy as it then
was. By the time it is sampled, the weights have moved, so the behaviour
distribution that produced the data is not the target policy being
evaluated. Lecture 8 p. 18 states it as a property of the buffer: "the
replay buffer holds data from a mixture of past policies."

### 13.6 The deadly triad, and what the empirical evidence says

**Theory.** Lecture 8 p. 18 enumerates DQN's three corners explicitly:
function approximation (a neural network fits the action values),
bootstrapping (the target uses $\max_a q_\theta(s,a)$) and off-policy
learning (the replay buffer). Lecture 7 p. 36: all three together "may
diverge," and "any two of them are fine."

The slide also reports the measurement: van Hasselt et al. (2018) found
"unbounded divergence was rare. More common: value estimates that
explode early on, then recover. They called it soft divergence." The
plain-words note is the one to keep: "The guarantees die, but the
patient usually survives. While the values are wrong, though, the policy
built on them is wrong too."

The buffer supports reuse of data from earlier behavior policies.
Off-policy learning also arises when a greedy target differs from an
exploratory behavior policy. A buffer alone performs no learning.
Combining these data with a neural approximator and a bootstrapped
target can make training unstable. Log value magnitudes and finite
checks alongside the physical return bounds in §7.7. A large estimate
relative to the empirical 729.70 CU maximum merits investigation.

### 13.7 Limitations of experience replay

1. **It adds the off-policy corner** (§13.5). Replay buys decorrelation
   at the cost of the one guarantee the design still had.
2. **Stale data.** Old transitions were generated by worse policies. In
   our MDP the *environment* is stationary, so a stored transition
   remains a valid sample of the dynamics; what goes stale is its
   relevance to the current policy's state distribution.
3. **Uniform sampling ignores informativeness.** The shortage penalty
   lands on roughly one transition per admitted session, so the
   transitions that carry the largest learning signal are a small
   minority that uniform sampling draws rarely. Lecture 8 p. 22's
   prioritised replay targets exactly this, at the cost of bias.
4. **Memory.** Measured in §17.1.
5. **It does not fix non-stationary targets.** Lecture 7 p. 9 lists
   bootstrapping itself as a source of non-stationarity; replay
   addresses correlation, not that.
6. **Within-episode correlation survives partially.** Two transitions
   from the same vehicle's stay remain related even when drawn into
   different batches; replay reduces correlation between *consecutive
   updates*, not between stored samples.

---

## 14 · Replay interfaces

[`src/ev_charging/agents/replay.py`](../src/ev_charging/agents/replay.py).
Its import closure is **itself alone** — the module depends on no other
project module, so no simulator, scenario or offer stream can enter
stored experience even by accident.

### 14.1 Packed action masks

`ActionMask(bits, size)` stores feasibility as one integer whose bit $i$
is set when permanent action $i$ is feasible, plus the catalogue width so
trailing zeros stay meaningful. `pack()` rejects non-boolean entries;
`unpack()` recovers the tuple exactly; `allows(i)`, `count` and `empty`
read it without unpacking.

Measured sizes for one mask:

| Points | Actions | Packed bytes | Boolean tuple bytes | Saved |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 76 | 120 | 36.7 % |
| 2 | 9 | 104 | 168 | 38.1 % |
| 3 | 27 | 104 | 312 | 66.7 % |
| 6 | **729** | **200** | **5,928** | **96.6 %** |

Exactness is preserved: a round-trip test over all four catalogue widths
asserts `pack(m).unpack() == m` and per-index agreement.

### 14.2 Transition

A frozen, slotted dataclass holding exactly the seven required fields:
`state`, `mask`, `action`, `reward`, `next_state`, `next_mask`,
`terminal`. Validation at construction rejects:

- a state that is not a nonempty tuple, or contains a non-finite value;
- a successor state or mask of a different width;
- a non-finite reward;
- a non-boolean terminal flag, or a non-integer action (a `bool` is
  refused explicitly, since `True == 1` in Python);
- **an executed action that was infeasible under `mask`**;
- a live current or successor mask that excludes the idle command,
- **a terminal flag disagreeing with an empty successor mask**, in both
  directions.

`build()` converts caller sequences into tuples and packed integers, so
a caller that later mutates its own list cannot change stored
experience. Tests mutate the source list and the source mask after
construction and assert the transition is unchanged; attribute
assignment raises `FrozenInstanceError`.

### 14.3 ReplayBuffer

| Member | Behaviour |
| --- | --- |
| `ReplayBuffer(capacity, *, seed, features=None, actions=None)` | positive capacity, explicit integer seed, optional declared shape |
| `append` | circular write; once full, replaces strictly the oldest |
| `extend` | append in order |
| `__iter__` | snapshot, oldest to newest, which is the eviction order |
| `__len__`, `added`, `full` | stored count, lifetime count, capacity reached |
| `ready(warmup)` | warm-up gate |
| `sample(batch_size)` | uniform, **without replacement**, from the private stream |
| `reset_stream` | rewind sampling without discarding experience |
| `clear` | keep declared dimensions and stream position, release inferred dimensions |

**Atomic binding.** Validate each declared width separately. Infer only
missing widths from the first accepted item. Both `append` and `extend`
check all proposed items before committing dimensions, writing data or
advancing the eviction cursor. Rejection preserves the previous buffer.

**Future training contract.** Use one buffer per fit and bind its run
manifest to `FEATURE_VERSION`, layout, ordered feature names, public
station configuration and ordered joint commands. Compare those fields
or their canonical digests before any resume or import. Reject a mismatch
even when widths agree. The current in-memory buffer checks shape only.

---

## 15 · Tie-breaking

**Adopted: seeded uniform choice among the feasible exact maxima**,
matching Phase 4's `EpsilonGreedyPolicy`, which calls
`rng.choice(_maximizers(values))`. A tabular and a network agent now
use the same distribution over ties. Their draw sequences may differ.

`maximizers(values, mask)` returns the feasible IDs attaining the exact
maximum; equality is exact, as in Phase 4. `select_uniform(network,
features, mask, rng)` draws uniformly among them, and skips the draw
entirely when the maximum is unique, so the stream advances only when a
tie actually occurs. `MaskedGreedyPolicy` wraps a network and an encoder
behind the project's `SchedulingPolicy` contract with a private seeded
stream and a `reset()`.

**Seed allocation for Phase 5.** Keep scenario IDs in the separately
approved split manifest. Use a distinct nonnegative scenario ID per day
inside each pool and reuse a matched day across policies deliberately.
Never allocate a Phase 6 ID here. The simulator receives its scenario ID
directly. The agent receives no scenario ID.

`phase5_seeds(master, run)` in `provenance.py` derives five positive
63-bit seeds from SHA-256 of the versioned master, unique run index and
role. Bit 62 separates the roles from the project's small scenario IDs.
Three low bits carry distinct role tags. In order these seed network
initialization, exploration, training ties, replay sampling and frozen
evaluation. Record the master, run index and derived map, check for
collisions across a planned study and allocate fresh evaluation indices
for repetitions. Advance training streams across episodes. Frozen probes
use their own stream and cannot advance training randomness.

Separate generator objects prevent state interference. Equal seeds can
produce identical underlying sequences. Distinct labels and seeds avoid
accidental reuse without proving statistical independence.

**Diagnostic.** With default development seed 100, an idle trajectory,
one hidden layer of eight units and initialization seed 1, the untrained
network had the following exact feasible ties.

| Points | Decisions | With >1 feasible action | With an exact tie |
| ---: | ---: | ---: | ---: |
| 1 | 96 | 31 | **0** |
| 2 | 96 | 43 | **0** |
| 3 | 96 | 51 | **0** |
| 6 | 96 | 68 | **0** |

A continuous-valued network almost never produces bitwise-equal outputs.
A constant table ties on every multi-action decision. This one initialized
network trajectory says little about tie rates after training. Saturated
units or reduced precision can change them.

---

## 16 · Worked examples

**A. Packing.** `pack((True, False, True))` gives `bits = 0b101 = 5`,
`size = 3`, `count = 2`. `allows(0)=True`, `allows(1)=False`,
`allows(2)=True`. The terminal mask `(False, False, False)` gives
`bits = 0`, and `empty` is `True`.

**B. A live transition**, one charger, 18 features and 3 actions:
action 1, reward −12.5, mask `(T, T, F)`, successor mask `(T, F, F)`,
`terminal = False`. Accepted: action 1 is feasible under the current
mask, and the successor still admits the idle command.

**C. Terminal handling.** With successor mask `(F, F, F)` and
`terminal = True` the transition is accepted. Both mismatches are
refused with *"terminal must agree with an empty successor mask"*: a
closed successor flagged live, and a live successor flagged closed.

**D. Insertion and eviction**, capacity 3, appending rewards 0 to −4:

| After appending | `len` | `added` | `full` | Contents, oldest to newest |
| ---: | ---: | ---: | :---: | --- |
| 0.0 | 1 | 1 | no | [0.0] |
| −1.0 | 2 | 2 | no | [0.0, −1.0] |
| −2.0 | 3 | 3 | **yes** | [0.0, −1.0, −2.0] |
| −3.0 | 3 | 4 | yes | [−1.0, −2.0, −3.0] |
| −4.0 | 3 | 5 | yes | [−2.0, −3.0, −4.0] |

`added` keeps counting after eviction, so lifetime throughput stays
visible.

**E. Sampling.** Two buffers holding rewards 0…9, both seeded 7, each
drew `[5.0, 2.0, 6.0, 9.0]`; seed 8 drew `[3.0, 5.0, 6.0, 1.0]`. A
full-size draw of 10 returned 10 distinct stored objects, confirming
sampling without replacement. Over 2,000 draws of 2 from a 10-item
buffer, every index was selected between 250 and 550 times against an
expectation of 400.

**F. A real episode.** Running the simulator at 1 and 3 points stores
exactly 96 transitions, of which exactly one is terminal and it is the
last. Every stored action is feasible under its own stored mask, and the
summed stored rewards equal the simulator's own `cumulative_reward` to
nine decimal places.

---

## 17 · Computational feasibility

Measured with `tests/check_replay_cost.py` on arm64 macOS, CPython
3.12.13, no scenario seeds used. **Measured timings and extrapolated
budgets are reported separately.**

### 17.1 Measured memory

Deep byte size of one stored transition, counting every referenced
object once:

| Points | Features | Actions | Bytes per transition | 100k transitions |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18 | 3 | 1,524 | 145.3 MiB |
| 2 | 28 | 9 | 2,192 | 209.0 MiB |
| 3 | 38 | 27 | 2,860 | 272.8 MiB |
| 6 | 68 | 729 | 5,000 | 476.8 MiB |

A 100,000-transition buffer is about 1,000 simulated days. Memory is
**not** the binding constraint: even six points at 500,000 transitions is
2.3 GiB, and the packed masks already removed the term that would have
dominated. Python object overhead dominates what remains — a `float` is
24 bytes and a tuple adds 8 per pointer — so a vectorised backend would
store the same content in roughly an order of magnitude less.

### 17.2 Measured throughput

Standard-library network, two hidden layers of 128:

| Points | Parameters | Batch | Forward ms | Backward ms | Per sample µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19,331 | 32 | 16.3 | 47.3 | 1,989 |
| 3 | 24,987 | 32 | 22.2 | 61.7 | 2,621 |
| 6 | 119,385 | 32 | 97.7 | 327.4 | 13,284 |
| 6 | 119,385 | 128 | 400.4 | 1,368.6 | 13,820 |

Converting to arithmetic throughput shows the problem is not the
algorithm:

| Points | MACs per forward | Batch-32 MACs | Achieved |
| ---: | ---: | ---: | ---: |
| 1 | 19,072 | 610,304 | 37.4 M MAC/s |
| 3 | 24,704 | 790,528 | 35.7 M MAC/s |
| 6 | 118,400 | 3,788,800 | 38.8 M MAC/s |

**Historical measurement.** The pre-hardening reference achieved about
37 M MAC/s. The audit repeat at six points measured 98.567 ms forward
and 334.218 ms backward at batch 32, or 38.44 M forward MAC/s.
The added numerical checks can change runtime. Neither measurement is
a post-hardening timing or an accelerated-backend benchmark.

### 17.3 Extrapolated training budgets

**Projection model.** One full confirmation fit uses 2,000 days × 96
steps. Assume one single-row inference per step and one update per step
with two batch forwards and one reference backward. The latter itself
recomputes activations. Caching can reduce this cost. Optimizer work,
target copies, simulation, tensor conversion and probes add costs.
These projections are neither measured fits nor rigorous runtime bounds.

| Points | Batch | s/update | Hours per fit | Days for 5 fits |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 0.081 | 4.3 | 0.9 |
| 3 | 32 | 0.107 | 5.7 | 1.2 |
| 6 | 32 | 0.526 | **28.1** | **5.8** |
| 6 | 128 | 2.173 | 115.9 | 24.1 |

The audit repeat gave $2(98.567)+334.218+3.109=534.461$ ms per step,
about 28.50 hours per full fit. Compare two serial projections at batch 32.

| Workload | Training days | Projected elapsed days |
| --- | ---: | ---: |
| 120 full 2,000-day fits | 240,000 | 142.52 |
| Actual Phase 4 experimental budgets | 115,000 | 68.29 |

The original approximately 140-day estimate assumed 120 full fits.
Phase 4 included shorter screens and 96 additional development days.
At one update per four steps only the update term is divided by four.
Inference still occurs each step. No deep training budget is selected.

**Step 5.4A reference repeat.** The question was whether numerical checks
would add appreciable runtime. We expected extra work to validate every
parameter and gradient. The same local diagnostic used CPython 3.12.13
on macOS arm64, two 128-unit hidden layers, generated inputs seeded by
station size and median timings over three groups of repeated calls.
The batch-32 results below include the checks. The last column uses the
same projection formula as the audit.

| Points | Forward ms | Backward including recomputation ms | Projected hours per 2,000-day fit |
| ---: | ---: | ---: | ---: |
| 1 | 44.857 | 80.458 | 9.15 |
| 2 | 51.037 | 86.796 | 10.16 |
| 3 | 59.895 | 104.225 | 12.05 |
| 6 | 277.686 | 546.179 | 59.21 |

At six points the single forward took 8.645 ms. The estimated cost was
1.11020 s per update, or 296.05 serial days for 240,000 training days
and 141.86 for 115,000. This slowdown is consistent with the additional
checks. The local microbenchmark cannot separate their contribution
from host load or establish a future backend speedup. Keep the safeguards
in the reference implementation.

### 17.4 Conditional backend approval

The project owner approved verification of an accelerated backend in a
later step. Its speedup and numerical agreement remain unmeasured.

- **Isolated environment.** A separate `.venv-torch`, leaving `.venv`
  byte-identical so every Phase 1–4 result stays reproducible in the
  environment that produced it. A future optional dependency group would
  preserve the dependency-free core.
- **Version selection deferred.** Verify compatibility and security
  before pinning a release for the isolated CPU reference.
- **Recorded.** The provenance manifest's `packages` field already
  carries third-party versions, and §6.2's drift check covers it.
- **CPU is the reproducibility reference.** Apple Silicon MPS stays an
  acceleration *investigation*; no identical numerical behaviour is
  promised, and any MPS result must be reported as a separate
  configuration.

**How equivalence would be verified**, before any PyTorch result is
used scientifically:

1. **Weight transfer.** Load the stdlib network's weights into the
   PyTorch module and assert identical shapes layer by layer.
2. **Forward agreement.** On a fixed set of encoded observations
   spanning all four station sizes, assert agreement to a stated
   tolerance — `1e-12` in float64, with a separately stated looser
   tolerance if float32 is used.
3. **Gradient agreement.** Compare per-parameter gradients for a fixed
   output gradient against the stdlib backward pass, which is itself
   already validated against central finite differences (§7.4).
4. **Selection agreement.** Assert the two produce the same masked
   greedy action on every observation of a full development episode,
   since a 729-way argmax is sensitive to last-bit differences.
5. **Determinism.** Fix seeds, set `torch.use_deterministic_algorithms`
   and single-threaded execution, and assert two runs agree bitwise.
6. **Documented divergence.** Any tolerance that cannot be met must be
   reported, not widened silently.

If equivalence at a defensible tolerance cannot be demonstrated, the
fallback is to keep the stdlib implementation and **reduce the
experimental scope** — fewer station sizes, fewer fits, or a smaller
budget — rather than report results from an unverified backend. That
trade is the owner's to make.

---

## 18 · Step 5.3 limitations and unresolved decisions

1. **Nothing is trained.** No TD target, target network, Double DQN or
   optimiser exists.
2. **Capacity and warm-up are unselected.** Both are exposed and
   validated; neither has a justified value.
3. **Uniform sampling only.** Prioritised replay (Lecture 8 p. 22) is
   not implemented, and §13.7 notes that the highest-signal transitions
   — the departure penalties — are exactly the minority uniform
   sampling draws rarely.
4. **Reuse is unmeasured.** No experiment has established how many times
   a transition should be replayed here.
5. **Tie rates** remain unknown for trained networks (§15).
6. **Memory figures** depend on Python object layout and sharing.
7. **Training budgets** are projections under explicit assumptions (§17.3).
8. **Stability** remains an empirical question (§13.6).
9. **729.70 CU** is the empirical maximum from the locked comparison.
10. **Backend installation and verification** were pending at Step 5.3.

## 19 · Step 5.4A verification

Run from the project root with the original interpreter.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_replay_cost.py
```

All 471 tests passed locally, including 307 Phase 0–4 regressions,
45 feature tests, 44 network tests, 48 replay and policy tests and
27 provenance tests. The optional ledger check requires local frozen
policies. It ran here. Only temporary fixtures received source edits.

An independent check enumerated all permanent commands on 12 development
days (seeds 42, 117 and 731, load multiplier 3, all four sizes).
Uniform draws used a private generator seeded by the day ID plus 500.
All 223,488 mask entries, including the four sizes' terminal entries,
matched the station and feasibility helper. Exact vectors matched their
padded prefixes. These checks exercise correctness, not policy quality.

The verified Phase 4 manifest retained all 48 recorded digests. Using
the original scientific functions, all 288 comparison rows matched both
archived decompressed datasets byte for byte. The recalculated analysis
matched the verified analysis. No held-out day was generated or scored.

## 20 · Step 5.4C — CPU tensor implementation

### Theory and derivation

Lecture 7 pp. 14 and 23 derive gradient updates for approximate values.
Page 24 places one action in each row of the output weights. Lecture 8
p. 7 motivates nonlinear hidden layers, p. 9 derives the chain rule on a
graph, p. 10 illustrates automatic differentiation with JAX and p. 11
connects action-out prediction to feedback on the executed action. Page
16 discusses mini-batches. These are one-based local PDF pages. The
following batch notation, test objectives, tolerances and implementation
are project decisions. Targets here are supplied constants.

With N physical slots use $d=8+10N$ exact features and $m=3^N$ permanent
commands. The pairs $(d,m)$ are (18,3), (28,9), (38,27) and (68,729).
For B observations stacked as rows, $H_0=X$ and

$$
Z_l=H_{l-1}W_l^\top+\mathbf{1}_B b_l^\top,\quad
H_l=\phi(Z_l)\ (l<L),\quad Q=Z_L.
$$

Each $W_l$ is output by input. Biases broadcast across observations.
One matrix multiplication computes every row. $Q_{ia}$ estimates the
return for row i and permanent ID a, before feasibility filtering.
The unrestricted last layer represents negative returns. With no hidden
layers the model is affine. ReLU is $\max(0,z)$ with slope 1 for positive
z and 0 elsewhere by convention. Tanh has slope $1-\tanh^2 z$.
The reference uses a saturating exponential formula for tanh. The tensor
kernel can differ in the last bits, especially near cancellation.

For a feasible executed ID $a_i$ and fixed target $t_i$, gather
$e_i=Q_{i,a_i}-t_i$. Use either $\ell(e)=e^2/2$ or the Huber form
$\ell(e)=u^2/2+\delta(|e|-u)$ with $u=\min(|e|,\delta)$, $\delta>0$.
The derivatives are e and $\mathrm{clip}(e,-\delta,\delta)$.
The per-row losses are available individually. The scalar batch objective
is their arithmetic mean. Its final-layer derivative is

$$
D_{L,ia}=\mathbf{1}[a=a_i]\,\ell'(e_i)/B.
$$

For two selected predictions 3 and −2 with targets 1 and −1, the
residuals are 2 and −1. Half-square losses are 2 and 0.5, averaging
1.25, with selected gradients 1 and −0.5. At Huber threshold 1 the losses
are 1.5 and 0.5, averaging 1, with gradients 0.5 and −0.5. Additional
unselected columns contribute zero direct gradient and never change
the denominator. Shared hidden parameters can still affect all outputs.

Reverse-mode differentiation sums paths to each shared parameter.

$$
\nabla W_l=D_l^\top H_{l-1},\qquad
\nabla b_l=D_l^\top\mathbf{1}_B,\qquad
D_{l-1}=(D_lW_l)\odot\phi'(Z_{l-1})\quad(l>1).
$$

The reference sweeps one example at a time. Summing its derivatives
with upstream scaling $1/B$ gives the comparison for automatic
differentiation. No bootstrap, optimizer step or policy training is
involved. Neither loss is selected for future experiments.

### Prespecified initial numerical check

**Question.** With the same binary64 weights, does vectorization preserve
values, selected losses, derivatives and exact feasible decision sets?
We expect rounding-level differences in arithmetic. A change in the
maximizer set remains scientifically relevant even within tolerance.

Use CPU float64, deterministic algorithms and one intra-op and inter-op
thread. Copy the Python initialization directly. It draws independent
pseudorandom Gaussian weights from the local seeded stream with variance
$2/d_{in}$ for ReLU hidden layers and $1/d_{in}$ for tanh hidden layers
and all outputs. Initial biases are zero. Identical seed numbers across
different RNG algorithms would not ensure identical weights.

For each station compare the linear control and two 128-wide hidden layers
with ReLU or tanh. Use three hand-built public snapshots per case with
empty, partially occupied and full layouts (at N=1 vary the occupied
vehicle's power). Compare singles and batches, both losses, all
parameters' gradients and seeded decisions. Require exact parameter
bytes through transfer and serialization. For arithmetic require
$|x-r|\le10^{-12}+10^{-12}|r|$ per element where r is the Python
reference. This allows short binary64 reductions and elementary-function
rounding with an absolute floor near zero. It is a test criterion, not a
global error bound. Report maxima of absolute error and $|x-r|/|r|$
over nonzero r, checking zero references separately. Numerical agreement
does not imply identical bits or identical rankings.

Keep the original Boolean feasibility mask in permanent catalogue order.
Only a masked copy may contain negative infinity. Exclude terminal masks
from selection. Only exact maxima share the seeded uniform draw. Flag
strictly lower feasible values within twice the comparison allowance of
the maximum as near ties. The factor two allows both scores to move.
Report disagreements even when the numerical tolerance passes. Full-day
decision comparisons and the independent audit remain for Step 5.4D.

### Implementation and review guide

The optional [CPU backend](../src/ev_charging/agents/torch_network.py)
uses PyTorch 2.15.0 under the [isolated setup](PYTORCH_ENVIRONMENT.md).
The original Python network, encoder, replay and policy remain independent
of this module. No package initializer imports it. There is no optimizer,
target calculation or policy training in this implementation.

- `_require_torch` gives an actionable error if the optional dependency
  is absent. `_check_spec` limits the model to approved exact widths.
  `TorchActionValueNetwork(reference)` validates the source and creates
  a separate parameter list. `for_station` uses the original initializer
  once for reproducible construction. There are no shared tensor buffers.
- `_validate_vector` requires Python float lists at transfer time.
  `parameters` yields one matrix and then one bias vector per layer.
  `_layers` checks each live pair against its expected dimensions.
  `to_reference` materializes a fresh Python network. No transpose or
  implicit precision conversion is required. The scalar validation loop
  occurs at transfer, outside repeated forward and backward arithmetic.
- `_checked` enforces dense CPU storage, shape and dtype. `_rows` checks
  rank and rejects empty batches. `_finite` checks all tensor elements.
  `_guard` validates intermediate results before saturation or masking
  can conceal overflow and attaches a gradient check when recording.
  These safeguards carry runtime cost. Section 17 and Step 5.4B timings
  do not measure this implementation.
- `forward` accepts a float64 vector or matrix with the appropriate last
  dimension and preserves the batch axis. It uses one tensor operation
  per affine map and per hidden activation. No Python loop over batch
  rows, actions or scalar products is needed during forward propagation.
  The caller supplies encoded features and their matching public mask.
  Use `torch.tensor(encoder.encode(obs), dtype=torch.float64)` on CPU
  and `torch.tensor(obs.action_mask, dtype=torch.bool)`. A stored replay
  mask gives the same order via `ActionMask.unpack()`.
- `masked` checks all raw outputs first and creates a separate masked
  tensor. `select` handles a single feature vector under no-grad and
  returns a `Decision` containing the action, exact maximizers and
  lower near ties. The caller owns the private Python Random stream.
  Tied permanent IDs stay in ascending order. A unique winner consumes
  no draw. A Boolean mask alone cannot prove its origin. The station
  encoder validates it against public physics before use.
- `action_loss` takes raw batch predictions, a matching Boolean mask,
  a length-B int64 action vector and length-B fixed float64 targets.
  It rejects infeasible IDs and differentiable targets. Use reduction
  `none` for B terms or `mean` for the scalar. A supplied positive
  `huber_delta` selects Huber for that call. The default half-square
  is an API convenience. Gradients remain available through autograd.
- `to_json` and `from_json` exchange parameter text only. `_metadata`
  records the format, feature version, exact layout, action order,
  binary64 precision and complete network specification. `_unique`
  rejects duplicate keys. Loading requires a separately trusted expected
  specification, caps text length relative to its parameter count,
  validates fields, shape and finite float values, and constructs a new
  instance. No pickle, arbitrary class names, executable model code or
  optimizer state enter the format. Shape and syntax checks cannot
  authenticate a valid-looking weight change or detect a deliberately
  reordered square matrix. Future fits must pin file digests and the
  full public encoder and station configuration in provenance.

### Initial verification results

The [comparison diagnostic](../tests/check_torch_network.py) uses
`examples` to build three public snapshots at steps 0, 1 and 2 with
the existing test fixtures and actual feasibility helper. The second
has one 5.5 kW vehicle. The third has 11 kW vehicles in all slots.
`tensor` makes CPU float64 conversion explicit. `flat` preserves order
and `reference_gradient` sums the Python analytical sweeps in tensor
storage. The sum itself uses PyTorch. This initial comparison therefore
shares some infrastructure with the candidate. The independent review
remains necessary.

`compare` checks a model, its JSON restoration, both input ranks,
decisions and three reverse signals. One signal is a fixed unit derivative
on column zero in each row. The other two use the highest feasible ID
in each row with fixed targets −0.25, −2 and −5 and Huber threshold 1
where applicable. `errors` checks the prespecified tolerance and reports
the maxima. `main` uses master seed 5403 with the existing phase5_seeds
function and run indices 0–11 in the order below, using the initialization
and tie streams. It records dependency hashes and fails on any sampled
decision disagreement. No scenario generator runs in this diagnostic.

Across the 12 models, 421,848 parameter entries transferred and returned
byte for byte. Restored batch outputs also matched their tensor originals
byte for byte. A fresh process reproduced the full local JSON record
exactly. Every element passed the combined arithmetic criterion. Zero
reference entries had zero absolute discrepancy.

| Quantity | Maximum absolute error | Maximum relative error |
| --- | ---: | ---: |
| Single prediction | 6.661e-16 | 2.600e-13 |
| Batch prediction | 1.110e-15 | 6.610e-13 |
| Fixed upstream gradient | 1.110e-15 | 1.066e-11 |
| Half-square terms | 1.332e-15 | 1.824e-15 |
| Half-square mean | 8.882e-16 | 1.921e-16 |
| Half-square gradient | 3.109e-15 | 1.562e-11 |
| Huber terms | 4.441e-16 | 1.824e-15 |
| Huber mean | 4.441e-16 | 2.325e-16 |
| Huber gradient | 4.441e-16 | 1.908e-10 |

The peak relative discrepancy occurs for two chargers with tanh.
The reference derivative −2.9797726138966474e−8 and the tensor result
−2.9797726144651097e−8 differ by 5.685e−18. The absolute tolerance
dominates there. The absolute and relative maxima can come from different
entries. No tolerance was adjusted after measurement.

Per-model maxima combine both forward ranks, both losses including their
means, and all three gradient checks in their respective columns.

| N | Model | Q abs | Q rel | Loss abs | Loss rel | Gradient abs | Gradient rel |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | linear | 2.22e-16 | 2.76e-15 | 0 | 0 | 0 | 0 |
| 1 | relu | 3.89e-16 | 1.86e-15 | 6.94e-17 | 6.73e-16 | 1.33e-15 | 4.7e-13 |
| 1 | tanh | 4.44e-16 | 9.59e-14 | 8.88e-16 | 2.65e-16 | 8.88e-16 | 1.56e-11 |
| 2 | linear | 4.44e-16 | 1.04e-15 | 8.88e-16 | 1.92e-16 | 2.78e-17 | 1.5e-16 |
| 2 | relu | 6.66e-16 | 8.2e-14 | 1.33e-15 | 4.17e-16 | 3.11e-15 | 3.13e-12 |
| 2 | tanh | 6.66e-16 | 8.17e-15 | 8.88e-16 | 7.59e-16 | 8.88e-16 | 1.91e-10 |
| 3 | linear | 1.42e-16 | 8.13e-15 | 4.44e-16 | 2.32e-16 | 1.39e-17 | 1.68e-16 |
| 3 | relu | 6.66e-16 | 7.22e-14 | 3.47e-17 | 1.55e-15 | 1.11e-15 | 7.6e-12 |
| 3 | tanh | 8.88e-16 | 3.36e-14 | 4.44e-16 | 4.91e-16 | 1.11e-15 | 2.34e-11 |
| 6 | linear | 6.66e-16 | 5e-14 | 0 | 0 | 2.22e-16 | 2.44e-16 |
| 6 | relu | 6.94e-16 | 1.54e-13 | 1.33e-15 | 1.82e-15 | 1.33e-15 | 1.49e-12 |
| 6 | tanh | 1.11e-15 | 6.61e-13 | 4.44e-16 | 7.36e-16 | 8.88e-16 | 1.07e-11 |

For clarity, the six-charger tanh gradient maxima are **8.88 × 10⁻¹⁶
absolute** (half-square) and **1.07 × 10⁻¹¹ relative** (fixed signal).
The Step 5.4C chat report conflated them. The recorded table and
original JSON were correct.

### Policy limitation and regression checks

The 36 sampled cases had matching feasible maximizer sets across Python,
single and batched tensor scores. All seeded single selections matched.
There were no exact or flagged near ties in those cases. A separate
controlled tie fixture matched 64 consecutive Python policy draws and
the final random generator state. A one-ULP lower score was flagged and
excluded without consuming a draw.

**Counterexample to universal decision equivalence.** For a one-unit tanh
hidden layer with zero input and bias $10^{-18}$, connect its output to
the first two feasible actions with weights 0 and 1 and zero biases.
The reference formula rounds to zero and gives maximizers {0,1}.
The tensor tanh retains the tiny positive value and gives {1}, reporting
0 as a near tie. The arithmetic meets tolerance while the action
distribution changes from a uniform pair to a singleton. This can also
shift subsequent draws. The implementation keeps the approved exact
policy. The audit must quantify such cases and report disagreements
before using the backend in experiments.

[The tests](../tests/test_torch_network.py) include OptionalBackendTests
for dependency-free execution and TorchNetworkTests for transfer,
precision, gradients, masks, invalid inputs, overflow, tie behavior,
repeated construction and restoration. Run from the repository root.

```sh
PYTHONPATH=src .venv-torch/bin/python -B -m tests.check_torch_network
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv-torch/bin/python -B -m unittest discover -s tests -v
```

The ignored local diagnostic record is
`results/demonstrations/torch_step54c/initial.json`. The original
environment passed 475 of 502 discovered tests with 27 optional skips
(8 environment and 19 network checks). The isolated interpreter passed
502 of 502. Neither run had failures or errors. The tested cases are
bounded deterministic fixtures with one initialization per architecture.
No speedup, learning result or general policy agreement follows.
