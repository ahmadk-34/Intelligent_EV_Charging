# Phase 4 mathematical foundations for tabular control

**Step 4.1 is approved as a provisional experimental representation.**
The first target is the one-point `ChargingStationEnv` used by the six
online baselines. [Step 4.2](#step-42-action-values-and-masked-selection)
is approved for storage and selection.
[Step 4.3](#step-43-masked-q-learning) is approved for Q-learning.
[Step 4.4](#step-44-masked-sarsa) is approved for on-policy SARSA.
[Step 4.5](#step-45-episodic-training-and-frozen-evaluation) is approved
for shared training and frozen evaluation. [Step 4.6](TABULAR_RESULTS.md)
examines training budgets, representation and initialization on validation.

## Academic basis and scope

One-based local PDF pages include the title page. The course requires
a problem definition and a justified method. The following sources inform
the representation. The EV thresholds and interface choices are team proposals.

| Source under the local references directory | PDF pages | Concept used here |
| --- | --- | --- |
| final_project.pdf | 1 | States, actions, rewards, dynamics and objective |
| Lecture 2, Exploration and exploitation | 5, 16, 18 | A bandit has no action-dependent continuation. Greedy choice and random exploration both need a well-defined candidate set. |
| Lecture 3, MDPs and dynamic programming | 6, 8 | Joint next-state and reward law, sufficient state and history independence |
| Lecture 3 | 13, 20 | Finite episodic return and an action value conditional on the first action |
| Lecture 5, Model-free prediction | 9–10 | Table size, observation and agent state as a summary |
| Lecture 6, Model-free control | 6, 14, 23 | State-action table, a sampled next action versus a maximizing next action |
| Lecture 7, Function approximation | 5, 8, 18 | Large state spaces, partitioning observations, shared values and lost Markov information |

### Fixed by Phases 1–3

Use the [approved MDP](MDP_FORMULATION.md#5-formal-decision-process),
[station contract](ENVIRONMENT_INTERFACE.md) and
[online decision boundary](BASELINE_POLICIES.md#public-information).
Development defaults are $H=96$ quarter-hours, $\Delta=0.25$ h,
efficiency $\eta=0.95$, one 11 kW point, 11 kW grid cap and commands
$(0,5.5,11)$ kW. Prices are CU per grid kWh. Shortage is measured in
battery kWh. The configurable defaults are $\lambda=5$ CU per unmet
battery kWh and $\gamma=1$. The tariff and arrival model are synthetic.

For remaining demand $e$, eligible intervals $h=d-t$ including now, and
a valid request $p$, the point reserves $p$ kW. For a vacancy use zero
delivery and shortage. Otherwise

$$
g=\min(p\Delta,e/\eta),\qquad b=\eta g,\qquad
R_{t+1}=-c_tg-\lambda\,\mathbf{1}_{h=1}(e-b).
$$

Observe after admission, charge, assess post-charge shortage once at
departure, then admit into freed slots before the next decision. A target
reached early ends power draw while the vehicle stays parked. Rejected
demand is reported separately. The final interval is chargeable. There is
no next action after the last departures.

Following Lecture 3 pp. 13 and 20, the objective is to maximize expected
$G_0$ with $G_t=\sum_{k=t}^{H-1}\gamma^{k-t}R_{k+1}$ and

$$
Q^\pi(s,j)=\mathbb E_\pi[G_t\mid S_t=s,A_t=j].
$$

Time is part of $s$. At the default discount this minimizes expected bill
plus admitted departure penalties. An action changes future demand, so
a one-step reward ranking omits part of its value (Lecture 2 p. 5).

## Three different notions of state

1. **Operational state** $S_t=(t,c_t,K,v_t)$ for a fixed model. The point
   is vacant or $v_t=(C,x,z,e,h,L)$ gives capacity, current and target SoC,
   remaining demand, eligible intervals and the vehicle/point limit.
   The real-valued model has infinitely many possible demands. Bookkeeping
   such as cumulative cost and vehicle identifiers is unnecessary for control.
2. **Public observation** $O_t$ is the immutable station snapshot, including
   exact slot fields, current price and the current action mask and legal
   tuples. Published settings $I$ include the tariff schedule, action
   catalogue, efficiency, grid cap and interval duration. This is the
   same boundary used by the baselines. The driver keeps the simulator,
   seed, realized future offers, diagnostics and offline optima private.
3. **Agent key** $Z_t=\phi_\theta(O_t;I)$ is a finite, memoryless summary
   (Lecture 5 p. 10). $\theta$ specifies bins. A table entry
   $\widehat Q[Z_t,j]$ shares one estimate across all observations
   in the same cell. Those observations can have different true values.
   The mixture of underlying observations visited in a cell can depend on
   the policy and scenario distribution.

For a fixed tariff and independent time-conditioned input batches, the
modeled process satisfies the controlled Markov property (Lecture 3 pp. 6, 8).
For any history $\mathcal H_t$ ending at the current physical state,

$$
\Pr(S_{t+1}\in B,R_{t+1}\in D\mid\mathcal H_t,A_t=j)
=\Pr(S_{t+1}\in B,R_{t+1}\in D\mid S_t,A_t=j).
$$

The clock selects the arrival law and tariff. The occupied slot determines
delivery, departure and vacancy. This argument concerns the stochastic
model. A hidden pre-sampled trace makes a replay deterministic given
commands. It does not license passing that trace to the agent. Hidden
correlations across the day would require reconsidering sufficiency.

A sufficient condition for exact aggregation is that every pair of
underlying states sharing a key has the same legal IDs and the same
joint law of reward and **next key** for every such ID. The proposed
partition fails this test. Even when a mask preserves feasibility, a
bin can hide the size of a departure penalty or a change of deadline
bin. See the examples below and Lecture 7 pp. 8, 18. No exact Markov
or tabular convergence guarantee is assumed.

## Proposed partition

Use a fixed table per public setting and bin specification. For strictly
increasing positive edges $u_1,\ldots,u_m$ define the zero-based index

$$
B_u(x)=\sum_{k=1}^m\mathbf{1}\{x>u_k\}.
$$

An edge belongs to the lower bin. For positive quantities these are
$(0,u_1],(u_1,u_2],\ldots,(u_m,\infty)$. Price zero belongs to bin zero.
An empty edge tuple gives one bin. Overflow stays in the last bin.
Use the observed numbers directly, without pre-rounding.

The ordered fields are $(T,P,U,D,E,J)$.

| Field | Proposed default | Reason and limitation |
| --- | --- | --- |
| $T$ time_bin | $\lfloor t/w\rfloor$, $w=1$ interval | Keeps all 96 decision times, time-to-horizon, arrival patterns and tariff boundaries. Larger blocks pool nearby times but obscure boundary proximity. |
| $P$ price_bin | Edges 0.45 and 0.90 CU/grid kWh | Midpoints between 0.30, 0.60 and 1.20 distinguish the published bands. Redundant at exact time for one fixed schedule. Coarse bins merge prices on other schedules. |
| $U$ urgency | Six mutually exclusive labels below | Separates vacancy, parked completion, unavailable power and the need to charge now. Calculated before binning demand or time. |
| $D$ remaining_bin | Upper edges 1, 2, 4, 8, 16 intervals | Isolates the last two decisions. Longer stays share bins. Remains present for a satisfied occupant because release affects future admissions. |
| $E$ energy_bin | Upper edges 1.30625, 2.6125, 5.225, 10.45, 20.9, 41.8 battery kWh | First edges are one half-power and one full-power interval. Doubling widens the bins for large requests. The overflow bin can hide substantial shortage. |
| $J$ max_id | Largest currently legal permanent ID | Represents actual discrete capability. A 7 kW vehicle can request 5.5 kW but cannot request 11 kW. Raw ratings between levels give no extra command. |

Use the station's remaining battery kWh directly. Capacity and SoC
determine $e=C\max(0,z-x)$ in the model, but recomputing it from the
displayed SoC can change a boundary through rounding. Fixed efficiency,
no taper and target capping make residual kWh sufficient for the
energy calculation. This simplification needs review if chemistry or
SoC affects charging rates. The generator normally supplies an 11 kW
rating. Lower ratings and blocked cases remain valid manual inputs.

The clock alone cannot describe deadline urgency. For positive demand
with $J>0$, set $q=\eta(p_J\Delta)$ battery kWh per full eligible step.
The single vehicle can receive at most $hq$ before departure, or
$(h-1)q$ if idle now. Since a final charge can stop at target, these
ceilings yield the following test in the constant-power model.

| $U$ | Condition | Other fields |
| --- | --- | --- |
| empty | No vehicle | $D=E=$ None, $J=0$ |
| satisfied | Occupied with $e=0$ | $D=B_h(h)$, $E=$ None, $J=0$ |
| blocked | $e>0$, $J=0$ | Keep both bins, avoid division by zero |
| infeasible | $e>hq$ | Keep both bins and $J$. Partial delivery may still be useful. |
| must_charge | $(h-1)q<e\le hq$ | Some energy now is necessary for full service. A particular positive action may still be insufficient. |
| can_wait | $0<e\le(h-1)q$ | Waiting one interval preserves physical attainability under the stated assumptions. It may cost more. |

Here $B_h$ denotes the remaining-interval bin function. Zero demand uses
exact station semantics. The simulator's departure reporting tolerance
does not suppress a positive request. The urgency comparisons use ordinary
floating-point products with strict greater-than tests, with no epsilon.
Rounding near a ceiling can affect a label. Urgency never enables, removes
or mandates a command. These categories coarsen the continuous slack
$h\Delta-e/(\eta p_J)$ used in [LST](BASELINE_POLICIES.md#least-slack-time).
They indicate individual flexibility only. Shared competition would make
individual feasibility insufficient for a multi-point guarantee.

Price and energy edges are absolute. Revisit them for changed public
settings. Do not pool tables across different tariff paths, command
alphabets, step lengths, efficiencies, penalty weights or bin schemes.
The encoder uses current price and time, without directly encoding future
published prices. Two price paths could otherwise require different actions.

## Permanent columns and exact legality

With a strictly increasing catalogue starting at zero, column $j$ always
means the original tuple $(p_j,)$ for this station. The default mapping
is $0\to(0,)$, $1\to(5.5,)$, $2\to(11,)$ kW. For each live decision take

$$
F_t=\{j:m_t[j]=\mathrm{true}\}.
$$

Here $m_t$ is the exact Boolean mask from the station. The public
feasible tuples must equal the masked catalogue in order.
Idle is always in $F_t$ while live. Validate against the current snapshot
even after a key lookup. Never renumber surviving columns or infer
permission from a coarse bin. At $t=H$ the key is None, $F_H$ is empty,
and the continuation value is zero. This terminal sentinel cannot collide
with an idle-only live state.

The Step 4.2 policy restricts both random draws and greedy comparisons
to $F_t$ (Lecture 2 pp. 16, 18 and Lecture 6 p. 6). The Step 4.3
maximum and Step 4.4 sampled next action must respect $F_{t+1}$ at
a live boundary (Lecture 6 pp. 14, 23). There is no maximum over an
empty set at termination.

## Cardinality and memory estimates

Let $B=7$ positive energy bins, $D_b=6$ deadline bins and $L=3$
command levels including idle. A loose per-point count is

$$
M=1+D_b+B D_b[1+3(L-1)]=301.
$$

The terms count a vacancy, satisfied stays, and positive requests. For
each energy/deadline pair allow one blocked case or three urgency labels
at each positive maximum level. This overcounts incompatible combinations.
For example a positive request with one interval left cannot wait. At
the default generator rating and cap only the highest positive level
occurs on active slots, tightening the single-point count to
$1+6+7\cdot6\cdot3=133$ per clock value before feasibility pruning.

Let $C$ count distinct (time bin, price bin) pairs in the published day.
The estimates below assume **one deterministic tariff schedule and exact
interval time**. Each step determines one price bin, hence $C=96$ even
with three bands. For a single path with $B_p$ price bins,
$C\le\min(H,\lceil H/w\rceil B_p)$. Hourly blocks ($w=4$) give 24
pairs for aligned bands, but a tariff change inside a block can create
multiple pairs there, up to 72 pairs across the day with three bins.

Across variable paths the union could reach $\lceil H/w\rceil B_p$,
or 288 pairs at exact time, tripling the single-point bound to 86,688
rows and 260,064 cells. This hypothetical union still hides differences
in future prices. We keep separate tables per published schedule.
Their combined storage depends on the number of schedules. A hidden
tariff process would also require revisiting the observation model.

For a hypothetical ordered product of $N$ such slot keys, the nonterminal
row bound is $C M^N$. Add one terminal symbol to count key values.
A rectangular table would have $C M^N L^N$ cells including masked
columns. These are **analytical upper bounds**, independent of how many
states are visited. Only the one-point encoder is implemented.

| Points | Grid kW | Permanent columns | Most feasible at once | Live row bound | Dense cells | Float64 payload |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11 | 3 | 3 | 28,896 | 86,688 | 0.661 MiB |
| 2 | 11 | 9 | 6 | 8,697,696 | 78,279,264 | 597.22 MiB |
| 3 | 16.5 | 27 | 17 | 2,618,006,496 | 70,686,175,392 | 526.65 GiB |
| 6 | 33 | 729 | 435 | 71,395,395,969,772,896 | 52,047,243,661,964,441,184 | 361.15 EiB |

The feasible maxima count level vectors with index sum at most $K/5.5$
when every vehicle accepts 11 kW. Permanent columns include vectors
masked even in that case. Multiply cells by eight bytes and divide by
$2^{20},2^{30},2^{60}$ for MiB, GiB, EiB respectively. Packed float32
would halve the payload. Python dicts, keys, objects, visit counters and
other metadata are excluded. No memory usage was measured. A sparse
table can defer allocation until a write but cannot supply evidence
for unvisited actions (Lecture 5 p. 9 and Lecture 7 pp. 5, 18).

### Candidate resolutions for later validation

- Coarser alternative with $w=4$, energy edges 2.6125, 10.45, 20.9 kWh
  and deadline edges 1, 4, 16 steps. The default tariff changes on hour
  boundaries, so $C=24$. There are at most $24(1+4+4\cdot4\cdot7)=2,808$
  live keys or 0.064 MiB for one point. It merges adjacent decisions near
  price changes and sacrifices small top-up resolution.
- Exact deadlines with edges 1 through 95 and otherwise proposed defaults
  give 460,896 live keys or 10.55 MiB. This preserves release timing but
  splits visits and counts impossible late-day windows. Exact time alone
  does not resolve energy aliasing.
- A zero-price band or separate price IDs for every distinct published
  price can preserve tariff differences. With the default fixed schedule
  and exact time, the price index can also be omitted without losing
  information. It is explicit here so coarser clocks still distinguish
  tariff transitions.

More resolution increases storage and the observations needed per cell.
A mask scan is linear in catalogue size and each bin lookup is logarithmic
in the number of edges. For one point both are small. Extension to
$N$ points already requires scanning up to $L^N$ mask entries before
accounting for per-slot operations. Later validation should compare
visitation, within-key reward and transition variation, service, cost
and memory under equal budgets before fixing a partition. Keep held-out
days separate. No resolution was selected by inspecting final outcomes.

## Worked transformations and aliasing

Use the default settings, with price in CU/grid kWh. Tuples follow
$(T,P,U,D,E,J)$, and IDs are permanent.

| Observation | Calculation | Key | Legal IDs |
| --- | --- | --- | --- |
| Step 0, vacant, price 0.30 | No demand or deadline | (0, 0, empty, None, None, 0) | 0 |
| Step 24, parked at target, price 0.60, 3 intervals left | $2<3\le4$ | (24, 1, satisfied, 2, None, 0) | 0 |
| Step 68, price 1.20, 40 kWh battery, SoC 0.375 to 0.50, 2 intervals, 11 kW | $e=5$, $q=2.6125$, $q<5\le2q$ | (68, 2, must_charge, 1, 2, 2) | 0, 1, 2 |
| Same demand and window, 7 kW rating | $q=1.30625$, $2q<5$ | (68, 2, infeasible, 1, 2, 1) | 0, 1 |
| Same demand and window, 4 kW rating | No positive configured level fits | (68, 2, blocked, 1, 2, 0) | 0 |
| Step 68, 5 kWh, 3 intervals, 11 kW | $5\le2q$ | (68, 2, can_wait, 2, 2, 2) | 0, 1, 2 |
| Boundary 96 after departures | No decision | None | none |

**Reward alias.** At step 95 with one interval and an 11 kW rating,
both 0.5 and 1.0 battery kWh map to (95, 0, must_charge, 0, 0, 2).
Idle yields respectively $-5(0.5)=-2.5$ and $-5(1)=-5$ CU. Both
episodes terminate. No single exact idle reward describes this cell.

**Transition alias.** At step 0 with 1 kWh and 11 kW, both three and
four remaining steps map to (0, 0, can_wait, 2, 0, 2). After idle their
remaining counts are two and three, in bins 1 and 2. The next keys
differ even with identical prices and no arrivals. These examples
are analytical checks on constructed sessions, not performance evidence.

## Implementation and verification

The [agents package](../src/ev_charging/agents/__init__.py) isolates
agent-side representations. [tabular.py](../src/ev_charging/agents/tabular.py)
depends on station record types and the standard library. Use the indexed
station with one slot. The scalar compatibility wrapper does not publish
the permanent catalogue and Boolean mask used here.

- `TabularEncoder(public_info, ...)` is frozen. Its keyword settings
  `time_bin_steps`, `price_edges`, `remaining_edges` and `energy_edges_kwh`
  implement the proposed partition. Edges are tuples. `__post_init__`
  checks the partition, published prices, physical constants and ordered
  singleton commands starting at idle. `_nonnegative` rejects booleans,
  negative and non-finite numbers. `_check_edges` enforces strictly
  increasing thresholds and integral step edges.
- `feasible_ids(observation)` reads the actual mask and verifies agreement
  with the feasible tuple list, clock, price, grid and one-point limits.
  `_check_vehicle` validates deadlines and physical field ranges. A stale
  list and mask that contradict observed limits raise `ValueError`.
  The station remains responsible for executing and validating commands.
- `encode(observation)` returns an immutable, hashable `TabularState`
  with the six named fields above, or `None` at termination. `Urgency`
  names the allowed labels. The local `gain` is the maximum battery
  increment before target capping. Hashable keys support dictionary
  lookup. Persist the fields and partition settings if needed later,
  since Python's numeric hash can differ between processes.
- `action(observation, index)` and `action_id(observation, action)`
  convert between the current legal IDs and their singleton tuples.
  Both reject masked commands and all terminal commands. Use a fresh
  observation at every decision. A snapshot cannot tell whether a
  caller retained it after the station advanced.

The following check reads only public inputs after constructing a station.

```python
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

cfg = SimulationConfig.for_station(1)
env = ChargingStationEnv(cfg, [], generate_prices(cfg))
encoder = TabularEncoder(env.public_info)
observation = env.observation
assert encoder.encode(observation).urgency == "empty"
assert encoder.feasible_ids(observation) == (0,)
assert encoder.action(observation, 0) == (0.0,)
assert encoder.action_id(observation, (0.0,)) == 0
```

In [test_tabular.py](../tests/test_tabular.py), `station` constructs small
fixtures using a power-of-two battery capacity so a requested edge survives
conversion through SoC. `key` encodes a live fixture. `PartitionTests`
checks edge and urgency calculations, lifecycle, hidden information and
both aliasing examples. `ActionTests` checks stable IDs, blocked levels,
terminal behavior and a full seed-42 development day. `ValidationTests`
checks rejection of malformed configuration and public snapshots.

Run from the repository root with the existing development environment.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_tabular.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

### Step 4.1 verification record

The starting suite passed 199 tests. All 221 tests passed after adding
22 representation tests. The size estimates above were checked by
recomputing the products and enumerating the configured action tuples,
without allocating a table.

A separate integration check asked whether every encoded action set
matches the simulator throughout a day. We expected zero discrepancies.
Using the existing one-point development seeds 100–119 at arrival
multipliers 0.5, 1 and 3, reset a private Python Random(7) per episode.
At each live observation, compare the returned IDs with the station's
indices of its feasible tuples, check conversion or rejection for all
three columns, then advance with a uniform choice from legal IDs.
Check the terminal sentinel and empty action set after each day.
All 17,280 column checks across 5,760 live boundaries and all 60
terminal checks passed. This covers sampled development trajectories
only. Custom fixtures separately exercise blocked and reduced-power
cases. These checks provide no evidence about learning performance.

## Step 4.2 Action values and masked selection

### Return, value and estimation

Lecture 3 pp. 13, 20–21 defines return, policy values and optimal values.
For the physical state including time, the first decision distinguishes
the two conditional expectations. With $F(s)$ the legal IDs,

$$
\begin{aligned}
G_t &= R_{t+1}+\gamma G_{t+1},\quad G_H=0,\\
Q^\pi(s,j) &= \mathbb E[R_{t+1}+\gamma V^\pi(S_{t+1})
                    \mid S_t=s,A_t=j],\\
V^\pi(s) &= \mathbb E_\pi[G_t\mid S_t=s]
          =\sum_{j\in F(s)}\pi(j\mid s)Q^\pi(s,j).
\end{aligned}
$$

$Q^\pi$ fixes the first action and follows $\pi$ thereafter. $V^\pi$
also averages over the first choice. Both integrate over future scenario
uncertainty. $V^\pi$ is zero at the terminal boundary. $Q^*(s,j)$
optimizes the continuation over policies. The stored estimate
$\widehat Q[z,j]$ has no automatic claim to equal either action value.
A row lets a model-free policy compare actions directly. Using state
values alone for one-step lookahead would require the reward and
transition model or estimates of it (Lecture 6 p. 6).

**Final interval example.** Suppose $e=0.95$ battery kWh, the price is
0.30 CU/grid kWh and a 7 kW vehicle can use only IDs 0 and 1. The
largest legal command is 5.5 kW, so $q=0.95(5.5)(0.25)=1.30625$ kWh.
The encoder reads that command from the mask for urgency. With $h=1$
the key says must_charge. Idle is still legal and yields $-5(0.95)=-4.75$
CU. Charging stops after $0.95/0.95=1$ grid kWh and yields $-0.30$ CU.
These rewards are also the two exact action values because the day ends.
A policy with probabilities 0.1 and 0.9 has state value
$0.1(-4.75)+0.9(-0.30)=-0.745$ CU.

**A tabular estimate.** Lecture 2 p. 12 averages bandit rewards.
For a sequential problem, an illustrative fixed-policy estimate from
$n>0$ sampled returns for a cell would be
$\widehat Q[z,j]=n^{-1}\sum_{i=1}^n G^{(i)}$.
One occurrence each of the two final idle cases in the reward alias
above gives $(-2.5-5)/2=-3.75$ CU. The average describes that sample
mixture and misses each individual value. Step 4.2 only stores supplied
numbers. Step 4.3 supplies the first one-step update separately.

### Sparse storage and the initial estimate

A packed dense array reserves a cell per possible row and permanent
column (Lecture 5 p. 9 discusses lookup-table scale). For $r$ explicitly
written rows and $p$ distinct written pairs, nested dictionaries use
$O(r+p)$ space with expected constant-time lookup by key and ID.
Python objects add overhead and a densely populated dictionary can cost
more than a packed array. The one-point dense payload above is small.
Sparse storage lets us inspect explicit writes without constructing a
dense numbering for unreachable combinations. Counts measure storage,
not visits. Missing pairs return the configured finite $Q_0$ without
inserting anything. Writing $Q_0$ explicitly still counts as a pair.

**Why zero?** Nonnegative prices, grid consumption, shortage and penalty
imply $R_{t+1}\le0$. With nonnegative discount, $G_t\le0$ and therefore
$Q^\pi(s,j)\le0$. Our default $Q_0=0$ is optimistic wherever the true
value is negative, and exact for a zero return. If the only stored legal
value is $-2$ for idle and a second action is unseen, greedy selection
prefers the unseen zero. This creates no guarantee of coverage. Positive
incentives or negative prices would require revisiting the argument.

### Exploration, exploitation and ties

Lecture 2 pp. 6, 16, 18–19 motivates the trade-off. Exploitation uses
the highest current estimates. Exploration can reveal underestimated
choices during future learning but can sacrifice immediate performance.
Lecture 6 p. 7 includes the greedy action in uniform exploration.
We extend the unique-best calculation to the exact current mask and
uniform ties, so the catalogue order never confers priority.

At a live observation $o$, compute $z=\phi_\theta(o;I)$, $F=F_t$,
$m=\max_{j\in F}\widehat Q[z,j]$ and
$B=\{j\in F:\widehat Q[z,j]=m\}$. Use exact equality of finite
stored values. A tolerance would silently admit slightly worse estimates.
For $0\le\epsilon\le1$ our policy has the following probabilities.

$$
\pi_\epsilon(j\mid o)=
\frac{\epsilon}{|F|}\mathbf{1}\{j\in F\}
+\frac{1-\epsilon}{|B|}\mathbf{1}\{j\in B\}.
$$

Summing gives $\epsilon+(1-\epsilon)=1$. Each maximizing action
receives both terms. The total probability of choosing any strictly
submaximal action is $\epsilon(1-|B|/|F|)$. These are ideal sampling
probabilities. The implementation uses a seeded pseudorandom stream.

| Illustrative row in ID order | Legal IDs | Epsilon | Probabilities for IDs 0, 1, 2 |
| --- | --- | ---: | --- |
| $(-4,-1,-1)$ | 0, 1, 2 | 0 | 0, 0.5, 0.5 |
| $(-4,-1,-1)$ | 0, 1, 2 | 0.3 | 0.10, 0.45, 0.45 |
| $(-4,-1,-1)$ | 0, 1, 2 | 1 | 1/3, 1/3, 1/3 |
| $(-4,-1,10^{100})$ | 0, 1 | 0.2 | 0.10, 0.90, 0 |
| $(0,0,0)$ | 0, 1, 2 | any | 1/3, 1/3, 1/3 |
| $(0,1,2)$ | 0 | any | 1, 0, 0 |

For the second row, every legal ID gets $0.3/3=0.10$ and each tied
best ID gets another $0.7/2=0.35$. In the fourth row the masked
value is a deliberate robustness check. It contributes to neither
denominator. At termination $F$ is empty and the policy is undefined.
Use zero continuation directly, without requesting a maximum or action.

### Limits of the theory

Lecture 6 p. 8 gives an improvement result for an epsilon-soft policy
using its true action values. Page 10 discusses infinite exploration
and greediness in the limit for Monte Carlo control. Page 23 requires
repeated coverage and step-size conditions for tabular Q-learning.
A fixed positive epsilon can keep selecting suboptimal actions and
zero epsilon can strand untried pairs. Neither setting ensures visits
to all relevant states. More fundamentally, the reward and transition
aliases above violate exact aggregation (Lecture 7 pp. 8, 18).
The conditional mixture within a bin can change with policy. Even
unlimited storage for these keys would leave this approximation.
There is no unconditional improvement or convergence claim. The
choice of exploration schedule, training seeds, validation procedure
and final partition all remain open.

### Step 4.2 interfaces and reproducibility

[action_values.py](../src/ev_charging/agents/action_values.py) uses only
standard Python and the Step 4.1 interface. It imports public station
record types. The driver retains sole access to the station, arrival
generator, hidden seeds, diagnostics and any offline solutions.

- `SparseQTable(encoder, initial_value=0.0)` binds a read-only
  `encoder` property and a missing-value fallback. `_rows` maps live
  keys to dictionaries of permanent ID and finite estimate. `_finite`
  converts built-in integers and floats to finite floats, rejecting
  booleans, overflow, infinities and NaN for values and epsilon.
- `get(state, action_id)` reads and `set(state, action_id, value)`
  assigns or replaces a raw column. `_check_pair` requires a
  `TabularState` and an integer catalogue ID. Use keys produced by
  this encoder. A raw key carries no proof of which encoder produced it.
  Raw access permits inspection of a masked column and grants no
  permission to execute it. Validation precedes insertion.
- `state_count` counts stored rows in constant time. `pair_count` sums
  their lengths in time proportional to the stored row count.
- `feasible_values(observation)` encodes the snapshot, validating the
  current mask, and returns a detached dictionary in catalogue order.
  `max_value(observation)` gives its largest value. Both
  `maximizers(observation)` and the policy use `_maximizers` to return
  all exact best IDs from a legal row. The scan is linear in catalogue
  size in addition to encoding. Terminal reads and invalid inputs
  raise `ValueError`.
- `EpsilonGreedyPolicy(table, epsilon=..., seed=...)` implements the
  [online policy contract](../src/ev_charging/policies/base.py).
  `select_action(observation, public_info)` checks the published settings
  against the table and returns a legal ID. A sole legal command consumes
  no randomness. Otherwise the private `_rng` draws once for the branch
  (explore if the draw is below epsilon), then calls uniform `choice`
  on the corresponding tuple. This applies even at epsilon zero or one.
  `reset()` rewinds only that stream to the explicit integer `_seed`.
  Call it before a replay. For future independent trials, supply
  independent policy seeds and record them separately from scenario
  seeds. Reusing a seed repeats a stream.

This runnable check uses an empty station and demonstrates a non-allocating
selection. The policy seed and epsilon are illustrative test inputs.

```python
from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

config = SimulationConfig.for_station(1)
env = ChargingStationEnv(config, [], generate_prices(config))
table = SparseQTable(TabularEncoder(env.public_info))
policy = EpsilonGreedyPolicy(table, epsilon=0.3, seed=7)
assert policy.select_action(env.observation, env.public_info) == 0
assert (table.state_count, table.pair_count) == (0, 0)
```

### Step 4.2 verification record

[test_action_values.py](../tests/test_action_values.py) checks whether
selection always respects the live mask and preserves stored estimates.
We expected exact agreement with hand calculations and seeded replay.

- `station` constructs a 0.95 kWh request. `INVALID_NUMBERS` lists
  invalid numeric inputs. `SparseTableTests.setUp` supplies a fresh
  table and key. Tests cover unseen reads, overwrites, detached views,
  default counts, optimism, negative ties, adjacent floats, changed
  catalogues and rejected inputs without partial writes.
- `PolicyTests.setUp` supplies the tied row above. Tests inspect the
  exact tuple passed to uniform choice on either side of the branch
  threshold and at both endpoints. They check seed replay, global
  stream isolation, invalid settings, a masked extreme value, singleton
  decisions and inconsistent masks. No frequency tolerance is needed.
- `IntegrationTests` compares two policy streams against independent
  seeded references while switching scenario seeds. It checks the
  final-interval rewards above, terminal rejection and mask changes
  through completion and departure. It also records and replays a
  96-interval development day (scenario 42, policy 7, epsilon 0.3).
  Both recordings matched, every command was legal, all five recorder
  checks passed and no table entries were created.

Run from the repository root with CPython 3.12.13.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_action_values.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

The 221 starting tests passed. All 238 passed after adding 17 tests.
These are correctness checks on constructed cases and a development
trajectory. The all-zero table ties every feasible action on the replay
day. This check cannot establish a learning or scheduling advantage.

## Step 4.3 Masked Q-learning

### Lecture basis and derivation

These are one-based local PDF pages including the title page.

| Course source | Pages | Theory used |
| --- | --- | --- |
| Lecture 3, MDPs and dynamic programming | 13–14, 27–28 | Episodic return, discounting, Bellman expectation and optimality |
| Lecture 5, Model-free prediction | 21–22, 24 | Sampled backups, temporal-difference error and bootstrapping |
| Lecture 6, Model-free control | 20–23 | Action-value iteration, behavior and target policies, Q-learning and step-size conditions |
| Lecture 6 | 29 | Possible upward bias from maximizing noisy estimates |
| Lecture 7, Function approximation | 8, 18, 36, 38 | Aggregation, loss of Markov information and limits of convergence results |

**Physical model.** Let $F(s)$ be the station's legal commands at a
live state, with the clock included. The Bellman expectation equation
averages the continuation under a specified policy. Maximizing that
continuation at each next state gives the finite-horizon optimality
equations (Lecture 3 pp. 27–28). At the boundary set $V_H^*=0$.

$$
\begin{aligned}
Q_t^*(s,a)&=\mathbb E[R_{t+1}+\gamma V_{t+1}^*(S_{t+1})
                         \mid S_t=s,A_t=a],\\
V_t^*(s)&=\max_{a\in F(s)}Q_t^*(s,a).
\end{aligned}
$$

For a live successor substitute
$V_{t+1}^*(s')=\max_{j\in F(s')}Q_{t+1}^*(s',j)$ **inside**
the expectation. This permits conditioning the decision on the next
observed state. At termination the boundary value applies directly.

**Discount and horizon.** The [approved objective](MDP_FORMULATION.md#10-objective-values-and-terminal-handling)
has $H=96$ default intervals. With $\gamma=1$, $G_0$ is the finite
sum of all interval rewards. Each CU of cost or departure penalty
has equal weight throughout the day, including the last interval.
Finite backward induction ends at the known boundary. This argument
needs no infinite discounted sum or strict contraction at $\gamma=1$.
A smaller per-interval discount changes the objective by downweighting
later costs and shortages. At zero only the immediate reward contributes.

**Sampled control.** Write $z=\phi(o)$ and let $Q$ denote the current
table of estimates. On the observed transition $(o,a,r,o',d)$ use
the pre-update table throughout. Here $d$ is the true episode-end flag.
With the exact successor mask $F(o')$, the one-step target is

$$
Y=\begin{cases}
r & d=\mathrm{true},\\
r+\gamma\max_{j\in F(o')}Q[\phi(o'),j] & d=\mathrm{false}.
\end{cases}
$$

$$
q_{\mathrm{old}}=Q[z,a],\qquad
\delta=Y-q_{\mathrm{old}},\qquad
Q_{\mathrm{new}}[z,a]=q_{\mathrm{old}}+\alpha\delta.
$$

A positive TD error raises the estimate, a negative one lowers it.
This is a sampled Bellman optimality backup (Lectures 5 pp. 21–22, 24
and 6 pp. 20, 23). It is model-free because it uses the observed reward
and successor without a transition probability model. A live target
bootstraps from estimated continuation values. The terminal target
contains the final metered reward alone. A vehicle leaving earlier
does not terminate the station day. The station already charges the
shortage penalty once, including on the final transition.

**Off-policy distinction.** The Step 4.2 behavior policy $\mu$ draws
the executed action using masked epsilon-greedy selection. The target
policy $\pi$ assigns all mass to legal greedy maximizers under the
current table. Every mixture over tied maxima has the same expected
value. Consequently the update consumes no random draw and needs no
sample of the next behavior action. For example, with legal successor
estimates $(-3,-1.5)$ we use $-1.5$ even if exploration subsequently
chooses idle worth $-3$. The maximum uses the successor's own mask,
even when a new arrival has changed the power limit. Off-policy
learning still needs adequate coverage (Lecture 6 pp. 21–23).

**Step 4.3 implementation choices.** Require an explicit finite
$0<\alpha\le1$. The equivalent weighted average
$(1-\alpha)q_{\mathrm{old}}+\alpha Y$ blends previous information
and the sample. At one use the target directly to avoid cancellation.
Smaller rates retain more history. Evaluation omits updates entirely.
Take $\gamma\in[0,1]$ from the driver's simulation configuration as a
scalar. Validate both snapshots, consecutive physical times, the
executed ID, termination and all numerical results before the single
write. Read the old maximum first even if coarse time bins cause
$\phi(o)=\phi(o')$. Model-free validation checks the public transition
contract. Only the simulator can certify the actual event history and
reward. External interruption requires separate truncation handling.

### Worked updates

Use $\alpha=0.2$ and $\gamma=1$ for these arithmetic checks.

| Case | Previous | Reward | Feasible continuation | Target | TD error | New estimate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. Live | −4 | −1.65 | −1.5 | −3.15 | +0.85 | −3.83 |
| B. Terminal | −1 | −0.30 | No lookup | −0.30 | +0.70 | −0.86 |
| C. Masked high value | −4 | −1.65 | −1.5 | −3.15 | +0.85 | −3.83 |
| D. Unseen legal ID | −4 | −1.65 | 0 | −1.65 | +2.35 | −3.53 |

- **A.** One 11 kW quarter-hour at 0.60 CU/grid kWh costs 1.65 CU.
  $Y=-1.65-1.5=-3.15$, so $-4+0.2(-3.15+4)=-3.83$.
- **B.** The Step 4.2 final top-up costs 0.30 CU.
  $-1+0.2(-0.30+1)=-0.86$. The empty mask has no maximum.
- **C.** A 7 kW successor with entries $(-3,-1.5,10^{100})$ permits
  only IDs 0 and 1. The third entry has no influence. The arithmetic
  matches A.
- **D.** If only idle has a written value of $-3$ in the successor
  row and another feasible ID is unseen, the default zero dominates.
  $-4+0.2(-1.65+4)=-3.53$. Reading the zero inserts no pair.

### What convergence would require

The classical tabular setting assumes a finite Markov representation,
stationary dynamics including time, bounded rewards and an appropriate
discounted or terminating episodic problem. Lecture 6 p. 23 requires
infinite visits to each relevant feasible state-action pair and, on its
own visit sequence $n$, step sizes satisfying

$$
\sum_n\alpha_n(s,a)=\infty,\qquad
\sum_n\alpha_n(s,a)^2<\infty.
$$

For example $1/n$ satisfies both sums. The fixed positive diagnostic
rate would fail the second condition if continued indefinitely. A finite
run cannot establish infinite coverage. Exploration can miss rare
states, especially if reduced too early. Q-learning need not make the
behavior policy greedy in the limit. No training schedule is selected here.

The physical demand is continuous. The Step 4.1 examples demonstrate
that one key may merge different rewards and successor laws. A table
indexed by such keys approximates the physical problem. The mixture
within a key can vary with the behavior policy. Even exact feasibility
does not restore the missing information. Off-policy bootstrapping with
approximation needs care (Lecture 7 pp. 8, 18, 36, 38), and a maximum
can favor upward estimation noise (Lecture 6 p. 29). These are risks,
without evidence here of divergence, convergence or superior performance.

### Step 4.3 interfaces

[q_learning.py](../src/ev_charging/agents/q_learning.py) separates the
learning operation from the existing selection policy. The frozen
`QLearning` component holds a mutable shared `table` and two explicit
scalar settings. Its `__post_init__` checks their ranges and types
using Step 4.2's numeric validator. The component cannot see the
configuration or check the provenance of a passed discount. The driver
must pass `config.discount_factor` and keep separate tables for
different objectives, station settings and partitions.

`update(observation, action_id, reward, next_observation, terminated)`
accepts the current public snapshot, the executed permanent index and
the first three results of `step_index`. The encoder validates the
current snapshot. The raw read checks the ID, then the live mask
checks legality. The successor must advance exactly one physical step.
The terminal branch checks the sentinel. The other branch delegates
validation and masked maximization to `SparseQTable.max_value`.
A malformed sample raises before any insertion or overwrite.

The result is an immutable `QUpdate`. Its fields `previous_value`,
`target`, `td_error` and `new_value` record the arithmetic above.
Only the current pair is assigned, including when its estimate stays
zero. The updater has no random generator. A policy sharing the table
sees the change on its next decision.

The following example executes one decision. The driver keeps the
diagnostics returned by the station out of the learning interface.

```python
from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.q_learning import QLearning
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

config = SimulationConfig(random_seed=100)
offers = ArrivalModel().generate(config)
env = ChargingStationEnv(config, offers, generate_prices(config))
table = SparseQTable(TabularEncoder(env.public_info))
behavior = EpsilonGreedyPolicy(table, epsilon=0.3, seed=7)
learner = QLearning(table, learning_rate=0.2,
                    discount_factor=config.discount_factor)
before = env.observation
action = behavior.select_action(before, env.public_info)
after, reward, done, _ = env.step_index(action)
update = learner.update(before, action, reward, after, done)
assert table.pair_count == 1
assert table.feasible_values(before)[action] == update.new_value
```

### Step 4.3 verification record

Run from the repository root using CPython 3.12.13 and the standard
library. The standalone diagnostic writes no reports or checkpoints.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_q_learning.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_q_learning.py
```

**Regression.** The starting suite passed 238 tests. All 252 tests
passed with the additional 14 in [test_q_learning.py](../tests/test_q_learning.py).
The `station` fixture admits two successive drivers over two intervals.
`UpdateTests.setUp` records real transitions and `assert_update` checks
all four returned quantities. Individual tests cover A–D, a repeated
negative error, zero and intermediate discounts, unit rate, single
penalties, a shared key, parameter validation, illegal actions, broken
boundaries, numerical overflow and frozen greedy replay. A terminal
test monitors the maximum method and verifies that it is never called.

**Question and expectation.** Does each update agree with an independent
calculation while preserving station accounting, seed replay and frozen
evaluation? We expect zero discrepancies, some changed estimates and
at least one live target with a nonzero continuation.

**Method.** In [check_q_learning.py](../tests/check_q_learning.py),
`station` builds a default one-point development scenario. `audit`
starts with a new zero-initialized table. Keep the default partition,
tariff, arrival model, $\gamma=1$, $\lambda=5$, and diagnostic
`RATE` $\alpha=0.2$ fixed. Construct one behavior policy with
$\epsilon=0.3$ and seed 7 per audit. Never reset it between days.
Use independent scenario generators for each day.

For every update, a separate dictionary named `reference` enumerates
the successor mask using the same approved encoder and computes the
weighted average form. Compare every returned field and the written
value with relative and absolute tolerance $10^{-12}$ for floating-point
roundoff. Check terminal target equality exactly. `verify_day` checks
the length, all selected IDs, grid energy and losses, demand balance,
departures, bill and reward, and the capacity limit. Use a separate
greedy policy with tie seed 23 on `EVALUATION_SEED` 103. Monitor
writes and compare storage counts and all written values before and
afterward. Repeat from a fresh table and compare all interval records,
session results and update records exactly.

**Coverage adjustment.** The initial four-day check on 100, 101, 102,
100 passed its arithmetic and replay checks. Of 384 updates, 61 changed
estimates. Every live continuation was zero, leaving that part of the
calculation unexercised in the diagnostic. We appended four repetitions
of day 100 to revisit the same observations. The final `UPDATE_SEEDS`
are 100, 101, 102, 100, 100, 100, 100, 100. Day 102 has no arrivals and
remains included. The diagnostic now requires a nonzero continuation.

| Final diagnostic check | Observed per run |
| --- | ---: |
| Update days / frozen days | 8 / 1 |
| Verified updates / estimates changed | 768 / 114 |
| Live targets / live targets differing from reward | 760 / 8 |
| Terminal targets equal to reward | 8 of 8 |
| Stored states / stored pairs | 188 / 246 |
| Legal decisions including frozen evaluation | 864 of 864 |
| Recorder checks passed | 45 of 45 |
| Frozen table writes | 0 |

Both runs matched exactly. The repeated day and separate evaluation
day are development fixtures. Repetition deliberately increases key
reuse. These observations cannot estimate generalization, select
hyperparameters or establish a policy ranking.

## Step 4.4 Masked SARSA

### Lecture basis

Page numbers count the title page in the local Lecture 6 PDF,
*Model-free control*. The first column identifies the supporting slides.
The right column describes how we apply them to the one-point station.

| Lecture 6 pages | Course concept | Application here |
| --- | --- | --- |
| 10, 15 | GLIE and tabular SARSA convergence conditions | Separate asymptotic assumptions from a finite diagnostic |
| 12–13 | Online TD control and the five sampled quantities | Update the executed charging pair after one interval |
| 14–15 | Actually selected successor action and its reuse | Sample once before writing, carry that permanent ID forward |
| 16–17 | Windy gridworld and on-policy exploration | Future exploratory choices affect estimated return |
| 20–21, 23 | Sampled action versus maximum, on-policy versus off-policy | Compare the two targets under identical masks and table entries |
| 24–26 | Cliff walking and the distinction between exploring and greedy execution | Keep learning behavior and frozen evaluation separate |

The lecture examples illustrate mechanisms in other environments.
Their outcomes and parameter values supply no EV performance evidence.

### From the Bellman expectation equation to a sampled update

For a policy $\pi$ on the physical MDP, at a live successor the
continuation in the Bellman expectation equation is
$\sum_{j\in F(s')}\pi(j\mid s')Q^\pi(s',j)$ (Lecture 3 p. 27).
Sample the reward and next state from the station, then sample one
action from that same policy. This gives the five quantities in
**state, action, reward, state, action** (Lecture 6 pp. 13–15).
For our approximation they are
$(z_t,a_t,r_{t+1},z_{t+1},a_{t+1})$, with $z_t=\phi(o_t)$.
The two original public observations still determine legality.

Let $Q$ denote the table immediately before the current write. For
a live successor draw $a_{t+1}\sim\pi_\epsilon(\cdot\mid o_{t+1};Q)$
using the exact successor mask and Step 4.2 tie rule. Use

$$
Y_t^{\mathrm{SARSA}}=
\begin{cases}
r_{t+1} & \text{at the true horizon},\\
r_{t+1}+\gamma Q[z_{t+1},a_{t+1}] & \text{otherwise}.
\end{cases}
$$

$$
\delta_t=Y_t^{\mathrm{SARSA}}-Q[z_t,a_t],\qquad
Q_{\mathrm{new}}[z_t,a_t]=Q[z_t,a_t]+\alpha\delta_t.
$$

The signed error moves the old estimate toward a one-step return.
This is model-free control because the sample supplies the transition
and reward. It is on-policy because the behavior policy that chooses
the next command also supplies the continuation in the target. A
vehicle departure may release the point to another vehicle. Only the
end of the day stops bootstrapping. Use the station reward once,
including any shortage already assessed. Use the configured interval
discount, initially $\gamma=1$ for the finite daily objective.

### How exploration enters the target

For fixed live $o'$, table and reward, write $F=F(o')$,
$q_j=Q[\phi(o'),j]$ and $m=\max_{j\in F}q_j$. Every greedy tie
has value $m$. Averaging over just the next policy draw gives

$$
\mathbb E[Y^{\mathrm{SARSA}}\mid o',Q,r]
=r+\gamma\left[(1-\epsilon)m+
\frac{\epsilon}{|F|}\sum_{j\in F}q_j\right].
$$

This expectation explains the effect of exploration. The implementation
uses one sampled value. Q-learning uses $Y^{\mathrm{QL}}=r+\gamma m$
regardless of what behavior does next (Lecture 6 pp. 20–23). Thus
the difference for one common sample is
$\gamma(m-q_{a'})\ge0$ for Q-learning minus SARSA. The difference
vanishes for a maximizing sample, a zero discount or a terminal step.
This local inequality does not order two independently learned policies.

For example, with legal estimates $(-3,-1.5)$ and $\epsilon=0.3$,
exploration and exploitation together give probabilities 0.15 and
0.85. The mean sampled continuation is $-1.725$ CU. Q-learning uses
$-1.5$ CU. SARSA may therefore price in the risk of exploratory idle
commands near a deadline. Whether this affects actual charging cost
or service is an open empirical question. Frozen greedy evaluation
uses a different policy from behavior with positive epsilon.

### Decision order and a shared-key counterexample

1. Select the first ID once at the initial live observation.
2. Execute the pending ID. Obtain the next snapshot, reward and flag.
3. If live, select the next feasible ID exactly once with the same
   behavior policy and the table as it currently stands. At termination
   supply no next ID and consume no policy randomness.
4. Compute the target, error and new estimate before writing. At a
   live successor, carry the selected ID into step 2 unchanged.

When two observations share one key, writing first could change the
distribution used to choose the next action. For example, put two
successive one-interval, 11 kW vehicles with 2.6125 kWh demand at
a flat 0.60 CU/grid kWh in one two-step clock bin. Both observations
have the same key. Let the row be $(-2,-1.1,-1)$ and use greedy
behavior. ID 2 is chosen twice before the first write. With reward
$-1.65$, $\gamma=1$ and $\alpha=0.2$, the target is $-2.65$ and the
new ID 2 estimate is $-1.33$. ID 1 now maximizes the row. Executing the
pending ID 2 preserves the sampled transition. Resampling would select
ID 1 and break the correspondence between learning and execution.

### Worked numerical checks

Use the live transition of Step 4.3 case A with old estimate $-4$,
reward $-1.65$, $\alpha=0.2$, $\gamma=1$ and legal successor IDs
0 and 1 worth $-3$ and $-1.5$ respectively. These are constructed
arithmetic checks using separate initial tables for each algorithm.

| Case | Successor | SARSA target | TD error | New SARSA estimate | New Q-learning estimate |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Exploratory | ID 0 | −4.65 | −0.65 | −4.13 | −3.83 |
| B. Greedy | ID 1 | −3.15 | +0.85 | −3.83 | −3.83 |
| C. Final top-up | None | −0.30 | +0.70 | −0.86 | −0.86 |
| D. Masked | ID 2 | Rejected | — | Unchanged | — |

In A, $-4+0.2(-1.65-3+4)=-4.13$. In B the continuation is $-1.5$
so $-4+0.2(-1.65-1.5+4)=-3.83$. In C start instead at $-1$ and
use only the final reward, giving $-1+0.2(-0.30+1)=-0.86$.
In D the second vehicle accepts 7 kW. An 11 kW ID remains illegal
even if its stored value is arbitrarily large.

### Convergence and scope

Lecture 6 pp. 10, 15, 17 assumes **greedy in the limit with infinite
exploration** (GLIE) for classical tabular SARSA control. Each
reachable feasible pair must be visited infinitely often and the
policy must become greedy in the limit. With ties, greedy probability
can be shared among maximizing IDs. On each pair's visit sequence
$n$, require $\sum_n\alpha_n=\infty$ and
$\sum_n\alpha_n^2<\infty$ under the usual finite Markov, bounded
reward and discounted or properly terminating assumptions. The
Q-learning result on p. 23 also needs coverage and appropriate
step sizes, while its greedy target allows exploratory behavior.

A constant positive epsilon can retain suboptimal choices. Reducing
epsilon alone cannot establish coverage. A constant positive learning
rate fails the square-sum condition over infinite visits. A finite
diagnostic cannot establish either limit. Aggregation may hide
different rewards and successor laws (Lecture 7 pp. 8, 18 and the
Step 4.1 examples). Neither on-policy sampling nor exact masks restore
the missing information. No experimental schedule or convergence claim
is approved by these calculations.

### Step 4.4 interfaces

[sarsa.py](../src/ev_charging/agents/sarsa.py) defines the frozen
`SARSA(table, learning_rate=..., discount_factor=...)` component.
`__post_init__` validates a Step 4.2 sparse table, a finite learning
rate in $(0,1]$ and a finite discount in $[0,1]$. The driver supplies
`config.discount_factor` and shares one table between the updater
and behavior policy. It keeps the simulator, scenario generator, seeds,
diagnostics and offline solutions outside the update interface.

`update(observation, action_id, reward, next_observation, terminated,
next_action_id=None)` returns the existing immutable `QUpdate` record.
The encoder validates both snapshots. Physical steps must be consecutive
even when the keys coincide. The Boolean termination flag must agree
with the encoder's terminal sentinel. Validate the permanent IDs against
their respective masks. Zero is a legal idle ID. Only `None` denotes
the absence of a successor action, required exactly at termination.
Even at zero discount a live step needs the pending decision for execution.

The `previous_value` and selected `continuation` come from the table
before writing. An unseen pair uses its configured default without
allocation. The `target`, `td_error` and `new_value` must all be finite.
Unit learning rate takes the target directly. Only the executed pair
is written. The updater consumes no randomness. It can check legality,
but the caller must ensure the supplied action really came from the
same behavior policy and gets executed. The following example and the
diagnostic implement this sequence. The illustrated rates and seeds
are verification inputs.

```python
from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.sarsa import SARSA
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

config = SimulationConfig(random_seed=100)
env = ChargingStationEnv(config, ArrivalModel().generate(config),
                         generate_prices(config))
table = SparseQTable(TabularEncoder(env.public_info))
behavior = EpsilonGreedyPolicy(table, epsilon=0.3, seed=7)
learner = SARSA(table, learning_rate=0.2,
                discount_factor=config.discount_factor)
before = env.reset()
action = behavior.select_action(before, env.public_info)
while True:
    after, reward, done, _ = env.step_index(action)
    pending = None if done else behavior.select_action(after, env.public_info)
    update = learner.update(before, action, reward, after, done, pending)
    if done:
        assert update.target == reward
        break
    before, action = after, pending
```

### Step 4.4 verification record

Run from the repository root with CPython 3.12.13 and the standard library.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_sarsa.py' -v
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_sarsa.py
```

**Regression.** All 252 starting tests passed. All 267 passed with
the 15 new [SARSA tests](../tests/test_sarsa.py). `SarsaTests.setUp`
uses the two-driver fixture from Step 4.3. `compare_targets` checks the
formulas on separate tables. Tests cover A–D, immutable results, both
masks, missing and extra IDs, unseen entries, parameter boundaries,
invalid transitions, overflow and single penalties. `SequenceTests`
checks the shared-key counterexample, policy and scenario stream
isolation and frozen replay with station accounting. The shared-key
test observed two policy calls and two simulator executions of ID 2,
including the second execution after the row's ranking changed.

**Question and expectation.** Does each SARSA target use exactly
the command executed next, even under exploration? Expect every
sampled ID and estimate to match an independent calculation, with
nonzero continuation coverage, identical replay and zero writes
during separate evaluation.

**Method.** [check_sarsa.py](../tests/check_sarsa.py) reuses the station
factory and physical checks from the Q-learning diagnostic. Its
`run_day` executes the pending command and records each interval and
`Sample` (the next ID and update record). Only the station resets
between days. `audit` initializes its own zero table, behavior policy
and reference dictionary. Keep the standard one-point station,
quarter-hour tariff, arrival model, encoder and discount of one.
The ordered `UPDATE_SEEDS` are 100, 101, 102, 100, 100, 100, 100, 100.
This includes an empty day and deliberate revisits. Keep `RATE` at
0.2 and `EPSILON` at 0.3. Initialize the policy stream once from
`POLICY_SEED` 7 per complete run.

`reference_choice` replays the branch and tie draws from a second
continuous stream with the same seed. It uses an independent row
of legal estimates before the reference write, including no draw
for a singleton. The audit checks the initial and subsequent IDs
against this sequence, matches pending IDs to subsequent intervals,
and recomputes each target from the selected entry. It checks all four
fields against the weighted-average calculation with absolute and
relative tolerances of $10^{-12}$ for rounding. Written estimates
and terminal rewards are checked exactly. The separate frozen greedy
policy uses seed 23 for ties and `EVALUATION_SEED` 103 for the day.
Check write calls, counts and every previously assigned value.
Repeat from scratch and compare all recordings, pending IDs and
update records exactly.

| Check | Observed in each of two runs |
| --- | ---: |
| Update days / frozen days | 8 / 1 |
| Verified updates / updates changing the estimate | 768 / 126 |
| Pending IDs matching actual next commands | 760 of 760 |
| Nonzero sampled continuations | 21 |
| Terminal rewards used alone | 8 of 8 |
| Stored states / pairs | 188 / 246 |
| Legal decisions including evaluation | 864 of 864 |
| Energy, demand, departure, bill and grid checks | 45 of 45 |
| Frozen writes | 0 |

The two runs matched exactly. Reusing the same development seeds
tests reproducibility and key reuse. The runs do not provide
independent statistical replications or a policy comparison.

## Step 4.5 Episodic training and frozen evaluation

### Theory and proposed choices

One episode is a complete simulated day, indexed by $k=0,\ldots,K-1$.
One transition executes one legal command over an interval $t$ and
returns a reward, a successor observation and the true horizon flag.
A day with no offers still has $H$ decisions. At a day boundary the
station resets. The learned estimates, visit counts and behavior
random stream persist within the run. A new run starts independently.

The following one-based PDF pages include the title slide.

| Local lecture | Pages | Role in the design |
| --- | --- | --- |
| 2, Exploration and exploitation | 18–19 | Uniform random exploration includes greedy choices. Constant exploration can keep incurring costs. |
| 3, MDPs and dynamic programming | 13–14 | Finite episodic sums and discount weights |
| 6, Model-free control | 10, 15, 17 | GLIE, sampled SARSA action reuse and the effect of continued exploration |
| 6 | 20–23, 25–26 | Greedy versus sampled targets, convergence conditions and behavior during learning versus greedy deployment |
| 7, Function approximation | 8, 18 | A finite partition can merge states with different continuation laws |

These slides motivate the methodology. The schedules, seed protocol,
file formats and smoke settings below are project proposals.

### Objective and diagnostics

For actual metered grid energy $g_t$, price $c_t$ and departure
shortage $u_t$ in battery kWh, report both daily returns in CU.

$$
R_k=\sum_{t=0}^{H-1}r_{t+1}
=-\sum_{t=0}^{H-1}(c_tg_t+\lambda u_t),\qquad
G_k=\sum_{t=0}^{H-1}\gamma^t r_{t+1}.
$$

The station assesses admitted departure shortages once. Rejected demand
enters service reporting separately. At the approved $\gamma=1$ the
two returns agree. Discounting below one reduces the weight on late
costs and shortages. At zero only the first reward contributes to $G_k$.
For rewards $(-1,-2)$, $R_k=-3$ and $G_k=-2$ at $\gamma=0.5$.
Report physical outcomes without discounting at every setting.

Each executed pair receives exactly one successful update with the
appropriate Step 4.3 or 4.4 target. Use the signed TD error for learning.
For diagnosis report $H^{-1}\sum_t|\delta_t|$ and $\max_t|\delta_t|$.
A small average may simply reflect many idle intervals. Define
$N_k(z,a)$ as the cumulative count of executed training decisions
through episode $k$. Its sum must be $(k+1)H$. Count distinct pairs
with $N_k>0$ separately from written entries. A zero-change update
still counts. A manual assignment need not be a visit. Unseen entries
retain the initial estimate, optimistically zero for negative returns.

### Schedules

A learning rate controls how much one sample changes an estimate.
A constant $0<\alpha\le1$ is configurable for this pipeline. A future
per-pair schedule such as $1/N(z,a)$ using the count including this
visit would put less weight on later observations. This alternative
has no experimental approval. Changing epsilon controls action
selection, a different operation from changing alpha.

Choose $\epsilon_k$ once before the first selection of episode $k$.
Keep it fixed for every selection that day, including SARSA's pending
commands. Evaluation days do not advance $k$. Let $e_0$ be the start,
$f$ the floor with $0\le f\le e_0\le1$, and $0<\rho<1$ the exponential
retention factor.

- Constant uses $\epsilon_k=e_0$ throughout.
- Linear uses $\epsilon_k=\max(f,e_0-(e_0-f)k/(K-1))$ for $K>1$.
  Return $f$ explicitly at the final index to avoid rounding drift.
- Exponential uses $\epsilon_k=\max(f,e_0\rho^k)$. The last episode
  can remain above the floor. The factor specifies decay per episode.

Every schedule starts at $e_0$, including a one-episode run. For
$K=4,e_0=0.8,f=0.2$, linear gives 0.8, 0.6, 0.4, 0.2 and exponential
with $\rho=0.5$ gives 0.8, 0.4, 0.2, 0.2. Preserve the Step 4.2
distribution over feasible commands and exact ties. The probability
of a nonmaximizing decision can be smaller than epsilon.

### Measuring a policy

Training returns describe a changing exploratory policy. A frozen
evaluation holds estimates fixed and sets epsilon to zero while keeping
uniform greedy ties. Report unseen state visits and unseen executed
pair visits relative to the training counts at that checkpoint. An
unseen command in a familiar row is possible. Count occurrences even
when several decisions map to the same cell. A separate evaluation
stream keeps these queries from changing later behavior decisions.

For paired comparisons use common random numbers for the scenarios.
Generate the same ordered days, tariffs and vehicle offers for each
method, with separate policy randomness. The paired unit is the
scenario, conditional on fixed trained policies. Common input variation
can cancel in paired differences when outcomes are positively correlated.
A repeated seed does not create another independent day. Independent
training replicates are also needed to assess learning variation.

Development exercises software. Training fits estimates. Validation
informs model and parameter selection. Keep final test scenarios sealed
until the protocol and selected policies are fixed. Repeated checkpoint
inspection can itself influence choices. Even a smooth learning curve
is a finite, dependent sample. It proves neither infinite visitation
nor GLIE, diminishing step sizes or a Markov representation. See the
[training protocol](TRAINING.md) for the proposed split and diagnostics.

## Step 4.6 Interpreting coverage and prior shifts

Apply the preceding masked TD equations to two tables with the same
relative preferences and a constant offset $c$ on all live entries.
Both feasible maximization and evaluation of a given SARSA successor
commute with adding $c$. Conditional on identical transitions and
successor choices, the shifted error for a live successor is

$$
\delta' = r+\gamma(V_{\rm next}+c)-(Q+c)
        = \delta + (\gamma-1)c.
$$

Here $V_{\rm next}$ denotes the relevant bootstrap scalar. At $\gamma=1$
the errors agree while that common offset holds. At termination
$\delta' = \delta-c$ because the terminal bootstrap stays zero. After
this update the offset of that pair is $(1-\alpha)c$, so subsequent
preferences can diverge. Finite precision can also change near-ties.
The −25 CU probe can thus leave early choices unchanged. It need not
remove optimism relative to a long negative return.

For each frozen decision let $F$ be the feasible IDs, $U$ those in $F$
with zero training visits, and $K=F\setminus U$. A strict preference
for unseen values requires both sets nonempty and
$Q_0>\max_{a\in K}Q(s,a)$. An entirely unseen row instead ties all IDs.
Count unseen states, chosen pairs and strict preferences per decision.
Count unseen feasible columns as $\sum |U|/\sum |F|$ within each group.
Separate singleton and multiple-ID decisions. The latter require a live
vehicle with positive demand and a feasible charging command. Changes
in earlier actions can change this denominator. Repeated keys with
multiple exact deadlines or positive demand spans demonstrate pooling.
These diagnostics cannot measure the counterfactual cost of aliasing.

For two configurations with the same ordered validation days $d$,
form $D_i=|V|^{-1}\sum_{d\in V}(G_{i,d}^{A}-G_{i,d}^{B})$ per training
block $i$. Use $\bar D\pm t_{0.975,n-1}s_D/\sqrt n$ descriptively.
Averaging equal-length matched batches before subtraction is equivalent.
The [protocol](TABULAR_STUDY.md) specifies the comparison families
and the [results](TABULAR_RESULTS.md) describe selection uncertainty.
