# Online scheduling policies

**All ten Phase 3 steps are approved.** All six online policies passed
final technical verification in the [development benchmark](BASELINE_BENCHMARK.md).
The project owner provided visual acceptance for Phase 3.
The [privileged offline references](OFFLINE_OPTIMIZATION.md) are separate
from these six online policies.

A baseline gives later comparisons a reproducible reference
under the same observations and constraints. The random baseline asks
what happens when feasibility alone determines the candidate set. It
has no learning, price preference, priority rule or service guarantee.

## Contract and lifecycle

The [package](../src/ev_charging/policies/__init__.py) exports
[SchedulingPolicy](../src/ev_charging/policies/base.py) and
[RandomPolicy](../src/ev_charging/policies/random_policy.py) as well as
[Immediate Charging and FCFS](#deterministic-policies) and
[EDF and LST](#deadline-aware-policies), plus
[PriceAwarePolicy](#price-aware-scheduling).
The structural `Protocol` requires two methods. No subclassing is needed.

| Method | Driver contract |
| --- | --- |
| `reset() -> None` | Restore episode-local policy state before replay. A stateless policy may do nothing. |
| `select_action(observation: StationObservation, public_info: PublicStationInfo) -> int` | Return a currently feasible integer index into the permanent joint action space. Never request a decision after termination. |

The driver builds the scenario, constructs a fresh policy or calls
`reset()`, then passes the bound decision method to
[run_episode](../src/ev_charging/recording.py). The recorder resets the
station only. It uses `step_index` and stops at the terminal boundary.
Calling the decision method again without resetting continues the policy
stream. Keep learning updates separate from this interface.

Run with `PYTHONPATH=src` and the project interpreter from the repository root.

```python
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.policies import RandomPolicy, SchedulingPolicy
from ev_charging.recording import run_episode, summarize

config = SimulationConfig.for_station(2)
offers = ArrivalModel().generate(config)
env = ChargingStationEnv(config, offers, generate_prices(config))
policy: SchedulingPolicy = RandomPolicy(seed=7)
day = run_episode(env, policy.select_action)
policy.reset()
assert run_episode(env, policy.select_action) == day
print(summarize(day))
```

## Public information

Every online competitor receives the same two frozen records defined by
the [station contract](ENVIRONMENT_INTERFACE.md). The observation exposes
the current boundary, price, grid limit, ordered slot states, Boolean mask
and feasible tuples. Public settings supply the permanent action catalogue,
physical settings, shortage penalty and full published price schedule.

The driver keeps the environment, configuration, scenario seeds and RNGs,
hidden offers and future vehicle attributes, IDs, diagnostics, final session
records and offline solutions outside the decision method. Never pass an
environment-capturing callback into a policy. This boundary relies on driver
discipline. The existing fields suffice for random selection. Review any
future information requirement when the relevant method is proposed.

## Uniform joint selection

For a live state $s$, let $I(s)$ contain the permanent indices $j$ for
which the Boolean mask is true. Each corresponds to exactly one joint
command in the [MDP](MDP_FORMULATION.md). With $F=|I(s)|$,

$$
\pi(j\mid s)=
\begin{cases}
1/F & j\in I(s),\\
0 & j\notin I(s).
\end{cases}
$$

Idle is always included at a live boundary, so $F \ge 1$. At the true
horizon there is no distribution and no draw. For two eligible chargers,
ID 6 remains (11, 0) kW even when it is the sixth legal choice. Independent
slot draws could violate the shared cap. Uniform joint sampling can induce
unequal marginal probabilities for different power levels on one slot.

- `RandomPolicy(seed: int)` stores the explicit integer as `_seed` and
  constructs a dedicated `random.Random` instance, `_rng`. Booleans and
  non-integers are rejected. `reset()` rewinds this stream. Construct a
  fresh policy for a different seed. Global randomness is untouched.
- Shared `feasible_indices` reads the mask in permanent order. It checks the
  clock, price and grid agreement, mask length and Boolean entries,
  live idle availability and agreement with the ordered feasible tuples.
  These inconsistencies raise `ValueError` before sampling. A terminal
  boundary with a price or available command also raises `ValueError`.
  A valid terminal observation raises `RuntimeError` on attempted selection.
  The station owns physical feasibility and revalidates the command.
- `select_action` calls `_rng.choice` once on the list of feasible IDs.
  Each appears once. Singleton choices consume a draw to maintain seeded
  replay. No tariff, slot, demand, arrival or deadline weights are used.
  [VerificationInputs](../src/ev_charging/demonstrate.py) stores one
  `_policy` and delegates its original callable interface to this method.
- With $N$ chargers and $L$ levels the mask has $M=L^N$ entries.
  Scanning it takes $O(M)$ time and the selected IDs and consistency
  check take $O(F)$ temporary space. Comparing separately constructed
  command tuples can take $O(NF)$ extra time. The station supplies shared
  tuple references. The uniform draw takes expected constant time.

## Deterministic verification

On CPython 3.12.13 all 91 existing tests and 11 new policy tests passed.
See [test commands](../tests/README.md#scheduling-policies). Controlled
checks inspect the complete list sent to uniform choice and the returned
permanent ID. The fully eligible counts follow from counting level digits
0, 1, 2 whose sum is at most the grid cap divided by 5.5 kW.

| Case | Permanent IDs or support | Result |
| --- | --- | --- |
| A. Two empty points | Only 0 | Probability 1 |
| B. Two eligible points, 11 kW cap | 0, 1, 2, 3, 4, 6 | 1/6 each, zero for 5, 7 and 8 |
| C. Six eligible points, 33 kW cap | 435 of 729 | 1/435 each, zero elsewhere |
| D. True terminal boundary | All flags false | Selection rejected, stream unchanged |

Fully eligible one- and three-point checks found 3 of 3 and 17 of 27
choices respectively. The tests also check observations with identical
histories and different hidden arrivals, independent streams, reset and
the original recorder's selection order.

## Fixed-observation diagnostic

Does the sampler respect the Case B support and give comparable frequencies
to its six legal IDs? Under uniform sampling, each has expected count 10,000.
The [diagnostic](../tests/check_random_policy.py) made 60,000 selections
from one unchanged snapshot with independent policy seed 314159, without
stepping the engine or resetting the stream.

| ID | Feasible | Count | Expected | Observed probability | Theory |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Yes | 10,050 | 10,000 | 0.167500 | 1/6 |
| 1 | Yes | 10,017 | 10,000 | 0.166950 | 1/6 |
| 2 | Yes | 10,103 | 10,000 | 0.168383 | 1/6 |
| 3 | Yes | 9,978 | 10,000 | 0.166300 | 1/6 |
| 4 | Yes | 9,853 | 10,000 | 0.164217 | 1/6 |
| 5 | No | 0 | 0 | 0 | 0 |
| 6 | Yes | 9,999 | 10,000 | 0.166650 | 1/6 |
| 7 | No | 0 | 0 | 0 | 0 |
| 8 | No | 0 | 0 | 0 | 0 |

Over positive expected counts only,
$\chi^2=\sum_{j\in I(s)}(O_j-10{,}000)^2/10{,}000=3.5492$
with five degrees of freedom. Zero infeasible IDs were selected. The
largest absolute count deviation was 147. This descriptive check uses
no acceptance threshold and cannot prove exact uniformity.

## Development replay

Does sharing the sampler preserve Phase 2 behavior? Equal ascending ID
order and one draw per step predict identical traces. Each synthetic day
used scenario seed 42, a fresh policy seeded with 7, the default tariff,
96 quarter-hour intervals, 95% efficiency and the approved grid cap.
The stress case triples the arrival intensity. The recorder measures
actual outcomes. The tables round only for display.

Demand, delivery and departure shortage are admitted battery kWh.
Fulfillment divides delivered energy by requested energy in each population.

| Chargers | Offered | Admitted | Rejected | Completed | Demand | Delivered | Shortage | Admitted fulfillment | All-offer fulfillment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0 | 1 | 30.579 | 30.579 | 0.000 | 100.00% | 100.00% |
| 2 | 4 | 4 | 0 | 1 | 152.067 | 95.891 | 56.176 | 63.06% | 63.06% |
| 3 | 4 | 4 | 0 | 1 | 152.067 | 97.198 | 54.870 | 63.92% | 63.92% |
| 6 | 18 | 18 | 0 | 2 | 636.082 | 314.634 | 321.447 | 49.46% | 49.46% |
| 2 (3× stress) | 18 | 9 | 9 | 1 | 272.937 | 125.230 | 147.707 | 45.88% | 19.69% |

The reward uses $\gamma=1$ and $\lambda=5$. Both power columns are daily
maxima. Invalid IDs are checked against the pre-action mask. A rejected
command aborts replay. Capacity checks allow $10^{-12}$ kW roundoff.

| Chargers | Bill (CU) | CU/battery kWh | Reward (CU) | Instantaneous kW | Mean-interval kW | Invalid | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 34.163 | 1.1172 | -34.163 | 11 | 11 | 0 | 0 |
| 2 | 72.113 | 0.7520 | -352.994 | 11 | 11 | 0 | 0 |
| 3 | 69.638 | 0.7165 | -343.988 | 16.5 | 16.5 | 0 | 0 |
| 6 | 206.554 | 0.6565 | -1813.791 | 33 | 33 | 0 | 0 |
| 2 (3× stress) | 83.218 | 0.6645 | -821.751 | 11 | 11 | 0 | 0 |

All 480 decisions and all 26 summary fields per day matched the original
Phase 2 selector run before the adapter change. Temporary regeneration of
the three [saved scenarios](SIMULATION_DEMONSTRATION.md) reproduced their
CSV, summary JSON and HTML files byte for byte. Only Git provenance in
metadata changed. The one-point raw fulfillment fraction exceeds one by
less than $10^{-15}$ due to floating-point accumulation.

The stress case rejected nine offers. Including their demand reduces
fulfillment from 45.88% to 19.69%. The fixed departure and admission rules
make these rejections independent of scheduling. Some
[shortages are physically unavoidable](DECISIONS.md#interpreting-departure-shortages).
Synthetic inputs, clipped deadlines, fixed efficiency and no queue limit
interpretation. Charger count also affects offered demand. One seed pair
and five development days cannot establish comparative performance.
Future comparisons need matched scenarios, service criteria and uncertainty
estimates. The Phase 2 demonstrations remain simulator verification data.

## Deterministic policies

Immediate Charging and FCFS use the [shared helpers](../src/ev_charging/policies/_shared.py)
and the same public inputs as Random. Neither policy learns, seeks cheap
tariffs or optimizes deadlines. Access to the price checks input agreement
only. No simulation transition occurs during selection.

### One-interval prediction and comparisons

`scoring_indices` calls `feasible_indices` and checks remaining time and
demand before scoring. For each feasible command, `battery_gains` predicts
battery kWh in physical slot order. Vacant slots contribute zero. For an
occupied slot with remaining battery demand $e_i$, efficiency $\eta$, grid
power request $a_i$ in kW and interval duration $\Delta$ in hours,

$$b_i(a)=\min(e_i,\eta a_i\Delta).$$

This equals efficiency times the [MDP](MDP_FORMULATION.md) grid delivery
$\min(a_i\Delta,e_i/\eta)$. A 1 kWh top-up at 95% efficiency in a
quarter-hour can finish under either 5.5 or 11 kW. Reserving 11 kW consumes
more headroom while delivering exactly the same battery energy. Unused
headroom after a target is reached stays idle through the boundary.

`best_index` narrows candidates one objective at a time. It compares each
score to that stage's maximum with relative tolerance $10^{-12}$ and zero
absolute tolerance. This covers arithmetic roundoff at ordinary scales,
keeps a tiny positive gain distinct from zero and avoids chaining pairwise
near-ties. Minimization uses negative scores. Remaining ties go to the
smallest permanent ID. This tolerance never relaxes a physical constraint.

### Immediate Charging

[ImmediateChargingPolicy](../src/ev_charging/policies/immediate.py)
has a no-op `reset()`. Its `select_action` maximizes, in order,

1. total useful battery gain $B(a)=\sum_i b_i(a)$,
2. negative squared gains $-\sum_i b_i(a)^2$,
3. negative requested power $-\sum_i a_i$,
4. negative permanent ID.

At fixed total gain, minimizing the sum of squares minimizes variance across
slots. This proposed tie-breaker encourages an even split in this interval.
It supplies no long-run fairness or daily fulfillment guarantee. The policy
has no memory and uses no arrival order.

### First Come, First Served

[FCFSPolicy](../src/ev_charging/policies/fcfs.py) is preemptive at interval
boundaries. It allocates charging power to already admitted vehicles.
It has no waiting queue and cannot change admission or free a charger.

The observation omits arrival timestamps. Start at step zero and call
`select_action` at every live boundary, even when idle is forced.
`reset()` clears `_step` (last observed boundary) and `_stays` (slot-wise
arrival and exclusive departure pairs, or None). `_observe_stays` dates
a newly occupied slot at the current boundary. Fixed occupancy preserves
the old arrival until its known departure. At that boundary a nonempty
slot must contain a new arrival, even if both vehicles look identical.
Remaining steps identify the release boundary only. Priority never uses
remaining time as a proxy for age. Skipped or reversed boundaries raise
`ValueError`. Repeating an unchanged live observation is deterministic.

`select_action` sorts positive-demand occupants by observed arrival, then
slot, matching the station's lowest-free-slot assignment within a batch.
For this order $i_1,\ldots,i_m$, lexicographically maximize

$$ (b_{i_1}(a),\ldots,b_{i_m}(a),-\sum_i a_i,-j). $$

Here $j$ is the permanent ID. A later occupant receives power when doing
so preserves every earlier optimum. Satisfied occupants stay connected.
Both policies return ID 0 on an idle-only live step and reject termination.

### Reference calculations

A 5.5 kW command supplies at most 1.30625 battery kWh and an 11 kW
command 2.6125 kWh at the default efficiency and interval. Two-slot
examples use the 11 kW grid limit. For staggered arrivals the test driver
can hold the first interval idle to construct exact starting demands.

| Case | Immediate ID and kW | FCFS ID and kW | Metered battery kWh (Immediate / FCFS) |
| --- | --- | --- | --- |
| A. One point, 20 kWh | 2 (11) | 2 (11) | 2.6125 / 2.6125 |
| B. Demands 20 and 15, first older | 4 (5.5, 5.5) | 6 (11, 0) | 2.6125 / 2.6125 |
| C. Same demands, second older | 4 (5.5, 5.5) | 2 (0, 11) | 2.6125 / 2.6125 |
| D. Older needs 1, younger 15 | 2 (0, 11) | 4 (5.5, 5.5) | 2.6125 / 2.30625 |
| E. Older satisfied, younger needs 20 | 2 (0, 11) | 2 (0, 11) | 2.6125 / 2.6125 |
| F. One point, vehicle limited to 5.5 kW | 1 (5.5) | 1 (5.5) | 1.30625 / 1.30625 |
| G. Same arrival, first admitted first | 4 (5.5, 5.5) | 6 (11, 0) | 2.6125 / 2.6125 |
| H. Lower slot reused, second older | 4 (5.5, 5.5) | 2 (0, 11) | 2.6125 / 2.6125 |
| I. Empty, then terminal | 0, then error | 0, then error | 0 / 0 while live |

In D the split gives the oldest vehicle 1 kWh and the younger 1.30625.
The 11 kW single command to the younger gives 0.30625 kWh more in total.
In B the split halves the sum of squares relative to one full-power gain.
The [tests](../tests/test_deterministic_policies.py) also enumerate all
commands over 84 demand combinations for one to three points. They use
actual station meters, equivalent pairwise disparity at fixed total and
exact integer gain units for these fixtures. All 102 prior and 19 new
tests passed.

## Paired development replay

This section preserves the approved three-policy results from Steps 3.3
and 3.4. The [extended replay](#five-policy-development-replay) includes
the deadline-aware policies.

How do throughput and arrival priority affect delivery, completion and
cost on the same offers? We expected admission to stay fixed and the
ordering of completion counts and delivered energy to differ in some
contested cases. No ordering of day-level performance was assumed.

The [diagnostic](../tests/check_policy_comparison.py) uses the five
previous development cases and default settings above. `SCENARIO_SEED`
is 42. `POLICY_SEED` is 7 for Random. Each scenario uses one generated
offer stream and tariff, with a reset station and fresh policies.
The recorder verified all 1,440 transitions across 15 days with zero
invalid actions or capacity violations. IDs, assigned slots including
rejections, arrivals, deadlines and original requests matched for every
policy in a case. See [commands](../tests/README.md#immediate-charging-and-fcfs).

### Physical bounds and paired inputs

For admitted vehicle $i$ choose the largest configured discrete level
$p_i^*$ within its vehicle, point and grid limits. With $h_i$ available
intervals and original battery request $E_i$, define

$$ U_{\rm ind}=\sum_{i\,\rm admitted}
\max(0,E_i-\eta p_i^*h_i\Delta). $$

Each summand assumes exclusive access to the full grid. Their sum ignores
shared competition. A positive excess above this lower bound may include
joint infeasibility. Attributing any portion to avoidable scheduling loss
requires further analysis. Rejected demand is separate.

Here and below **2×3** means two chargers at triple arrival intensity.
This table applies to every policy. Energy quantities are battery kWh.

| Points | Offered | Admitted | Rejected | Admitted demand | Rejected demand | Individually infeasible | Lower bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0 | 30.579 | 0.000 | 0 | 0.000 |
| 2 | 4 | 4 | 0 | 152.067 | 0.000 | 0 | 0.000 |
| 3 | 4 | 4 | 0 | 152.067 | 0.000 | 0 | 0.000 |
| 6 | 18 | 18 | 0 | 636.082 | 0.000 | 9 | 120.418 |
| 2×3 | 18 | 9 | 9 | 272.937 | 363.145 | 5 | 58.070 |

### Measured service

Shortage is assessed at departure. Excess subtracts the individual bound.
A means admitted and J means all offers. Energy columns use battery kWh.

| Points | Policy | Complete | Incomplete | Delivered | Shortage | Excess | Fulfilled A | Fulfilled J | Completion A | Completion J |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | Immediate | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | FCFS | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | Random | 1 | 3 | 95.891 | 56.176 | 56.176 | 63.06% | 63.06% | 25.00% | 25.00% |
| 2 | Immediate | 2 | 2 | 142.440 | 9.628 | 9.628 | 93.67% | 93.67% | 50.00% | 50.00% |
| 2 | FCFS | 3 | 1 | 138.774 | 13.294 | 13.294 | 91.26% | 91.26% | 75.00% | 75.00% |
| 3 | Random | 1 | 3 | 97.198 | 54.870 | 54.870 | 63.92% | 63.92% | 25.00% | 25.00% |
| 3 | Immediate | 3 | 1 | 151.815 | 0.253 | 0.253 | 99.83% | 99.83% | 75.00% | 75.00% |
| 3 | FCFS | 3 | 1 | 146.611 | 5.456 | 5.456 | 96.41% | 96.41% | 75.00% | 75.00% |
| 6 | Random | 2 | 16 | 314.634 | 321.447 | 201.029 | 49.46% | 49.46% | 11.11% | 11.11% |
| 6 | Immediate | 9 | 9 | 480.395 | 155.687 | 35.269 | 75.52% | 75.52% | 50.00% | 50.00% |
| 6 | FCFS | 8 | 10 | 460.069 | 176.012 | 55.594 | 72.33% | 72.33% | 44.44% | 44.44% |
| 2×3 | Random | 1 | 8 | 125.230 | 147.707 | 89.637 | 45.88% | 19.69% | 11.11% | 5.56% |
| 2×3 | Immediate | 2 | 7 | 171.484 | 101.453 | 43.383 | 62.83% | 26.96% | 22.22% | 11.11% |
| 2×3 | FCFS | 3 | 6 | 161.079 | 111.857 | 53.788 | 59.02% | 25.32% | 33.33% | 16.67% |

### Energy, bill and reward

Grid energy and loss are kWh. The bill and undiscounted reward are CU.
The last two columns give daily maximum instantaneous and interval-average
power in kW.

| Points | Policy | Grid | Loss | Bill | CU/battery kWh | Reward | Peak | Max mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random | 32.188 | 1.609 | 34.163 | 1.1172 | -34.163 | 11 | 11 |
| 1 | Immediate | 32.188 | 1.609 | 36.976 | 1.2092 | -36.976 | 11 | 11 |
| 1 | FCFS | 32.188 | 1.609 | 36.976 | 1.2092 | -36.976 | 11 | 11 |
| 2 | Random | 100.938 | 5.047 | 72.113 | 0.7520 | -352.994 | 11 | 11 |
| 2 | Immediate | 149.936 | 7.497 | 101.211 | 0.7106 | -149.350 | 11 | 11 |
| 2 | FCFS | 146.077 | 7.304 | 99.720 | 0.7186 | -166.190 | 11 | 11 |
| 3 | Random | 102.313 | 5.116 | 69.638 | 0.7165 | -343.988 | 16.5 | 16.5 |
| 3 | Immediate | 159.805 | 7.990 | 106.307 | 0.7002 | -107.570 | 16.5 | 16.5 |
| 3 | FCFS | 154.327 | 7.716 | 103.845 | 0.7083 | -131.127 | 16.5 | 16.5 |
| 6 | Random | 331.194 | 16.560 | 206.554 | 0.6565 | -1813.791 | 33 | 33 |
| 6 | Immediate | 505.679 | 25.284 | 322.951 | 0.6723 | -1101.386 | 33 | 33 |
| 6 | FCFS | 484.284 | 24.214 | 308.918 | 0.6715 | -1188.980 | 33 | 33 |
| 2×3 | Random | 131.821 | 6.591 | 83.218 | 0.6645 | -821.751 | 11 | 11 |
| 2×3 | Immediate | 180.509 | 9.025 | 114.737 | 0.6691 | -622.001 | 11 | 11 |
| 2×3 | FCFS | 169.557 | 8.478 | 107.781 | 0.6691 | -667.069 | 11 | 11 |

### Differences from Random

Signed differences use unrounded policy minus matched Random values.
The CSV retains differences for every measured outcome.

| Points | Policy | Completed | Battery kWh | Bill CU | Reward CU |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Immediate | 0 | 0.000 | 2.813 | -2.813 |
| 1 | FCFS | 0 | 0.000 | 2.813 | -2.813 |
| 2 | Immediate | 1 | 46.548 | 29.098 | 203.644 |
| 2 | FCFS | 2 | 42.882 | 27.608 | 186.804 |
| 3 | Immediate | 2 | 54.617 | 36.669 | 236.417 |
| 3 | FCFS | 2 | 49.414 | 34.208 | 212.860 |
| 6 | Immediate | 7 | 165.761 | 116.397 | 712.406 |
| 6 | FCFS | 6 | 145.435 | 102.364 | 624.812 |
| 2×3 | Immediate | 1 | 46.254 | 31.519 | 199.750 |
| 2×3 | FCFS | 2 | 35.849 | 24.564 | 154.682 |

At two points with default demand, FCFS completed three sessions and
Immediate completed two, while Immediate delivered 3.666 kWh more. At
one point all three fulfilled demand, but both deterministic bills were
2.813 CU higher. At six points Random spent less while delivering much
less energy. These paired examples cannot establish superiority. One
seed pair provides no between-day uncertainty estimate. The synthetic
profiles, clipping and fixed occupancy limitations still apply.

### Complexity and preliminary timing

For $N$ points, $M$ permanent commands and $F$ feasible commands, scanning
the mask and scoring all feasible commands costs $O(M+NF)$ for Immediate.
Temporary storage is $O(F+N)$. FCFS also sorts up to $N$ occupants, so
time is $O(M+NF+N\log N)$ and temporary storage is $O(NF+N)$ for priority
scores and tracking. Episode memory between calls is $O(N)$ for FCFS and
constant for Immediate. Both use the existing public action catalogue.

CPython 3.12.13 on Apple Silicon, macOS 26.5.2. `timings` takes medians
over five repeats after one warm-up per recorded day. Selection replays
the 96 public snapshots after a policy reset outside timing. Simulator
replay includes reset, indexed transitions and masks. Rendering measures
in-memory HTML generation including report checks. Scenario generation,
recording, summary creation and disk writes are excluded. These local
measurements vary with occupancy and system load.

| Points | Policy | Selection µs/step | Simulator µs/step | HTML ms/day |
| --- | --- | ---: | ---: | ---: |
| 1 | Random | 0.951 | 14.036 | 1.518 |
| 1 | Immediate | 1.826 | 12.285 | 1.250 |
| 1 | FCFS | 2.382 | 11.368 | 1.270 |
| 2 | Random | 0.987 | 15.700 | 1.406 |
| 2 | Immediate | 3.393 | 15.592 | 1.430 |
| 2 | FCFS | 3.782 | 15.842 | 1.418 |
| 3 | Random | 1.527 | 23.064 | 1.477 |
| 3 | Immediate | 4.118 | 23.059 | 1.504 |
| 3 | FCFS | 4.630 | 23.351 | 1.486 |
| 6 | Random | 22.678 | 283.392 | 1.952 |
| 6 | Immediate | 84.366 | 278.812 | 1.971 |
| 6 | FCFS | 66.289 | 269.163 | 1.930 |
| 2×3 | Random | 1.033 | 17.476 | 1.554 |
| 2×3 | Immediate | 4.769 | 17.536 | 1.679 |
| 2×3 | FCFS | 4.786 | 17.548 | 1.615 |

The comparison and timing CSVs and three labeled six-point reports are
local development artifacts under `results/demonstrations/policies_seed42/`.
The optional `policy_name` argument to `export` and `render_report` labels
the HTML and metadata while preserving the original demonstration defaults.

## Deadline-aware policies

### Shared decision rule

[EDFPolicy](../src/ev_charging/policies/edf.py) and
[LSTPolicy](../src/ev_charging/policies/lst.py) implement the same
`SchedulingPolicy` interface. Neither stores episode state. `reset()` is
a no-op. At each live boundary `select_action(observation, public_info)`
validates the snapshot with `scoring_indices` and orders the eligible
slots. Only current public information enters the ranking. The published
price is checked for consistency and has no role in the objective.

The [shared](../src/ev_charging/policies/_shared.py) function
`priority_index` takes the validated feasible IDs and an ordered list of
slot indices. For each ID $j$ and command $a$, `battery_gains` predicts
$b_i(a)=\min(e_i,\eta a_i\Delta)$. For a priority order $i_1,\ldots,i_m$,
`best_index` lexicographically maximizes

$$ (b_{i_1}(a),\ldots,b_{i_m}(a),-\sum_i a_i,-j). $$

This maximizes each useful gain while retaining earlier optima, then
minimizes reserved power and permanent ID. The existing $10^{-12}$
relative score tolerance applies at each numeric stage, with exact ID
ordering. FCFS now calls the same helper after tracking arrivals. The
station alone executes commands. A live idle-only mask returns ID 0.
True termination raises `RuntimeError`. Inconsistent decision fields
raise `ValueError`. Neither method redistributes power mid-interval.

### Earliest Deadline First

EDF sorts positive-demand occupants by $(h_i,i)$, where $h_i=d_i-t$
includes the current interval. An unchargeable occupant's gain is always
zero, so it cannot displace a chargeable one. Ascending slot for equal
deadlines is our deterministic tie-breaker. Classical optimality guarantees
cannot be assumed for simultaneous discrete requests with shared grid
capacity, target capping and potentially infeasible deadlines.

### Least Slack Time

For each positive-demand slot the function `slack_order` obtains
$p_i^*=\max_{a\in\mathcal A(s)}a_i$ from the public feasible catalogue.
This equals the largest configured level within vehicle, charger and grid
limits because every other slot can idle. A 7 kW vehicle thus has a
5.5 kW maximum at the default levels. If no positive level fits, the
vehicle stays in its slot and its service is recorded normally. LST
excludes it from ranking to avoid division by zero.

For $p_i^*>0$, compute hours of charging flexibility at maximum power,

$$ S_i=h_i\Delta-\frac{e_i}{\eta p_i^*}. $$

The first term is available time, the second is minimum continuous charging
time. There is no ceiling to an integer number of intervals. Actual
decisions still select discrete powers at interval boundaries. Recompute
the sorted tuples $(S_i,h_i,i)$ every step, in ascending order. Exact
computed floating-point equality triggers the deadline and slot tie-breaks.
Close unequal values remain ordered. Pairwise tolerance comparisons could
break transitivity. Floating-point roundoff can therefore distinguish
almost equal slack values. The diagnostic classifies negative slack using
the same strict sign test.

Negative slack means that even sustained individual maximum power cannot
meet the remaining request. Keeping negative values in priority order may
concentrate power on sessions that cannot finish, leaving other requests
incomplete. The algorithm has no completion-count objective.

### Deadline reference cases

Defaults are 95% efficiency, 15 minutes, levels 0/5.5/11 kW and a shared
11 kW grid cap. At full power each interval adds up to 2.6125 battery kWh.
For two slots, IDs 6, 2, 4 and 0 mean (11, 0), (0, 11), (5.5, 5.5) and
(0, 0) kW respectively. Each pair below is (battery kWh, remaining steps).

| Case | Inputs or check | EDF ID | LST ID |
| --- | --- | ---: | ---: |
| A | (20, 8) in the first slot only | 6 | 6 |
| B | (5, 3), (5, 6) | 6 | 6 |
| C | (3, 2), (7.5, 3) | 6 | 2 |
| D | (3, 1), (20, 2), both negative | 6 | 2 |
| E | (3, 2), (10.45, 4), second slack zero | 6 | 2 |
| F | (5, 3), (3, 3), second rating 7 kW | 6 | 4 |
| G | (3, 4), (8, 4), identical deadlines | 6 | 2 |
| H | (10.45, 4), (5.225, 2), both zero slack | 2 | 2 |
| H | (5, 3), (5, 3), both keys equal before slot | 6 | 6 |
| I | (1, 1), (15, 8), gains 1 and 1.30625 kWh | 4 | 4 |
| J | (5, 5), (6, 5), LST reverses after charging slot 1 | — | 2 then 6 |
| K | (7, 2) at 5 kW rating alone, 7 kWh unmet at departure | 0 | 0 |
| L | Empty or all satisfied, then true termination | 0 then error | 0 then error |

Case C gives slack of 0.212918660 and 0.032296651 hours respectively.
Each vehicle could finish alone. Rounding both required durations up would
hide the distinction. Case D preserves −0.037081 and −1.413876 hours.
In I a 5.5 kW request completes the urgent vehicle. With that vehicle
alone both methods choose ID 3, avoiding an unnecessary 11 kW reservation.

[Tests and commands](../tests/README.md#edf-lst-and-the-five-policy-comparison)
cover the twelve cases, nearly equal priorities, replay and information
boundaries. Independent enumeration uses 84 demand combinations across
one to three slots, rational slack keys in interval units and actual
meters from all 1,884 attempted joint commands, including rejected ones.
The 121 existing and 20 new tests passed.

## Five-policy development replay

**Question.** On the same synthetic offers, how do deadline and slack
priority affect energy, completion, cost and urgency compared with Random
and Immediate Charging? We expected that prioritizing vehicles with
negative slack could reduce total shortage while leaving more sessions
incomplete. The five cases cannot estimate how often this occurs.

**Controls.** The [comparison diagnostic](../tests/check_policy_comparison.py)
generated each case once with seed 42. It reset the same station and used
fresh policies, with seed 7 for Random. The five cases use the settings
of the preceding replay. All 25 episodes (2,400 transitions) passed the
meter checks with zero invalid commands and zero capacity violations.
Offer IDs, slot assignments including rejection, arrival and departure
boundaries, offered and admitted requests matched across policies.
The previous 1,440 actions and 390 summary values were reproduced exactly.

### Physical limits

For admitted demand $D>0$, the individual lower bound from the
[paired replay](#physical-bounds-and-paired-inputs) implies admitted
fulfillment at most $1-U_{\rm ind}/D$. At zero demand it is undefined.
The bound gives each session independent access to its maximum discrete
power. Shared contention can increase unavoidable shortage. Excess above
the bound cannot be attributed to scheduling alone.

The symbol 2×3 denotes two chargers and triple arrival intensity.
All energy columns in the following tables are kWh.

| Points | Offered | Admitted | Rejected | Admitted demand | Rejected demand | Infeasible | Bound | Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0 | 30.579 | 0.000 | 0 | 0.000 | 100.00% |
| 2 | 4 | 4 | 0 | 152.067 | 0.000 | 0 | 0.000 | 100.00% |
| 3 | 4 | 4 | 0 | 152.067 | 0.000 | 0 | 0.000 | 100.00% |
| 6 | 18 | 18 | 0 | 636.082 | 0.000 | 9 | 120.418 | 81.07% |
| 2×3 | 18 | 9 | 9 | 272.937 | 363.145 | 5 | 58.070 | 78.72% |

### Service across all five policies

A denotes admitted, J all offers. Excess is shortage minus individual
bound. Fulfillment weights each session by requested battery kWh.

| Points | Policy | Complete | Incomplete | Delivered | Shortage | Excess | Fulfilled A | Fulfilled J | Completion A | Completion J |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | Immediate | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | FCFS | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | EDF | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 1 | LST | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | Random | 1 | 3 | 95.891 | 56.176 | 56.176 | 63.06% | 63.06% | 25.00% | 25.00% |
| 2 | Immediate | 2 | 2 | 142.440 | 9.628 | 9.628 | 93.67% | 93.67% | 50.00% | 50.00% |
| 2 | FCFS | 3 | 1 | 138.774 | 13.294 | 13.294 | 91.26% | 91.26% | 75.00% | 75.00% |
| 2 | EDF | 3 | 1 | 151.815 | 0.253 | 0.253 | 99.83% | 99.83% | 75.00% | 75.00% |
| 2 | LST | 3 | 1 | 151.532 | 0.535 | 0.535 | 99.65% | 99.65% | 75.00% | 75.00% |
| 3 | Random | 1 | 3 | 97.198 | 54.870 | 54.870 | 63.92% | 63.92% | 25.00% | 25.00% |
| 3 | Immediate | 3 | 1 | 151.815 | 0.253 | 0.253 | 99.83% | 99.83% | 75.00% | 75.00% |
| 3 | FCFS | 3 | 1 | 146.611 | 5.456 | 5.456 | 96.41% | 96.41% | 75.00% | 75.00% |
| 3 | EDF | 4 | 0 | 152.067 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 3 | LST | 4 | 0 | 152.067 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 6 | Random | 2 | 16 | 314.634 | 321.447 | 201.029 | 49.46% | 49.46% | 11.11% | 11.11% |
| 6 | Immediate | 9 | 9 | 480.395 | 155.687 | 35.269 | 75.52% | 75.52% | 50.00% | 50.00% |
| 6 | FCFS | 8 | 10 | 460.069 | 176.012 | 55.594 | 72.33% | 72.33% | 44.44% | 44.44% |
| 6 | EDF | 9 | 9 | 488.232 | 147.849 | 27.431 | 76.76% | 76.76% | 50.00% | 50.00% |
| 6 | LST | 7 | 11 | 506.476 | 129.606 | 9.187 | 79.62% | 79.62% | 38.89% | 38.89% |
| 2×3 | Random | 1 | 8 | 125.230 | 147.707 | 89.637 | 45.88% | 19.69% | 11.11% | 5.56% |
| 2×3 | Immediate | 2 | 7 | 171.484 | 101.453 | 43.383 | 62.83% | 26.96% | 22.22% | 11.11% |
| 2×3 | FCFS | 3 | 6 | 161.079 | 111.857 | 53.788 | 59.02% | 25.32% | 33.33% | 16.67% |
| 2×3 | EDF | 4 | 5 | 187.436 | 85.501 | 27.431 | 68.67% | 29.47% | 44.44% | 22.22% |
| 2×3 | LST | 3 | 6 | 188.696 | 84.240 | 26.170 | 69.14% | 29.67% | 33.33% | 16.67% |

### Electricity and reward across all five policies

Grid energy and losses are kWh, bill and undiscounted reward are CU.
The final columns show peak instantaneous and interval-average kW.

| Points | Policy | Grid | Loss | Bill | CU/battery kWh | Reward | Peak | Max mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random | 32.188 | 1.609 | 34.163 | 1.1172 | -34.163 | 11 | 11 |
| 1 | Immediate | 32.188 | 1.609 | 36.976 | 1.2092 | -36.976 | 11 | 11 |
| 1 | FCFS | 32.188 | 1.609 | 36.976 | 1.2092 | -36.976 | 11 | 11 |
| 1 | EDF | 32.188 | 1.609 | 36.976 | 1.2092 | -36.976 | 11 | 11 |
| 1 | LST | 32.188 | 1.609 | 36.976 | 1.2092 | -36.976 | 11 | 11 |
| 2 | Random | 100.938 | 5.047 | 72.113 | 0.7520 | -352.994 | 11 | 11 |
| 2 | Immediate | 149.936 | 7.497 | 101.211 | 0.7106 | -149.350 | 11 | 11 |
| 2 | FCFS | 146.077 | 7.304 | 99.720 | 0.7186 | -166.190 | 11 | 11 |
| 2 | EDF | 159.805 | 7.990 | 107.957 | 0.7111 | -109.220 | 11 | 11 |
| 2 | LST | 159.508 | 7.975 | 107.779 | 0.7113 | -110.454 | 11 | 11 |
| 3 | Random | 102.313 | 5.116 | 69.638 | 0.7165 | -343.988 | 16.5 | 16.5 |
| 3 | Immediate | 159.805 | 7.990 | 106.307 | 0.7002 | -107.570 | 16.5 | 16.5 |
| 3 | FCFS | 154.327 | 7.716 | 103.845 | 0.7083 | -131.127 | 16.5 | 16.5 |
| 3 | EDF | 160.071 | 8.004 | 107.292 | 0.7056 | -107.292 | 16.5 | 16.5 |
| 3 | LST | 160.071 | 8.004 | 107.292 | 0.7056 | -107.292 | 16.5 | 16.5 |
| 6 | Random | 331.194 | 16.560 | 206.554 | 0.6565 | -1813.791 | 33 | 33 |
| 6 | Immediate | 505.679 | 25.284 | 322.951 | 0.6723 | -1101.386 | 33 | 33 |
| 6 | FCFS | 484.284 | 24.214 | 308.918 | 0.6715 | -1188.980 | 33 | 33 |
| 6 | EDF | 513.929 | 25.696 | 327.489 | 0.6708 | -1066.736 | 33 | 33 |
| 6 | LST | 533.133 | 26.657 | 333.250 | 0.6580 | -981.278 | 33 | 33 |
| 2×3 | Random | 131.821 | 6.591 | 83.218 | 0.6645 | -821.751 | 11 | 11 |
| 2×3 | Immediate | 180.509 | 9.025 | 114.737 | 0.6691 | -622.001 | 11 | 11 |
| 2×3 | FCFS | 169.557 | 8.478 | 107.781 | 0.6691 | -667.069 | 11 | 11 |
| 2×3 | EDF | 197.301 | 9.865 | 122.249 | 0.6522 | -549.754 | 11 | 11 |
| 2×3 | LST | 198.628 | 9.931 | 122.647 | 0.6500 | -543.848 | 11 | 11 |

### Paired differences

Signed changes use unrounded values minus the reference (R for Random,
I for Immediate). The CSV includes both sets of differences for all
metrics. Completion is a count, delivery is battery kWh and cost and
reward are CU.

| Points | Policy | Complete vs R | Delivery vs R | Bill vs R | Reward vs R | Complete vs I | Delivery vs I | Bill vs I | Reward vs I |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | EDF | 0 | 0 | 2.813 | -2.813 | 0 | 0.000 | 0 | 0.000 |
| 1 | LST | 0 | 0 | 2.813 | -2.813 | 0 | 0.000 | 0 | 0.000 |
| 2 | EDF | 2 | 55.924 | 35.844 | 243.773 | 1 | 9.375 | 6.746 | 40.130 |
| 2 | LST | 2 | 55.641 | 35.666 | 242.540 | 1 | 9.093 | 6.568 | 38.896 |
| 3 | EDF | 3 | 54.870 | 37.654 | 236.696 | 1 | 0.253 | 0.985 | 0.279 |
| 3 | LST | 3 | 54.870 | 37.654 | 236.696 | 1 | 0.253 | 0.985 | 0.279 |
| 6 | EDF | 7 | 173.598 | 120.934 | 747.056 | 0 | 7.838 | 4.538 | 34.650 |
| 6 | LST | 5 | 191.842 | 126.696 | 832.513 | -2 | 26.081 | 10.299 | 120.108 |
| 2×3 | EDF | 3 | 62.206 | 39.031 | 271.997 | 2 | 15.952 | 7.512 | 72.247 |
| 2×3 | LST | 2 | 63.466 | 39.430 | 277.903 | 1 | 17.213 | 7.911 | 78.153 |

### Urgency and changing priorities

After each LST day, `urgency_steps` ranks the recorded pre-action
observations and joins the two slack groups to metered battery delivery.
A vehicle-interval counts one chargeable vehicle at one decision and may
count a vehicle repeatedly. Charged means assigned positive power.
`urgency_summary` counts negative and mixed-sign boundaries and reconciles
both groups with total battery gain. Reversals count boundaries where
the relative order of continuing chargeable occupants changed. Matching
by slot and fixed departure excludes turnover. Multiple pair inversions
at one boundary count once.

| Points | Steps with negative slack | Peak negative count | Mixed steps | Negative charged / eligible | Nonnegative charged / eligible | Negative kWh | Nonnegative kWh | Reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 / 0 | 12 / 12 | 0.000 | 30.579 | 0 |
| 2 | 0 | 0 | 0 | 0 / 0 | 60 / 79 | 0.000 | 151.532 | 0 |
| 3 | 0 | 0 | 0 | 0 / 0 | 65 / 65 | 0.000 | 152.067 | 0 |
| 6 | 48 | 4 | 38 | 84 / 87 | 113 / 159 | 219.450 | 287.026 | 13 |
| 2×3 | 40 | 2 | 20 | 40 / 50 | 35 / 63 | 104.500 | 84.196 | 1 |

- With one or three points, EDF and LST selected identical actions. At
  two points they differed only at step 39. EDF split power. LST gave
  11 kW to EV-3, which had less slack. EV-1 then missed 0.535 kWh under
  LST, while EV-3 missed 0.253 kWh under EDF. Both completed three.
  A vehicle can miss its last opportunity without a negative pre-action
  slack reading.
- At six points the policies differed on 22 actions. LST delivered
  18.244 kWh more and completed seven sessions versus EDF's nine.
  EV-17's deficit fell from 33.573 to 8.754 kWh, while EV-11 and EV-13
  missed their targets by 0.045 and 1.304 kWh under LST. EDF completed
  both. More energy can coincide with fewer completed sessions.
- In the stress case they differed on 12 actions. At step 83 two vehicles
  shared the same deadline. EDF favored the lower slot. LST favored EV-18
  at about −2.154 hours over EV-11 at +0.746 hours. EV-18 still missed
  25.117 kWh under LST. EV-11 missed 23.558 kWh under LST and finished
  under EDF. The service trade-off is consistent with the hypothesis,
  without isolating the causal effect of negative-slack priority.
- Random's lower bills on contested days accompanied substantially less
  delivery. No ranking is established by these development traces.
  They share a seed, synthetic inputs and fixed admission assumptions.
  No independent-day uncertainty or offline optimum was estimated.

### Deadline policy complexity and timing

Let $M$ count permanent actions, $F$ feasible actions and $N$ slots.
Scanning the mask costs $O(M)$. Sorting costs $O(N\log N)$, predicting
gains and comparing lexicographic columns costs $O(NF)$, and LST scans
the feasible commands for each slot's discrete maximum in $O(NF)$.
Total time per decision is $O(M+NF+N\log N)$ for each policy. Temporary
score storage is $O(NF+N)$. Neither keeps history between calls.

The timing method and hardware match the preceding comparison. These are
medians of five timed replays after warm-up. Simulator replay includes
reset and mask construction, and HTML timing excludes disk writes.

| Points | Policy | Selection µs/step | Simulator µs/step | HTML ms/day |
| --- | --- | ---: | ---: | ---: |
| 1 | Random | 0.799 | 11.640 | 1.257 |
| 1 | Immediate | 1.853 | 11.709 | 1.227 |
| 1 | FCFS | 2.563 | 11.771 | 1.308 |
| 1 | EDF | 2.166 | 11.504 | 1.256 |
| 1 | LST | 2.171 | 11.854 | 1.294 |
| 2 | Random | 1.046 | 16.333 | 1.513 |
| 2 | Immediate | 3.462 | 15.887 | 1.460 |
| 2 | FCFS | 3.963 | 16.016 | 1.408 |
| 2 | EDF | 3.820 | 15.854 | 1.420 |
| 2 | LST | 4.128 | 15.874 | 1.450 |
| 3 | Random | 1.469 | 23.755 | 1.463 |
| 3 | Immediate | 4.161 | 23.015 | 1.493 |
| 3 | FCFS | 4.674 | 23.577 | 1.445 |
| 3 | EDF | 4.431 | 24.421 | 1.486 |
| 3 | LST | 4.544 | 23.608 | 1.440 |
| 6 | Random | 22.329 | 282.256 | 1.964 |
| 6 | Immediate | 84.139 | 276.207 | 1.979 |
| 6 | FCFS | 64.562 | 267.296 | 1.936 |
| 6 | EDF | 86.408 | 297.159 | 2.037 |
| 6 | LST | 91.273 | 274.271 | 1.909 |
| 2×3 | Random | 1.037 | 17.855 | 1.579 |
| 2×3 | Immediate | 4.802 | 17.489 | 1.679 |
| 2×3 | FCFS | 4.739 | 17.643 | 1.527 |
| 2×3 | EDF | 4.880 | 17.450 | 1.619 |
| 2×3 | LST | 5.349 | 17.846 | 1.598 |

The new local directory `results/demonstrations/deadline_policies_seed42/`
contains `comparison.csv`, `timing.csv`, `urgency.csv`, `urgency_steps.csv`
and five six-point report bundles. The original comparison remains intact.
All 33 non-timing files reproduced byte for byte within this worktree.
At Step 3.6, automated checks covered labels, metrics and chart data.
Those checks did not assess browser appearance.

## Price-aware scheduling

Step 3.7 investigates whether a published tariff can guide charging
toward cheaper intervals without losing service. The implementation in
[price_aware.py](../src/ev_charging/policies/price_aware.py) evaluates
each feasible joint command for the current step. It treats each
connected vehicle separately. The policy makes a new decision at every
boundary. Future plans neither reserve capacity nor bind later decisions.

### One-step objective

At step $t$, let $e_i$ denote remaining battery kWh, $a_i$ requested
grid kW, $\eta$ efficiency, $\Delta t$ hours per step and $c_t$ CU per
grid kWh. Charge only until the target. For a feasible command $a$,

$$
b_i(a)=\min(e_i,\eta a_i\Delta t),\quad
r_i=e_i-b_i(a),\quad C_t(a)=\frac{c_t}{\eta}\sum_i b_i(a).
$$

The current bill uses predicted metered energy. Idle and empty slots
contribute zero. Let $p_i^{\max}$ be the largest component at slot $i$
over current feasible actions. This gives the largest discrete level
within grid, point and vehicle limits because all other slots may idle.
Assume these limits remain fixed during this stay. Each future step
allows up to $q_i=\eta p_i^{\max}\Delta t$ battery kWh.

The exclusive departure boundary is $d_i=t+\text{remaining steps}_i$.
Take $K_i=\{k:t<k<d_i\}$, excluding the current step and the departure
boundary. With $\lambda$ CU per unmet battery kWh, solve

$$
V_i(r)=\min_{x,u}\left(\sum_{k\in K_i}\frac{c_k}{\eta}x_k+\lambda u\right),
\quad \sum_{k\in K_i}x_k+u=r,\quad 0\le x_k\le q_i,\quad u\ge0.
$$

Here $x_k$ denotes continuous future battery delivery and $u$ residual
shortage. For zero demand the value is zero. An empty window or zero
power gives $V_i(r)=\lambda r$. The policy minimizes

$$
J_t(a)=C_t(a)+\sum_i V_i(r_i)
$$

over the current mask. This approximates the undiscounted economic
objective. The actual station still assesses shortage once at departure.
There is no learning or Bellman recursion.

**Why sorting works.** Treat shortage as an unlimited option priced at
$\lambda$. Moving any positive amount from a more expensive option to
unused cheaper capacity strictly decreases the linear cost and preserves
the balance. Thus an optimum fills options in increasing cost order.
Break tariff ties chronologically and take service before equally priced
shortage. Stop when demand runs out or the next unit costs more than
$\lambda$. The exchange argument requires divisible future energy and
independent capacity. A station-wide offline solution would need a joint
feasible schedule, including competing vehicles and discrete commands.
Only the current command here has that feasibility guarantee.

### Implementation and decision boundary

- `PriceAwarePolicy.reset` has no state to clear. `select_action` takes
  only `StationObservation` and `PublicStationInfo`. It calls
  `scoring_indices` to validate live inputs and obtain feasible permanent
  IDs. The [public contract](ENVIRONMENT_INTERFACE.md#4-published-information-and-hidden-scenario-data)
  includes the configured penalty as well as published tariffs. Hidden
  arrivals, seeds, session outcomes and driver diagnostics stay outside.
- `future_windows` prepares one frozen `FutureWindow` per positive-demand
  slot. The shared `maximum_power_kw` also supplies LST. `limit_kwh` is
  $q_i$, `opportunities` holds sorted battery price and step pairs and
  `penalty` is $\lambda$. `allocations(residual)` yields step, battery
  kWh and unit cost. `estimate(residual)` sums those costs and prices
  any remainder. Windows are reused only within this decision.
- `action_score` takes the two public records, windows and one feasible
  tuple. It uses shared `battery_gains` and returns
  $(-J_t,\sum b_i,-\sum b_i^2,-\sum a_i)$.
  `best_index` maximizes one coordinate at a
  time. Each tie is relative to the current best with relative tolerance
  $10^{-12}$ and zero absolute tolerance. The smallest remaining permanent
  ID wins. Thus equal costs favor useful delivery, then more balanced
  gains, then lower reserved power. Feasibility never uses this tolerance.

### Price reference cases

All twelve [reference tests](../tests/test_price_aware.py) passed.
Defaults are 15 minutes, efficiency 0.95, levels 0/5.5/11 kW and
$\lambda=5$. Prices below are grid CU/kWh and costs are CU.

| Case | Stimulus | Verified result |
| --- | --- | --- |
| A | 2.6125 kWh, 1.20 then 0.30 | Idle, half and full cost 0.825, 2.0625 and 3.30 respectively. Idle then 11 kW completes the session. |
| B | Reverse the tariffs | Take 11 kW now for 0.825. |
| C | 5.225 kWh in A's window | Take 11 kW now. Both steps needed, estimated cost 4.125. |
| D | Final 3 kWh at 0.60 | 11 kW delivers 2.6125 for 1.65. Shortage 0.3875 costs 1.9375. Total 3.5875 equals negative reward. |
| E | Final 1 kWh at 0.60 | Both positive commands cost 0.631579. Reserve 5.5 kW. |
| F | Equal prices | Deliver now. Balanced gains and smallest ID resolve further ties. |
| G | 7 kW rating | The maximum is 5.5 kW, giving 1.30625 battery kWh per interval. |
| H | Final 2.6125 kWh at 6 | Idle costs 13.0625 in shortage. At 4.75 service wins the tie. Future equal-cost slots are taken chronologically. |
| I | 3 kWh at a 5 kW limit | Idle only. The estimate is 15 even with free future power. |
| J | Two requests of 2.6125 kWh share 11 kW | Idle estimates 1.65. Both defer and 2.6125 kWh goes unmet. See the executed comparison below. |
| K | 30 minutes, efficiency 0.8, levels 0/2/4, penalty 0.75, prices 0.8 then 0.4 | Defer 2.4 kWh, deliver 1.6 at 4 kW. Total 1.4 includes 0.8 kWh of shortage. |
| L | Empty, satisfied, departing and terminal | Live idle where appropriate, terminal rejected, window stops before departure and within the horizon. |

An independent check enumerated 360 rational cost problems with zero to
three future steps, unit caps, unit costs in {0, 1, 3}, penalty 2 and
residuals from 0 to 4 by halves. After eliminating shortage, the feasible
box has just one additional sum inequality. At a vertex at most one
coordinate is between bounds, and that coordinate must be a half unit
on this grid. Enumeration over {0, 0.5, 1} therefore contains an optimum.

A second check reset the simulator for each command at one to three
points. With half-hour steps, 50% efficiency and levels 0/2/4 kW, the
same vertex construction applies after metered delivery. Across 84
demand combinations and three tariff sequences, 5,652 command attempts
checked rejection or the full objective from actual expenditure, gains
and exact residual costs. All selected IDs agreed with independent
rankings. The 141 prior tests and 20 new tests passed.

### Matched economic demonstrations

Can spare time save money, and when can independent deferral fail?
We expected savings for a flexible request and a conflict when two
vehicles count on the same capacity. Each fixture used two 15-minute
intervals at 1.20 then 0.30 with the same offers and 11 kW grid across
four policies. The early departure leaves before the second interval.
Peers denotes Immediate, EDF and LST, each with the stated totals.
Energy is battery kWh. Bill and undiscounted reward are CU.

| Request | Policy | Delivered | Completed | Bill | Shortage | Reward |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Flexible 2.6125 | Peers | 2.6125 | 1 | 3.300 | 0 | -3.300 |
| Flexible 2.6125 | PriceAware | 2.6125 | 1 | 0.825 | 0 | -0.825 |
| Both needed, 5.225 | All four | 5.225 | 1 | 4.125 | 0 | -4.125 |
| Early departure, 2.6125 | All four | 2.6125 | 1 | 3.300 | 0 | -3.300 |
| Infeasible 6 | All four | 5.225 | 0 | 4.125 | 0.775 | -8.000 |
| Competing pair, J | Peers | 5.225 | 2 | 4.125 | 0 | -4.125 |
| Competing pair, J | PriceAware | 2.6125 | 0 | 0.825 | 2.6125 | -13.8875 |

In J the idle choice leaves 11 kW unused while projecting 5.225 kWh
into a step with room for 2.6125. IDs 0 then 4 split the final interval
equally. Executing IDs 6 then 2 instead served one vehicle at 11 kW per
step and met both targets. This establishes avoidable shortage in that
fixture. It demonstrates the independent estimate's limitation. The
simulator enforced the grid cap and the policy rule was retained.

## Six-policy development replay

**Question and hypothesis.** On the same five synthetic days, can tariff
awareness shift consumption toward cheaper periods while maintaining
delivery and completion? We expected flexibility to help, with contention
potentially eroding the benefit. These are development checks on one
scenario seed. No final comparable-service threshold was applied.

**Controls and verification.** The [comparison script](../tests/check_policy_comparison.py)
generated each scenario once with seed 42 and reset it for each policy.
Random used independent seed 7. All 30 episodes of 96 steps passed
(2,880 transitions, zero invalid actions and zero capacity violations).
Offered identities, requests, arrival and departure boundaries, admission,
rejection, slots and admitted demand matched. All 2,400 previous IDs
and 650 numerical summary values reproduced exactly. The earlier 72
artifact hashes were unchanged.

### Service and cost

The [physical bounds](#physical-limits), [25 earlier service rows](#service-across-all-five-policies)
and [25 earlier electricity and reward rows](#electricity-and-reward-across-all-five-policies)
apply unchanged. These five PriceAware rows complete the comparison.
2×3 denotes two points with triple arrival intensity. Energy is kWh,
money is CU and peaks are kW. A denotes admitted sessions and J all
offers. Excess is shortage above the individual physical lower bound.
Rounding applies only for display.

| Points | Complete | Incomplete | Delivered | Shortage | Excess | Fulfill A | Fulfill J | Complete A | Complete J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 30.579 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | 3 | 1 | 151.815 | 0.253 | 0.253 | 99.83% | 99.83% | 75.00% | 75.00% |
| 3 | 4 | 0 | 152.067 | 0.000 | 0.000 | 100.00% | 100.00% | 100.00% | 100.00% |
| 6 | 7 | 11 | 482.964 | 153.118 | 32.700 | 75.93% | 75.93% | 38.89% | 38.89% |
| 2×3 | 3 | 6 | 183.471 | 89.465 | 31.395 | 67.22% | 28.84% | 33.33% | 16.67% |

| Points | Grid | Loss | Bill | CU/grid kWh | CU/battery kWh | Reward | Instant peak | Mean peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32.188 | 1.609 | 12.956 | 0.403 | 0.4237 | -12.956 | 11 | 11 |
| 2 | 159.805 | 7.990 | 107.957 | 0.676 | 0.7111 | -109.220 | 11 | 11 |
| 3 | 160.071 | 8.004 | 107.292 | 0.670 | 0.7056 | -107.292 | 16.5 | 16.5 |
| 6 | 508.383 | 25.419 | 303.550 | 0.597 | 0.6285 | -1069.140 | 33 | 33 |
| 2×3 | 193.128 | 9.656 | 116.047 | 0.601 | 0.6325 | -563.373 | 11 | 11 |

Each cell below is PriceAware minus the column policy, in the order
**completed sessions / delivered battery kWh / bill CU / reward CU**.
The shortage difference reverses the sign of the delivery difference
because admitted requests match. Full precision and all other metric
differences are in `comparison.csv`.

| Points | Random | Immediate | EDF | LST |
| --- | --- | --- | --- | --- |
| 1 | 0 / 0 / -21.206 / 21.206 | 0 / 0 / -24.019 / 24.019 | 0 / 0 / -24.019 / 24.019 | 0 / 0 / -24.019 / 24.019 |
| 2 | 2 / 55.924 / 35.844 / 243.773 | 1 / 9.375 / 6.746 / 40.130 | 0 / 0 / 0 / 0 | 0 / 0.282 / 0.178 / 1.234 |
| 3 | 3 / 54.870 / 37.654 / 236.696 | 1 / 0.253 / 0.985 / 0.279 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 6 | 5 / 168.329 / 96.996 / 744.651 | -2 / 2.569 / -19.401 / 32.245 | -2 / -5.269 / -23.939 / -2.405 | 0 / -23.512 / -29.700 / -87.862 |
| 2×3 | 2 / 58.241 / 32.830 / 258.378 | 1 / 11.988 / 1.311 / 58.628 | -1 / -3.964 / -6.202 / -13.619 | 0 / -5.225 / -6.600 / -19.525 |

### Metered tariff use

Each cell gives grid kWh and share of the policy's metered grid energy.
The 90 rows in `tariff_utilization.csv` also give battery kWh, expenditure
and CU per grid and battery kWh for each band. Group actual interval
meters by tariff, sum each quantity independently and divide bill by
the respective energy. Undefined ratios stay blank. Grid energy, battery
gain and bill reconciled to every episode. For the default efficiency,
one grid kWh delivers 0.95 battery kWh. The three nonempty bands thus
cost 0.315789, 0.631579 and 1.263158 CU per battery kWh respectively.

| Points | Policy | Off-peak 0.30 | Standard 0.60 | Peak 1.20 |
| --- | --- | ---: | ---: | ---: |
| 1 | Random | 0.000 (0.0%) | 7.438 (23.1%) | 24.750 (76.9%) |
| 1 | Immediate | 0.000 (0.0%) | 2.750 (8.5%) | 29.438 (91.5%) |
| 1 | FCFS | 0.000 (0.0%) | 2.750 (8.5%) | 29.438 (91.5%) |
| 1 | EDF | 0.000 (0.0%) | 2.750 (8.5%) | 29.438 (91.5%) |
| 1 | LST | 0.000 (0.0%) | 2.750 (8.5%) | 29.438 (91.5%) |
| 1 | PriceAware | 21.188 (65.8%) | 11.000 (34.2%) | 0.000 (0.0%) |
| 2 | Random | 8.250 (8.2%) | 69.313 (68.7%) | 23.375 (23.2%) |
| 2 | Immediate | 13.750 (9.2%) | 110.563 (73.7%) | 25.623 (17.1%) |
| 2 | FCFS | 13.750 (9.4%) | 105.329 (72.1%) | 26.998 (18.5%) |
| 2 | EDF | 13.750 (8.6%) | 119.057 (74.5%) | 26.998 (16.9%) |
| 2 | LST | 13.750 (8.6%) | 118.760 (74.5%) | 26.998 (16.9%) |
| 2 | PriceAware | 13.750 (8.6%) | 119.057 (74.5%) | 26.998 (16.9%) |
| 3 | Random | 8.250 (8.1%) | 76.188 (74.5%) | 17.875 (17.5%) |
| 3 | Immediate | 13.750 (8.6%) | 121.807 (76.2%) | 24.248 (15.2%) |
| 3 | FCFS | 13.750 (8.9%) | 114.954 (74.5%) | 25.623 (16.6%) |
| 3 | EDF | 13.750 (8.6%) | 120.698 (75.4%) | 25.623 (16.0%) |
| 3 | LST | 13.750 (8.6%) | 120.698 (75.4%) | 25.623 (16.0%) |
| 3 | PriceAware | 13.750 (8.6%) | 120.698 (75.4%) | 25.623 (16.0%) |
| 6 | Random | 108.623 (32.8%) | 155.196 (46.9%) | 67.375 (20.3%) |
| 6 | Immediate | 160.353 (31.7%) | 232.576 (46.0%) | 112.750 (22.3%) |
| 6 | FCFS | 158.932 (32.8%) | 215.306 (44.5%) | 110.046 (22.7%) |
| 6 | EDF | 161.728 (31.5%) | 239.451 (46.6%) | 112.750 (21.9%) |
| 6 | LST | 180.932 (33.9%) | 239.451 (44.9%) | 112.750 (21.1%) |
| 6 | PriceAware | 180.932 (35.6%) | 239.451 (47.1%) | 88.000 (17.3%) |
| 2×3 | Random | 38.500 (29.2%) | 67.196 (51.0%) | 26.125 (19.8%) |
| 2×3 | Immediate | 66.563 (36.9%) | 69.946 (38.7%) | 44.000 (24.4%) |
| 2×3 | FCFS | 65.188 (38.4%) | 61.696 (36.4%) | 42.673 (25.2%) |
| 2×3 | EDF | 75.105 (38.1%) | 78.196 (39.6%) | 44.000 (22.3%) |
| 2×3 | LST | 76.432 (38.5%) | 78.196 (39.4%) | 44.000 (22.2%) |
| 2×3 | PriceAware | 76.432 (39.6%) | 78.196 (40.5%) | 38.500 (19.9%) |

- At one point PriceAware avoided peak purchases and saved 24.019 CU
  relative to Immediate with full delivery. At two and three points
  its aggregate service and cost matched EDF to displayed precision.
- At six points PriceAware bought 19.204 more off-peak grid kWh and
  24.750 fewer peak grid kWh than EDF, with equal standard use. It
  spent 23.939 CU less but completed two fewer sessions and fell
  5.269 battery kWh behind. The shortage penalty outweighed the saving.
- Compared with LST at six points, off-peak and standard totals were
  unchanged. The higher off-peak **share** came from consuming less at
  peak. The 29.700 CU bill reduction accompanied 23.512 fewer battery
  kWh and the same seven completions. In the triple-intensity case
  the same pattern cost 5.225 battery kWh relative to LST.
- Neither lower bills nor lower unit costs establish better scheduling.
  These synthetic examples have no independent-day uncertainty estimates.
  The original demand, tariff, clipping and fixed-occupancy limitations
  still apply. Step 3.7 did not compute a station-wide optimum.

### Capacity conflicts and over-deferral

After simulation, `price_decisions.csv` reconstructs the chosen action's
individual estimates and projected energy at every positive-demand
boundary. A collision flags a projected sum above
$\eta P_{\rm grid}\Delta t+10^{-12}$ kWh at any future step. Extra
delivery means a feasible command could have delivered over $10^{-12}$
kWh more now. Unused reserved and average kW are measured separately
because a target can stop consumption early. These diagnostics have no
role in selecting the online command.

| Points | Active steps | Collision | Extra delivery possible | Both |
| --- | ---: | ---: | ---: | ---: |
| 1 | 29 | 0 | 18 | 0 |
| 2 | 59 | 17 | 2 | 0 |
| 3 | 55 | 7 | 1 | 0 |
| 6 | 94 | 27 | 7 | 0 |
| 2×3 | 74 | 33 | 3 | 0 |

Unlike Case J, none of these five days had both indicators at the same
decision. Collisions can reflect chronological ties or demand already
beyond physical limits. A flag alone cannot establish avoidability.

At six points, step 74 (18:30) had 22 steps left for slots 0 and 2.
They required 31.395 and 16.979 battery kWh. After the current 1.20
tariff, each saw nine future steps at 1.20, four at 0.60 and eight at
0.30. Idle left 33 kW unused. The estimates were 13.257 and 5.362 CU
with no visible collision. At step 87 (21:45), action 650 used all
33 kW at 0.60. Slots 0, 1, 2 and 5 each projected 2.6125 kWh at step
88 for a total of 10.45 against 7.8375 available. Future arrivals were
hidden at the earlier decision.

**Executable check.** Replay the six-point PriceAware permanent IDs
from `intervals.csv` with only step 74 changed from 0 to 486, the
command (11, 0, 0, 0, 0, 0) kW. All later commands remained feasible
and recorder checks passed. EV-11's final deficit fell from 11.801721
to 9.189221 kWh. Total shortage fell from 153.118053 to 150.505553 kWh,
the bill increased by 3.30 CU and reward improved by 9.7625 CU.
Completions stayed at seven. This post hoc replay establishes at least
2.6125 kWh of avoidable shortfall. It cannot identify the full avoidable
amount or isolate the effect of hidden arrivals from future competition.
The individual bound of 120.418 kWh ignores competition. The subsequent
[joint analysis](OFFLINE_OPTIMIZATION.md#what-the-certificates-establish)
certifies the six-point minimum and quantifies the full hindsight gap.

### Computational cost and runtime

Let $N$ count slots, $M$ permanent commands, $F$ feasible commands
and $H$ the longest remaining future window. Mask extraction costs
$O(M)$ and checking the listed tuples and finding each slot maximum
costs $O(NF)$. Sorting once per active slot costs $O(NH\log(H+1))$.
Gains and current cost require $O(N)$ per command. Each vehicle's
estimate scans at most $H$ opportunities, so all candidate evaluations
cost $O(FN(H+1))$. Four tie filters and the final minimum take $O(F)$.
Overall time is $O(M+NH\log(H+1)+FN(H+1))$, with $O(N(H+1)+F)$
temporary storage excluding the existing public action catalogue.
No windows persist across calls.

CPython 3.12.13 on Apple Silicon. Medians over five replays after one
warm-up use the [existing timing method](#complexity-and-preliminary-timing).
Selection uses saved public observations, simulator replay includes reset
and indexed transitions, and HTML generation is in memory. `timing.csv`
includes all 30 measurements. These local timings depend on occupancy
and machine load.

| Points | Policy | Selection µs/step | Simulator µs/step | HTML ms/day |
| --- | --- | ---: | ---: | ---: |
| 1 | PriceAware | 4.645 | 11.893 | 1.321 |
| 2 | PriceAware | 10.096 | 15.909 | 1.497 |
| 3 | PriceAware | 9.723 | 23.781 | 1.519 |
| 6 | PriceAware | 381.487 | 292.989 | 2.086 |
| 2×3 | PriceAware | 13.448 | 17.340 | 1.546 |

The [reproduction commands](../tests/README.md#price-aware-scheduling-and-the-six-policy-comparison)
require a new destination. The ignored `results/demonstrations/price_aware_seed42/`
contains seven CSVs and six report bundles. All 42 non-timing files
reproduced byte for byte in a separate run. Automated checks reconciled
the HTML labels, chart data, CSVs and JSON with recorded values. Browser
appearance was not inspected for these new reports.
