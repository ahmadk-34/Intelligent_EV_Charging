# Offline optimization and performance bounds

**All ten Phase 3 steps are approved.** The offline optimization package
passed final technical verification. The [development benchmark](BASELINE_BENCHMARK.md)
reports separate continuous certificates and discrete optimality results.
The wider sample includes unresolved bounds. The results below
describe the earlier seed-42 verification. These development
references use privileged future information. They cannot serve as online
competitors or measure generalization to unseen days.

## Questions and information boundary

How low could the undiscounted economic objective go with hindsight?
How much admitted energy could any schedule deliver? We expected competition
to raise the individual shortage bound on busy days, and discrete reservations
to make some continuous plans impossible. We also tested whether the
[price-aware deferral failure](BASELINE_POLICIES.md#matched-economic-demonstrations)
persists under joint planning.

The [optimization package](../src/ev_charging/optimization/__init__.py)
is separate from the online policies. In [problem.py](../src/ev_charging/optimization/problem.py),
`build_problem` runs the station with permanent ID 0 throughout. The
simulator assigns slots once per arrival batch, after departures and in
scenario order. Reaching a target leaves the slot occupied until departure.
This makes assignments independent of actions. No second admission algorithm
is needed. Rejected demand is recorded separately and never penalized.

`Request` freezes the original identity, battery and power inputs, window,
slot, requested battery kWh and largest permitted discrete kW. `Problem`
holds all offers, prices and configuration. Its properties expose admitted
sessions, total demand, the kW-to-battery-kWh conversion and individual
delivery bound. `station` rebuilds fresh vehicles. `verify` compares
identities, requests, windows, fixed slots including rejections, prices,
masks and accounting. Future arrivals, realized offers, seeds, optimizer
records and plans never enter [public decision inputs](ENVIRONMENT_INTERFACE.md#4-published-information-and-hidden-scenario-data).

## Discrete station problem

Use the [approved dynamics](MDP_FORMULATION.md) over $T$ intervals.
For admitted request $i$ let $W_i=[s_i,d_i)$ be its integer charging
window, $D_i$ its initial battery demand, $e_{it}$ remaining demand,
$\eta$ efficiency and $\Delta$ interval hours. Write $K$ for grid kW,
$c_t$ for CU per grid kWh and $\lambda$ for CU per unmet battery kWh.
For each occupied slot request $a_{it}$ from the configured discrete
alphabet, bounded by vehicle and charger ratings. Require
$\sum_i a_{it}\le K$. Empty, ineligible and satisfied slots request zero.
The station reserves the requested kW throughout the step, even when
the vehicle stops early. No queue, early release or redistribution occurs.

$$
e_{i,s_i}=D_i,\qquad
g_{it}=\min(a_{it}\Delta,e_{it}/\eta),\qquad
b_{it}=\eta g_{it},\qquad e_{i,t+1}=e_{it}-b_{it}.
$$

After the final eligible delivery, count $u_i=e_{i,d_i}$ once. Minimize

$$
J=\sum_{i,t}c_t g_{it}+\lambda\sum_i u_i,\qquad R=-J.
$$

Separately maximize $E=\sum_{i,t}b_{it}=\sum_i(D_i-u_i)$. Among
maximum-energy discrete schedules minimize the bill, as in
[MDP §13](MDP_FORMULATION.md#13-evaluation-metrics-and-feasibility-reference).
At fixed delivery, penalty is constant. Neither objective counts completed
sessions. Both references use undiscounted metrics even when a configuration
specifies $\gamma\ne 1$. Only at $\gamma=1$ does $-J$ also give the usual
discounted return for this episode.

## Continuous relaxation and proof

Let $p_i$ be the maximum configured level within the vehicle, charger and
grid limits, $q_i=\eta\Delta p_i$ and $Q=\eta\Delta K$. Replace reservations
with continuous battery kWh $x_{it}$ subject to

$$
0\le x_{it}\le q_i,\quad x_{it}=0\ (t\notin W_i),\quad
\sum_t x_{it}+u_i=D_i,\quad u_i\ge0,\quad \sum_i x_{it}\le Q.
$$

The relaxed economic cost is $\sum_{i,t}(c_t/\eta)x_{it}+\lambda\sum_i u_i$.
Every executable schedule maps to $x_{it}=b_{it}$ with the same objective.
Target capping gives $b_{it}\le\eta\Delta a_{it}\le q_i$.
Summing the first inequality gives shared capacity, and telescoping the
demand transition gives conservation. The relaxation can use small fractions
of capacity that discrete commands would reserve in larger increments.
Thus with $L$ the minimum relaxed cost and $U$ the maximum relaxed delivery,

$$
L\le J^\star,\qquad E^\star\le U\le
\sum_i\min(D_i,q_i\,|W_i|).
$$

The last expression gives each session independent access to its maximum
level. Subtracting it from admitted demand recovers the existing individual
shortage bound. Subtracting $U$ instead accounts for shared energy capacity.

## Rational minimum-cost flow

In [relaxation.py](../src/ev_charging/optimization/relaxation.py), `network`
builds a `ChargingNetwork` containing the problem, objective flag and graph.
Send exactly $\sum_i D_i$ battery kWh from source to sink. The four arc
types give a direct representation of the relaxed constraints.

| Arc | Capacity in battery kWh | Economic unit cost | Energy unit cost |
| --- | ---: | ---: | ---: |
| Source to admitted vehicle | $D_i$ | 0 | 0 |
| Vehicle to each eligible interval | $q_i$ | $c_t/\eta$ | 0 |
| Interval to sink | $Q$ | 0 | 0 |
| Vehicle directly to sink | $D_i$ | $\lambda$ | 1 |

Source arcs must saturate. Direct flow to the sink is shortage. In the
energy model minimizing this flow maximizes delivered energy. Equal-energy
flows can spend different amounts. `relax` calls the solver, decodes
original arc flows, checks the objective and individual limit, and returns
a `Relaxation` with allocations, shortages, delivery and admitted fulfillment.
A zero denominator yields an undefined ratio.

### Algorithm and independent certificate

[flow.py](../src/ev_charging/optimization/flow.py) represents original
arcs with `Edge` and fixed terminals and total required flow with `Network`.
`solve` starts at zero flow. For flow $f$ on an arc of capacity $h$ and
price $w$, the paired residual arcs have capacities $h-f,f$ and prices
$w,-w$. Sending flow backward cancels prior use and refunds its cost.
The pair index is `j ^ 1`. Bellman–Ford handles negative reverse prices.
Strict improvements in stable arc order resolve equal path costs.
Augment by the smaller of unsent demand and the path bottleneck.
Nonnegative original costs make zero flow optimal at zero volume. Each
shortest augmentation preserves minimum cost for the new volume. On the
finite common rational capacity lattice, each augmentation sends at least
one lattice unit. Missing paths and invalid predecessor chains raise errors.

`Flow` retains original flows, residual capacities, path cost and counts of
augmentations and reverse traversals. `certify` independently reconstructs
the residual graph from original arcs and flows. Before arithmetic it
requires integer or Fraction amounts, residuals and objective. Otherwise
rounding could mask a nonzero balance error. It checks capacities,
source and sink balances, conservation, both residual capacities and the
original-edge dot product against accumulated path cost. Initializing
all distances to zero reaches every component, including those no longer
reachable from the real source. A strict improvement in pass $V$ rejects
a negative cycle. Otherwise the final potentials $h$ satisfy
$w_{uv}+h_u-h_v\ge0$ on every positive residual arc.

For another flow of the same volume, the signed difference is a feasible
residual circulation. It decomposes into cycles. Potentials cancel around
each cycle, so nonnegative reduced costs rule out any cheaper alternative.
This certifies each **continuous** optimum independently of the path choices.
Invalid graphs, infeasible volume and failed checks halt the diagnostic.

### Numerical scope

`rational` converts the shortest round-trip decimal of each input via
`Fraction(str(value))`, including the station's original requested kWh
after its initial SoC calculation. Interval hours use decimal minutes
divided by 60. This defines the exact decimal-input mathematical instance.
No kWh are quantized. Path prices share a lossless integer denominator
using their least common multiple. Balances, objective comparisons and
the independent certificate use rational arithmetic. This costs more
CPU and memory than binary floating point, especially with long decimals.

The simulator keeps its original floating-point operations. `evaluate`
reconstructs each chosen command's capped rational delivery, bill and
unmet demand and checks requested power and eligibility. `reconcile`
compares metered gains and day totals using absolute tolerance $10^{-9}$
kWh or CU and relative tolerance $10^{-12}$. This allows accumulated
roundoff over 96 steps on the observed scales, well below the smallest
reported schedule difference. It is an engineering cross-check, not a
formal floating-point error guarantee. Rational equality alone closes
a bound. Near grid or target boundaries a floating-point command may
disagree with the decimal model. A replay disagreement blocks certification
of that schedule. The original station's completion tolerance remains
$10^{-12}$ kWh. All exact claims below concern the stated rational model
with verified simulator replays.

## Executable schedules and discrete search

In [schedule.py](../src/ev_charging/optimization/schedule.py), `project`
processes each flow separately. At each live boundary it scores only
feasible permanent IDs, using the actual remaining demand to predict
capped gains $b_i$. Let $y_i$ be delivery so far in the rational replay,
$z_i=D_i-u_i$ the planned total and $n_i$ the number of eligible steps
after this one. `urgent` is $(z_i-y_i-n_i q_i)_+$, the part needed now
to keep that total individually reachable. `due` is
$(\sum_{k\le t}x_{ik}-y_i)_+$, the cumulative plan deficit.
`balance` carries the signed difference and `delivered` tracks $y_i$.

1. Maximize $\sum_i\min(b_i,\mathrm{urgent}_i)$.
2. Maximize $\sum_i\min(b_i,\mathrm{due}_i)$.
3. Minimize total gain, avoiding unnecessary overshoot for equal coverage.
4. Minimize requested kW, then permanent ID.

The existing score comparator uses $10^{-12}$ relative and zero absolute
tolerance. The simulator executes the selected ID before the next
decision. `replay` records the entire sequence again on a fresh station.
Individual rounding upward could violate the shared cap. This projection
always uses legal commands, with no guarantee of global optimality.

[exact.py](../src/ev_charging/optimization/exact.py) uses `search` and a
memoized `visit(t, residual)`. The state holds only current occupants'
remaining rational demands in fixed input order. Known future arrivals
enter at their original demands. Each legal discrete action charges until
target and adds current bill and the shortage penalty for departures at
$t+1$. The two suffix recurrences minimize current plus future cost, or
maximize current plus future delivery with lower total cost breaking ties.
An empty suffix has zero cost and gain. Induction on remaining steps proves
both optima because all feasible first commands are considered and each
suffix depends only on time and those remaining demands. Equal keys retain
the first command in permanent order.

Each `Path` holds exact cost, delivery and IDs. `Result` reports `Status`,
expanded nonterminal states, transitions, search time and any failure.
Guardrails are 96 steps, three chargers, 27 permanent vectors, 20,000
states and 200,000 legal transitions. These are development limits.
`_BudgetExceeded` aborts without publishing a partial optimum. Unsupported
size, exhausted budget and replay failure are separate statuses. Only
completed search and reconciliation of both schedules yield proven
optimal status. Six chargers bypass the search entirely.

## Interpreting gaps

[bounds.py](../src/ev_charging/optimization/bounds.py) uses `compare` to
select `Incumbents` from six online replays and the two projected traces.
Choose lowest economic cost $J_I$ and largest delivery $E_I$ separately,
breaking delivery ties by lower cost and remaining ties by input order
(online rows first). Inclusion guarantees weak improvement over each
included schedule by construction. A separate exact search can still
improve this eight-schedule comparison.

$$
L\le J^\star\le J_I,\quad -J_I\le R^\star\le-L,\quad
E_I\le E^\star\le U.
$$

Report $J_I-L$, $(J_I-L)/J_I$ only for positive $J_I$, and $U-E_I$.
For policy cost $J_\pi$, `regret` gives the interval

$$
\max(0,J_\pi-J_I)\le J_\pi-J^\star\le J_\pi-L.
$$

These intervals remain valid after stronger exact evidence arrives.
The economic gap decomposes into $J_I-J^\star$ from the finite candidate
set and $J^\star-L$ from the relaxation. The energy terms are
$E^\star-E_I$ and $U-E^\star$. An open relaxation gap can coexist with
a known discrete optimum.

## Mathematical reference cases

All 14 checks passed. Unless changed below, use 15-minute steps, 95%
efficiency, 0/5.5/11 kW commands and penalty 5. Cases B–E use prices
1.20 then 0.30 CU/grid kWh. `reference_cases.csv` gives exact fractions,
IDs, search counts and both projected outcomes.

| Case | Controlled result |
| --- | --- |
| A | 11 kW at 0.60 draws 2.75 grid kWh and delivers 2.6125 battery kWh. Both cost optima are 1.65 CU. |
| B | Idle then 11 kW delivers 2.6125 kWh for 0.825 CU. |
| C | Two full steps deliver 5.225 kWh for 4.125 CU. |
| D | Of 6 kWh, 0.775 remains unmet. Cost including penalty is 8 CU. |
| E | Two requests of 2.6125 share 11 kW. Both projections and exact search serve both for 4.125 CU. PriceAware left 2.6125 kWh unmet. |
| F | At 0.60, the relaxed plan delivers 0.1 and 2.5 kWh for 156/95 CU. Discrete (0, 11) costs 79/38 CU including 0.1 kWh shortage. The bill alone is 30/19 CU. |
| G | Tariff 6 makes idle optimal at 13.0625 CU. Maximum delivery of 2.6125 kWh costs 16.5 CU. |
| H | The flexible request initially gets the 0.30 slot. Reverse flow frees it for a departing vehicle, moving flexible service to 0.60. Independent enumeration confirms 2.475 CU. |
| I | Windows [0,2) and [1,3) serve 7.8375 kWh in total, respecting the 11 kW shared limit and both deadlines. |
| J | A 7 kW rating permits 5.5 kW and 1.30625 battery kWh per step. |
| K | A satisfied occupant blocks another offer. Rejected 5 kWh has zero penalty. Empty, above-target and zero-power cases are also tested. |
| L | At 80% efficiency, half hours, 0/2/4 kW, grid 4, penalty 0.75 and prices 0.8 then 0.4, economic delivery is 1.6 kWh at 1.4 CU. Maximum delivery is 2.4 kWh. Results remain undiscounted with gamma 0.8. |
| M | A one-state budget interrupts the two-step search. Status is resource limit reached. No optimum is inferred from the partial search. |
| N | Original slot 0, overlapping rejection, then slot 0 reuse match all policies. Only 3 admitted kWh contribute to the objectives. |

Independent brute force tried all permanent ID sequences through the
simulator for 80 further two-step fixtures. These combine one or two
chargers, each demand in {0, 0.1, 2.5, 4}, and four price sequences.
Both optima matched simulator enumeration and the inequality directions
held for both projections. Additional tests rejected corrupted capacities,
balances, objective and residual data and a feasible nonoptimal flow with
a negative residual cycle.

## Matched development results

One synthetic day per station setting, scenario seed 42, Random seed 7,
default tariff, 96 intervals and the approved capacities. Case names are
charger count x arrival intensity multiplier. Each offer sequence was
generated once. All six methods saw the same public fields. The two offline
projections used full realized offers. We checked admission invariance,
meters and action feasibility across all runs. Rounding is for display.
No illegal actions or grid violations occurred.

### Physical bounds

Energy is battery kWh. Fulfillment is the relaxed share of admitted demand.
The individual limits reconcile with the existing physical diagnostic.

| Case | Offered | Admitted | Rejected | Individual min shortage | Individual max delivery | Shared min shortage | Shared max delivery | Fulfillment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x1 | 30.57880 | 30.57880 | 0.00000 | 0.00000 | 30.57880 | 0.00000 | 30.57880 | 1.00000 |
| 2x1 | 152.06749 | 152.06749 | 0.00000 | 0.00000 | 152.06749 | 0.00000 | 152.06749 | 1.00000 |
| 3x1 | 152.06749 | 152.06749 | 0.00000 | 0.00000 | 152.06749 | 0.00000 | 152.06749 | 1.00000 |
| 6x1 | 636.08173 | 636.08173 | 0.00000 | 120.41811 | 515.66363 | 129.60555 | 506.47618 | 0.79624 |
| 2x3 | 636.08173 | 272.93660 | 363.14514 | 58.06979 | 214.86681 | 84.24026 | 188.69633 | 0.69136 |

### Economic and service certificates

Cost and reward are CU. The source column refers to the eight-way
incumbent before the separate search. Relative gaps are fractions.

| Case | L | Incumbent | Exact J | Source | Gap | Relative | Reward low | Reward high |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1x1 | 12.712927 | 12.956463 | 12.956463 | PriceAware | 0.243537 | 0.018797 | -12.956463 | -12.712927 |
| 2x1 | 107.451172 | 109.220384 | 109.127455 | EDF | 1.769212 | 0.016199 | -109.220384 | -107.451172 |
| 3x1 | 106.626172 | 107.291587 | 107.291587 | EDF | 0.665415 | 0.006202 | -107.291587 | -106.626172 |
| 6x1 | 981.277922 | 981.277922 | 981.277922 | LST | 0.000000 | 0.000000 | -981.277922 | -981.277922 |
| 2x3 | 543.848413 | 543.848413 | 543.848413 | LST | 0.000000 | 0.000000 | -543.848413 | -543.848413 |

| Case | Incumbent kWh | Exact E | U | Source | Gap kWh |
| --- | ---: | ---: | ---: | --- | ---: |
| 1x1 | 30.578801 | 30.578801 | 30.578801 | PriceAware | 0.000000 |
| 2x1 | 151.814812 | 151.836085 | 152.067489 | EDF | 0.252676 |
| 3x1 | 152.067489 | 152.067489 | 152.067489 | EDF | 0.000000 |
| 6x1 | 506.476181 | 506.476181 | 506.476181 | LST | 0.000000 |
| 2x3 | 188.696334 | 188.696334 | 188.696334 | LST | 0.000000 |

### Executed offline schedules

`offline_` labels a flow-guided candidate and `exact_` a discrete search
result. Only commands run through the simulator appear here. The six-point
certifying schedule is the online LST run. It retains its original label.

| Case | Trace | Delivered kWh | Short kWh | Bill CU | Reward CU | Complete |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1x1 | offline_economic | 30.5788 | 0.0000 | 12.9565 | -12.9565 | 1 |
| 1x1 | offline_energy | 30.5788 | 0.0000 | 36.9759 | -36.9759 | 1 |
| 1x1 | exact_economic | 30.5788 | 0.0000 | 12.9565 | -12.9565 | 1 |
| 1x1 | exact_energy | 30.5788 | 0.0000 | 12.9565 | -12.9565 | 1 |
| 2x1 | offline_economic | 151.8148 | 0.2527 | 107.9570 | -109.2204 | 3 |
| 2x1 | offline_energy | 151.8148 | 0.2527 | 107.9570 | -109.2204 | 3 |
| 2x1 | exact_economic | 151.8361 | 0.2314 | 107.9704 | -109.1275 | 3 |
| 2x1 | exact_energy | 151.8361 | 0.2314 | 107.9704 | -109.1275 | 3 |
| 3x1 | offline_economic | 152.0675 | 0.0000 | 107.2916 | -107.2916 | 4 |
| 3x1 | offline_energy | 152.0675 | 0.0000 | 107.2916 | -107.2916 | 4 |
| 3x1 | exact_economic | 152.0675 | 0.0000 | 107.2916 | -107.2916 | 4 |
| 3x1 | exact_energy | 152.0675 | 0.0000 | 107.2916 | -107.2916 | 4 |
| 6x1 | offline_economic | 506.4744 | 129.6073 | 333.2496 | -981.2862 | 8 |
| 6x1 | offline_energy | 506.4744 | 129.6073 | 333.2496 | -981.2862 | 8 |
| 2x3 | offline_economic | 188.6963 | 84.2403 | 122.6471 | -543.8484 | 3 |
| 2x3 | offline_energy | 188.6963 | 84.2403 | 122.6471 | -543.8484 | 3 |
| 2x3 | exact_economic | 188.6963 | 84.2403 | 122.6471 | -543.8484 | 3 |
| 2x3 | exact_energy | 188.6963 | 84.2403 | 122.6471 | -543.8484 | 3 |

### Online economic losses

Values are CU. Low and high refer to the interval obtained before using
the exact search. Loss is the additional cost relative to the proven
discrete optimum. The complete `online.csv` also gives service metrics.

| Case | Online method | Actual J | Low | High | Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| 1x1 | Random | 34.1629 | 21.2065 | 21.4500 | 21.2065 |
| 1x1 | Immediate | 36.9759 | 24.0194 | 24.2629 | 24.0194 |
| 1x1 | FCFS | 36.9759 | 24.0194 | 24.2629 | 24.0194 |
| 1x1 | EDF | 36.9759 | 24.0194 | 24.2629 | 24.0194 |
| 1x1 | LST | 36.9759 | 24.0194 | 24.2629 | 24.0194 |
| 1x1 | PriceAware | 12.9565 | 0.0000 | 0.2435 | 0.0000 |
| 2x1 | Random | 352.9939 | 243.7735 | 245.5427 | 243.8664 |
| 2x1 | Immediate | 149.3500 | 40.1296 | 41.8988 | 40.2225 |
| 2x1 | FCFS | 166.1900 | 56.9696 | 58.7388 | 57.0625 |
| 2x1 | EDF | 109.2204 | 0.0000 | 1.7692 | 0.0929 |
| 2x1 | LST | 110.4539 | 1.2335 | 3.0027 | 1.3265 |
| 2x1 | PriceAware | 109.2204 | 0.0000 | 1.7692 | 0.0929 |
| 3x1 | Random | 343.9876 | 236.6960 | 237.3614 | 236.6960 |
| 3x1 | Immediate | 107.5704 | 0.2788 | 0.9442 | 0.2788 |
| 3x1 | FCFS | 131.1275 | 23.8359 | 24.5013 | 23.8359 |
| 3x1 | EDF | 107.2916 | 0.0000 | 0.6654 | 0.0000 |
| 3x1 | LST | 107.2916 | 0.0000 | 0.6654 | 0.0000 |
| 3x1 | PriceAware | 107.2916 | 0.0000 | 0.6654 | 0.0000 |
| 6x1 | Random | 1813.7914 | 832.5135 | 832.5135 | 832.5135 |
| 6x1 | Immediate | 1101.3857 | 120.1078 | 120.1078 | 120.1078 |
| 6x1 | FCFS | 1188.9796 | 207.7017 | 207.7017 | 207.7017 |
| 6x1 | EDF | 1066.7357 | 85.4578 | 85.4578 | 85.4578 |
| 6x1 | LST | 981.2779 | 0.0000 | 0.0000 | 0.0000 |
| 6x1 | PriceAware | 1069.1404 | 87.8625 | 87.8625 | 87.8625 |
| 2x3 | Random | 821.7511 | 277.9027 | 277.9027 | 277.9027 |
| 2x3 | Immediate | 622.0011 | 78.1527 | 78.1527 | 78.1527 |
| 2x3 | FCFS | 667.0687 | 123.2203 | 123.2203 | 123.2203 |
| 2x3 | EDF | 549.7542 | 5.9058 | 5.9058 | 5.9058 |
| 2x3 | LST | 543.8484 | 0.0000 | 0.0000 | 0.0000 |
| 2x3 | PriceAware | 563.3734 | 19.5250 | 19.5250 | 19.5250 |

### What the certificates establish

- **Six points.** Individual limits imply at least 120.418107 kWh unmet.
  Shared capacity adds 9.187447 kWh, bringing that minimum to 129.605553.
  LST's 506.476181 kWh and 981.277922 CU meet the respective rational
  bounds exactly. On these offers there is zero room to improve either
  its delivery or its undiscounted reward, even with future data.
  Both projected traces missed by 0.001775 kWh and 0.008313 CU.
  The individual table and differences are rounded independently.
- **PriceAware.** Joint planning prevents the controlled failure in E.
  On the six-point day, the feasible LST trace proves 23.5125 additional
  kWh could be served. The matching upper bound proves that is the whole
  hindsight delivery gap. Its bill rises 29.70 CU, saving 117.5625 CU
  in penalties and improving reward by 87.8625 CU. The triple-intensity
  trace similarly gains 5.225 kWh for 6.60 CU more. The two-point
  default optimum gains 0.021273 kWh at about 0.013436 CU extra.
  The one- and three-point economic optima match PriceAware's service
  and bill. None of the five economic optima demonstrated both strictly
  greater delivery and lower expenditure than PriceAware. These
  comparisons do not isolate the effect of future knowledge.
- **Completion.** At six points the projected schedules completed eight
  sessions and the economic incumbent completed seven. EDF completed
  nine while delivering less. A separate one-step test with three slots,
  an 11 kW grid and requests of 0.1, 0.1 and 2.6125 kWh proves the
  distinction. Maximum energy serves the large request alone. Splitting
  5.5 kW each across the first two completes two while delivering only
  0.2 kWh. No completion optimum is claimed for the development days.
- **Gap attribution.** The one- and three-point cost gaps are entirely
  relaxation gaps. Fractional reservations can place more energy in
  cheap intervals. At two points, 1.676283 of 1.769212 CU is intrinsic
  to the relaxation. Exact search improves the incumbent by 0.092929 CU.
  Of the 0.252676 kWh energy gap, 0.231404 kWh is physically unavoidable
  and 0.021273 kWh recoverable. The exact schedules replace the eight-way
  incumbent for both final best-known values in this case. At six points
  and triple intensity both incumbent gaps close. No development optimum
  remains unknown for these two objectives. A size or budget stop with
  an open bound would remain unresolved, as demonstrated by M.

## Complexity and performance

Let $V=2+T+n$ for $n$ admitted vehicles, $A=2n+T+\sum_i |W_i|$
original arcs and $B$ augmentations. Graph construction takes $O(V+A)$.
Each Bellman–Ford pass scans at most $2A$ residual directions. Solving
and checking cost $O((B+1)VA)$ arithmetic operations with $O(V+A)$
graph storage. The dense allocation output uses $O(nT)$ space.
Rational bit lengths and the number of augmentations depend on inputs.

With $N$ chargers, $M$ permanent vectors and at most $F$ feasible
commands, projection scoring costs $O(T(n+M+FN))$ plus station execution.
The station mask itself can require $O(MN)$ work per boundary. Recording
also retains those masks. For $S$ expanded DP states, conservative search
time is $O(SM(N+T))$ including suffix ID copies, plus precomputation
of active sets and commands. Cached suffixes require $O(S(N+T))$ space.
The number of reachable states can grow rapidly. Enumeration is bounded.

Measurements are single preliminary wall-clock observations using
`perf_counter` on CPython 3.12.13, Apple Silicon. No dedicated warm-up
or repeats for these measurements. Problem construction includes the
idle replay, excluding offer generation. Flow solve includes audit and
decoding. Projection includes simulator steps, and replay separately
constructs and records a fresh station. DP search includes setup and
excludes its verification replays. HTML and disk writes are excluded.

| Case | Objective | Nodes | Arcs | Augmentations | Reverse traversals |
| --- | --- | ---: | ---: | ---: | ---: |
| 1x1 | economic | 99 | 127 | 12 | 0 |
| 1x1 | energy | 99 | 127 | 12 | 0 |
| 2x1 | economic | 102 | 188 | 61 | 5 |
| 2x1 | energy | 102 | 188 | 61 | 5 |
| 3x1 | economic | 102 | 188 | 64 | 4 |
| 3x1 | energy | 102 | 188 | 64 | 4 |
| 6x1 | economic | 116 | 411 | 222 | 31 |
| 6x1 | energy | 116 | 411 | 224 | 34 |
| 2x3 | economic | 107 | 245 | 88 | 21 |
| 2x3 | energy | 107 | 245 | 86 | 16 |

| Case | Objective | Build graph ms | Solve ms | Project ms | Replay ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1x1 | economic | 0.2461 | 1.1805 | 1.5778 | 1.2447 |
| 1x1 | energy | 0.1295 | 1.0570 | 1.5170 | 1.2517 |
| 2x1 | economic | 0.3259 | 6.0370 | 2.6562 | 1.6560 |
| 2x1 | energy | 0.1762 | 5.2418 | 2.5927 | 1.6537 |
| 3x1 | economic | 0.3124 | 6.5535 | 3.4545 | 2.4223 |
| 3x1 | energy | 0.1975 | 5.8132 | 3.5154 | 2.5154 |
| 6x1 | economic | 0.4895 | 49.4412 | 40.2951 | 26.6604 |
| 6x1 | energy | 0.3652 | 48.5916 | 40.5103 | 26.8739 |
| 2x3 | economic | 0.3961 | 13.2640 | 3.4692 | 1.9571 |
| 2x3 | energy | 0.2430 | 11.1044 | 3.4271 | 2.0173 |

| Case | Problem ms | DP ms | States | Transitions |
| --- | ---: | ---: | ---: | ---: |
| 1x1 | 1.242 | 16.552 | 636 | 1740 |
| 2x1 | 1.738 | 232.395 | 5083 | 26941 |
| 3x1 | 2.479 | 334.908 | 5361 | 36912 |
| 6x1 | 27.915 | unsupported | 0 | 0 |
| 2x3 | 4.320 | 476.990 | 8648 | 48750 |

Controlled case searches expanded 1–7 states. Completed cases took
approximately 0.058–0.378 ms. These timings are machine-dependent.

## Reproduction and limitations

Run from the repository root with a fresh destination.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_offline.py --output results/demonstrations/offline_reference_seed42_replay
```

The original run is under `results/demonstrations/offline_reference_seed42/`.
See [test responsibilities](../tests/README.md#privileged-offline-optimization).

- `bounds.csv` retains the eight-way incumbents, final best values,
  exact sources, physical bounds, reward intervals and gap measures.
- `online.csv` and `offline.csv` separate policy outcomes from projected
  or exact schedules. `schedules.csv` gives IDs and requests for all
  48 traces. Each of 18 offline bundles contains the established HTML,
  CSV and JSON [report formats](SIMULATION_DEMONSTRATION.md#output-layout-and-schemas).
- `solver.csv` records flow diagnostics. `relaxed_allocations.csv` lists
  each eligible pair and records shortage once at the last eligible row.
  Fractions preserve exact quantities. These rows are never simulator
  commands. `reference_cases.csv` records A–N including the budget stop.
- `day_timing.csv`, `flow_timing.csv` and `exact_timing.csv` separate
  runtime observations. Blank cells indicate unavailable values.

At Step 3.8 all 183 tests passed. The previous 2,880 actions, 780 numerical values
and 115 prior artifact hashes were unchanged. Independent replay checks
reconciled the new recordings, summaries, six chart datasets per report,
flow exports and objective intervals. All 115 new non-timing files
reproduced byte for byte with unchanged working-tree provenance.
The Step 3.8 replay checks did not assess browser appearance. The
project owner subsequently provided visual acceptance for Phase 3.

The matched seed and synthetic inputs support verification only. Results
give no independent-day uncertainty estimates, online superiority claims
or final comparable-service thresholds. Privileged information, fixed
occupancy, tariff assumptions, clipping at midnight, discrete levels and
fixed efficiency all limit interpretation outside these instances.
