# Intelligent EV charging as a finite-horizon MDP

**Phase 1 complete.** The team approved the station capacities (§4), feasible actions (§7), energy transitions and daily terminal boundary (§8), reward and finite-horizon objective (§§9–10), and charging and power measurement conventions (§§12–13). The initial discount and shortage weight are configurable. Section 16 records deferred decisions. The course supplies the theory and reporting requirements (§17). Numerical examples check the model's arithmetic.

## 1. Motivation

A cheap interval can arrive too late for an early departure. Even if every customer has enough time individually, several customers can need the same limited station capacity. Scheduling therefore couples today's action to both future costs and future service.

## 2. Research question and hypotheses

Can reinforcement learning schedule heterogeneous EV demands under time-varying tariffs, shared capacity and stochastic arrivals at lower electricity cost and comparable service to traditional online scheduling?

| Hypothesis to test | Evidence that would distinguish the outcomes |
| --- | --- |
| RL can shift energy to cheaper intervals at comparable service. | Compare paired daily bills against immediate charging and earliest-departure-first under identical information. Prespecify a service-equivalence margin before examining test results. |
| Scheduling affects completion and energy fulfillment under contention. | Report both the share of customers reaching target and the share of requested battery energy delivered. A policy can improve one at the expense of the other. |
| Schedules can differ in peak power under the same hard cap. | Measure actual peak kW and how often the cap binds, including cases in which all policies reach the same peak. |
| A trained policy can retain service on unseen days. | Evaluate frozen policies on fresh seeds; report separately any shift in arrival intensity, dwell times or tariffs and specify what information is shared. |
| Agent choice affects learning speed, stability and final performance. | Compare learning curves versus interactions and wall time, variation over independent training seeds, and held-out service and cost at a matched budget. |

## 3. Physical charging fundamentals

Power (kW) is a rate. Grid-side energy (kWh) is power integrated over time in hours. For constant efficiency $\eta$, one grid kWh adds $\eta$ battery kWh; the remainder is charging loss. A battery of usable capacity $C$ kWh and fractional state of charge $x$ stores $Cx$ kWh. Thus a change in SoC is delivered **battery** kWh divided by $C$. The tariff applies to **grid** kWh.

## 4. Initial model settings

| Quantity | Initial setting |
| --- | --- |
| Day and interval | 24 h, $\Delta=0.25$ h, $H=96$ decisions |
| Charger and efficiency | 11 kW maximum grid input per point; $\eta=0.95$ |
| Final station | Six points, 33 kW shared charging capacity |
| Vehicle | $C\in[40,100]$ kWh, arrival SoC in $[0.10,0.60]$, initial requested target 0.80 |
| Command levels | 0, 5.5, 11 kW per point |
| Price | Synthetic deterministic time-of-day schedule in cost units (CU) per grid kWh; propose bounded nonnegative tariffs |
| Arrivals | Stochastic batches conditioned on time; no overnight sessions or queue |
| Objective parameters | Approved configurable defaults: $\lambda=5$ CU per unfulfilled battery kWh and $\gamma=1.0$ per interval |

CU is an experimental accounting unit. Ranges specify admissible values, not sampling distributions.

| Environment | Chargers $N$ | Approved grid cap $K$ (kW) | Purpose |
| --- | ---: | ---: | --- |
| Level 1 | 1 | 11 | Validate single-vehicle timing, energy balance and small tabular learning problems. |
| Level 2 | 2 or 3 | 11 or 16.5 respectively | Two full-power commands already compete. The cap admits half of aggregate nameplate power. |
| Level 3 | 6 | 33 | Preserve the same half-capacity ratio while increasing concurrency and heterogeneity. |

## 5. Formal decision process

Let $M=(\mathcal S,\mathcal A,p,r,\gamma)$ for a fixed scenario configuration. Decision epochs are $t=0,\ldots,H-1$; interval $t$ is $[t\Delta,(t+1)\Delta)$. Time is included in $\mathcal S$ (§6). The joint command alphabet $\mathcal A$ is restricted to $\mathcal A(s)$ (§7). The transition kernel $p$ is defined by the charging and arrival rules (§8). The immediate reward $r(s,a,s')=R_{t+1}$ is given in §9, and $\gamma\in[0,1]$ weights future rewards. An online policy $\pi_t(a\mid o_t)$ assigns probability only to feasible actions. The initial law starts with empty points and applies the time-zero arrival law before the first observation. There is a single terminal state at $H$ with value zero and no decision.

## 6. State, observation and table key

Use ordered physical points $i=1,\ldots,N$. At a decision epoch the full modeled state is

$$s_t=(t,c_t,K_t,v_{1,t},\ldots,v_{N,t}).$$

$c_t$ is the current tariff and $K_t\ge0$ is the grid power available for charging before allocation (constant $K$ within each initial level). Record occupancy explicitly. A vacant point has occupancy zero and no vehicle fields. An occupied point has occupancy one and the following fields:

| Symbol | Meaning and range |
| --- | --- |
| $C_i$ | Usable battery capacity in kWh, strictly positive; initial range in §4 |
| $x_{i,t},z_i$ | Current and requested target SoC fractions in $[0,1]$ |
| $e_{i,t}=C_i\max(0,z_i-x_{i,t})$ | Remaining requested battery energy in $[0,C_i]$ kWh |
| $h_{i,t}=d_i-t$ | Remaining chargeable intervals, integer $1,\ldots,H-t$; $d_i$ is the declared departure boundary |
| $L_i$ | Effective grid-input limit in kW, between 0 and 11 initially; use the smaller vehicle/point rating when both apply |

The proposed raw observation $o_t$ exposes this vector, with a mask distinguishing empty slots from connected vehicles at target. The fixed configuration and deterministic tariff schedule are equally available to all online methods. A tabular key $b(o_t)$ may group continuous SoC, demand or dwell time into bins. Compute the action mask from the exact operational fields. Report the bins, mask information, and which features each learner uses. Cumulative accounting, session identifiers and seeds belong to simulator bookkeeping; the policy cannot inspect the event generator or a future event trace.

## 7. Actions and validation

A centralized command $a=(a_1,\ldots,a_N)$ has $3^N$ unconstrained possibilities. At $s$, require each $a_i\in\{0,5.5,11\}$ kW, $0\le a_i\le L_i$ for occupied points, $a_i=0$ on vacant or satisfied points, and $\sum_i a_i\le K_t$. These conditions define $\mathcal A(s)$ and always admit the idle vector. Mask infeasible commands for greedy selection, exploration, and next-state TD targets. The simulator independently checks the original command before advancing time or changing energy; an invalid command raises a validation error.

The cap reserves **requested** power for this interval. A partly filled battery can draw less. Spare capacity from an early completion is left unused until the next decision. Allowing mid-interval reallocation would change the action model.

## 8. Transition dynamics and event order

1. Observe the station after all admissions at boundary $t$.
2. Select and validate one command against $\mathcal A(s_t)$.
3. For each occupied point deliver grid energy $g_{i,t}=\min(a_i\Delta,e_{i,t}/\eta)$ and battery energy $b_{i,t}=\eta g_{i,t}$ (both kWh). Empty points contribute zero. Stored energy becomes $C_i x_{i,t}+b_{i,t}$, SoC becomes $x_i^+=x_{i,t}+b_{i,t}/C_i$, and demand becomes $e_i^+=e_{i,t}-b_{i,t}$. This includes an arrival above target with zero demand and unchanged SoC.
4. Account for interval electricity cost $k_t=c_t\sum_i g_{i,t}$ in CU.
5. At boundary $t+1$, remove every vehicle with $h_{i,t}=1$, logging its post-charge shortage. Let $u_t=\sum_{i:h_{i,t}=1} e_i^+$ over occupied points (battery kWh). Decrement the remaining interval count for each survivor. A satisfied vehicle still holds its point until its declared departure.
6. For $t+1<H$, draw the next offered batch, including requested demand and deadlines for **all** offers. Proposed tie rule: use a fixed exogenous batch order and assign each arrival to the lowest-index free point. Record all overflow as rejected. At $H$ close the day after departures; generate no next-day arrivals.
7. Return $R_{t+1}$ and the next observation (terminal indicator at $H$). A vehicle admitted at $t+1$ first charges in that next interval.

Formally, let $W_j$ be the ordered batch of vehicle attributes and departure boundaries offered at $j$, with conditional law $q_j$ independent of actions and past history given time under the initial proposal. Let $F(s,a,w)$ denote steps 3–7. For any measurable set of states $B$,

$$p(B\mid s,a)=\int \mathbf1\{F(s,a,w)\in B\}\,q_{t+1}(dw).$$

Use a fixed empty batch for $q_H$. Within a batch the attributes may be correlated. Admission applies after generation. Generate or replay the same offered stream for paired policies. Each offered session arriving at $j$ has integer $j<d\le H$; Phase 2 must define a day-conditioned duration law. Reject invalid scenario input with an overnight deadline before the run. Every admitted vehicle still present at $H-1$ receives its final interval and its residual is charged once at $H$.

## 9. Reward and its incentives

$$R_{t+1}=-k_t-\lambda u_t.$$

The penalty represents an experimental trade-off. With one departure, no competing demand and $\gamma=1$, an extra attainable battery kWh costs $c_t/\eta$ CU and avoids $\lambda$ CU in shortage. If $c_t/\eta>\lambda$, leaving demand unmet can improve return. A very large $\lambda$ can instead obscure tariff savings. Penalties received only at departure also make early scheduling decisions harder to learn from.

A sum of shortfalls can hide one customer bearing the entire loss. Report per-session shortfall distributions alongside aggregate service. A lower bill can follow from delivering less energy. Compare costs at prespecified comparable service. Rejected offers incur no direct reward penalty and retain zero delivered energy in all-offer service metrics. With fixed admissions, exogenous arrivals, and release only at departure, rejection counts are policy-independent on a paired trace. An admission-control or early-release extension would require reconsidering this incentive. The hard cap limits peak power; within the cap the reward assigns no separate price to peaks.

## 10. Objective, values and terminal handling

Define $G_t=\sum_{k=t}^{H-1}\gamma^{k-t}R_{k+1}$. Optimize $\max_\pi \mathbb E_\pi[G_0]$ over the initial state, arrivals and any policy randomness. At $\gamma=1$ this is equivalent to minimizing expected daily electricity cost plus $\lambda$ times expected total departure shortage. Candidate sensitivity values 0.95, 0.99, 0.995 and 1.0 are **per interval**; discounting changes the scheduling objective and downweights late shortages. Always report undiscounted service and billing metrics.

$V_t^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]$ and $Q_t^\pi(s,a)$ additionally conditions on taking $a$. With $V_H^*=0$, finite backward induction gives

$$V_t^*(s)=\max_{a\in\mathcal A(s)}\mathbb E[R_{t+1}+\gamma V_{t+1}^*(S_{t+1})\mid s,a].$$

At true termination the TD target is just the final reward including shortage. At an ordinary transition Q-learning uses the best feasible next action value; SARSA uses the value of the feasible next action actually sampled from its policy. An externally interrupted day needs a separate truncation flag. Finite backward induction at $\gamma=1$ uses the known terminal boundary; the strict discounted contraction and infinite-horizon convergence argument from Lecture 4 requires $\gamma<1$. Neither supplies an empirical convergence guarantee for aggregated tables or DQN.

## 11. Markov property and fair information

For fixed known schedules and independently generated time-conditioned batches, the conditional law of the next state and reward given history and action depends only on $s_t,a_t$. Time selects the tariff and arrival law; occupancy, demand, limits and declared deadlines determine delivery, departures, and available slots. Future draws can be unknown even when this law is Markov. If a latent day type influences several arrivals, or grid headroom has memory, include a sufficient predictive state or describe partial observability and a history/belief observation. Withheld future realizations stay private even when pre-sampled for reproducibility.

Aggregation needs its own proof: states sharing a bin would need compatible actions, rewards and transition probabilities into every next bin. For example, 0.1 and 1.0 battery kWh left in the same bin produce different costs for the same final top-up and different shortages when idle. A feasible-action mask alone cannot resolve that difference. All online baselines and agents receive the same operational inputs, known schedules and forecasts. Label any comparator with realized future arrivals as offline.

## 12. Physical and operational constraints

For $\Delta>0$, $C_i>0$, $0<\eta\le1$, the minimum in §8 gives $0\le g_{i,t}\le a_i\Delta$ and $0\le b_{i,t}\le e_{i,t}$. Thus $e_i^+\ge0$ and $x_i^+\le\max(x_{i,t},z_i)\le1$. The conservation check is $g_{i,t}=b_{i,t}+(1-\eta)g_{i,t}$. These bounds also hold for a final top-up smaller than a nominal discrete level.

Each point draws its requested power from the interval start until the target or interval end, then draws zero. For $a_i>0$ the on-duration is $\tau_i=g_{i,t}/a_i$ hours. Set $\tau_i=0$ for idle or empty points. At offset $0\le v<\Delta$ the station draws $P_t(v)=\sum_i a_i\mathbf1\{v<\tau_i\}$ kW. Record the instantaneous station peak and the actual mean power for each interval, $\sum_i g_{i,t}/\Delta$ kW. Both are bounded by $\sum_i a_i\le K_t$.

## 13. Evaluation metrics and feasibility reference

Compute the following per complete day. Let $J$ be all offers, $A$ admitted sessions and $D=J\setminus A$ rejected sessions. For each offer $j$, let $E_j$ be requested battery kWh at arrival, $B_j$ its total delivered battery kWh (zero for a rejection), and $U_j=E_j-B_j$. Log demand for rejected offers too. Let $g_t=\sum_i g_{i,t}$ and $b_t=\sum_i b_{i,t}$. Sums over no events are zero. A zero denominator gives **NA**; report its frequency. Report counts with ratios, and label pooling across days versus averaging daily values. Set numerical tolerances before testing.

| Measure | Definition and unit |
| --- | --- |
| Total electricity cost | $K_{\rm bill}=\sum_t c_t g_t$ CU/day |
| Grid energy; delivered energy | $\sum_t g_t$ grid kWh/day and $\sum_t b_t=\sum_{j\in A}B_j$ battery kWh/day |
| Cost per delivered kWh | $K_{\rm bill}/\sum_t b_t$ CU per battery kWh |
| Charging completion | For $X=A$ and $X=J$, count admitted sessions in $X$ with $U_j\le\epsilon_E$ divided by the number of sessions in $X$ (fraction). Rejections count as unserved even if an extension permits zero-demand offers. $\epsilon_E$ is a numerical tolerance in battery kWh. |
| Energy fulfillment | $\sum_{j\in X}B_j/\sum_{j\in X}E_j$ for each population $X$ (fraction, demand-weighted) |
| Unfulfilled energy | $\sum_{j\in A}U_j=\sum_t u_t$ battery kWh; all-offer shortage adds $\sum_{j\in D}E_j$. Only the admitted term enters the reward. |
| Rejections | Number of rejected offers; rejection rate = that count divided by all offers (fraction) |
| Actual charging power | Record $g_t/\Delta$ kW for each interval. Report both its daily maximum $\max_t g_t/\Delta$ and the daily instantaneous peak $\max_{t,v}P_t(v)$ under §12, in kW. Both peaks are zero on an idle day. |
| Capacity violations | Count intervals with $\max_v P_t(v)>K_t+\epsilon_P$ and divide by $H$ for the interval fraction. Also report worst excess $\max_{t,v}(P_t(v)-K_t)_+$ kW, where $(y)_+=\max(y,0)$ and $\epsilon_P$ is the kW tolerance. Log rejected invalid commands separately. |
| Cumulative return | $G_0$ from §10 in CU per episode with the reported $\gamma,\lambda$ |
| Training and inference time | Per training seed, elapsed monotonic wall-clock seconds from training start through the last update, including rollouts. Report tuning time separately. Inference time = total timed observation-to-action seconds (including mask/selection, excluding simulator advance) divided by decisions, in s/decision. Record hardware, software, warm-up and timing boundaries. |

Pair online methods on the same held-out offers, tariffs and station limits. Keep test days separate from training and hyperparameter selection. Estimate uncertainty over independent days and training runs, respecting shared scenarios and repeated measurements of the same policy. Select the service margin, aggregation and uncertainty method before final evaluation.

**Small-instance offline reference.** Fix the offers, tie rule, admissions and dwell periods from one day. Enumerate feasible joint schedules or use exact finite-horizon optimization with the same discrete levels, capping rule, and deadlines. First minimize admitted shortage $\sum_{j\in A}U_j$; denote the certified optimum by $U^*$. Next minimize the bill among schedules attaining $U^*$. For a policy with shortage $U^\pi$, $U^*$ is unavoidable under these modeled constraints and $U^\pi-U^*\ge0$ is the scheduling gap relative to hindsight. That gap can include the cost of missing future information. For cost comparisons at another service level, constrain shortage to at most $U^\pi$ (add completion constraints if matching that metric). To bound reward directly, solve the same weighted objective as the agent. A continuous relaxation or incomplete search must be labeled with its bound or optimality gap. Report rejected demand separately. This reference sees future offers; ordinary online baselines do not.

## 14. Worked examples and boundary checks

Take three occupied 11 kW points with at least 16.5 kW available, $\Delta=0.25$, $\eta=0.95$, $c_t=0.60$ CU/grid kWh, and $\lambda=5$ CU/battery kWh. Only EV 1 departs at the next boundary.

| EV | Initial demand (battery kWh) | Command (kW) | Grid kWh | Battery kWh | Residual battery kWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 11 | 2.75 | 2.6125 | 0.3875 |
| 2 | 20 | 5.5 | 1.375 | 1.30625 | 18.69375 |
| 3 | 15 | 0 | 0 | 0 | 15 |

Grid energy totals 4.125 kWh, battery energy totals 3.91875 kWh, and loss is 0.20625 kWh. The bill is $0.60\times4.125=2.475$ CU. Only the departing 0.3875 kWh enters the penalty, $5\times0.3875=1.9375$ CU. The reward is **−4.4125 CU**. The two active requests together draw 16.5 kW, which exceeds the two-point station's 11 kW cap.

| Boundary case | Required outcome |
| --- | --- |
| Empty station | Only the all-zero action is feasible. Cost, delivery, and departure shortage are zero; next-boundary arrivals may still occur. |
| Zero power | With 3 kWh remaining, delivery is zero and 3 kWh carries forward. If this is the last interval, the shortage penalty is 15 CU. |
| Already at target | Positive power is masked; the occupied point consumes zero and stays reserved through departure. |
| Target reached mid-interval | With 1 battery kWh left and an 11 kW request, grid energy is $1/0.95=20/19$ kWh, battery gain is 1 kWh, and residual is zero. Mean draw is $80/19$ kW; instantaneous on-power is 11 kW. |
| Excess command | Two 11 kW requests on an 11 kW station fail validation before any updates, even if both batteries are almost full. |
| Unfinished departure | EV 1 above contributes 0.3875 battery kWh once; remove it after billing the interval. |
| Full station and new arrivals | With all six points occupied and no departure, one offer is rejected. With one simultaneous departure, its slot is first released and one new offer is admitted. |
| Final interval | At $t=95$, all connected vehicles have one interval left. Account for delivery, costs and all residuals, then terminate at 96 with no next action or bootstrap. |
| Physically infeasible request | An EV needing 4 battery kWh with one interval at 11 kW can receive at most 2.6125 kWh. At least 1.3875 kWh is unavoidable even alone. Competition can increase that minimum. |

## 15. Complexity and scalability

The raw joint alphabet grows from 3 actions at one point to 9, 27 and 729 at two, three and six. With all points occupied, positive demand and 11 kW individual limits, the respective caps in §4 leave **3, 6, 17 and 435** feasible commands. Counts follow by enumerating level indices 0, 1, 2 with index sum at most $K/5.5$. Occupancy and vehicle limits may reduce them further.

Even one point has infinitely many possible exact states if capacity or initial SoC is continuous. For fixed time-only tariff and cap, if one occupied point has $m$ distinct joint bin combinations, ordered station keys have at most $H(1+m)^N$ nonterminal combinations. The extra category is vacancy. A dense table also needs one value per action, up to $3^N$ per key. Many combinations are unreachable. Validate tabular Q-learning and SARSA first on small finite scenarios or explicitly approximate keys. Measure visited-key coverage, memory, learning curves, and run time before choosing features or a DQN. Approximation can share information across states; a DQN with one output per joint action still faces the action count above.

## 16. Limitations and deferred decisions

- Phase 2 must specify batch-count law by time; joint laws for capacity, arrival SoC, dwell/deadline and any vehicle power limits; within-batch correlations and order; and arrival-time rounding. Verify that generation conditions on the day boundary. The initial target is fixed.
- Choose the tariff values and time bands, scenario families, and any variations known at decision time. Hidden regimes or correlated arrivals may require more state. Fixed efficiency, piecewise-constant power, no taper, no queue, and synthetic inputs limit real-station interpretation.
- For learning and tuning, choose state discretization and aggregation and the hyperparameter search ranges. The discount sensitivity examples in §10 are candidates. The initial $\gamma$ and $\lambda$ are approved independently of any later search.
- For final evaluation, choose comparable-service thresholds, numerical tolerances, and the experimental protocol, including scenario splits and uncertainty estimates. The admission tie rule in §8 remains a proposal for simulation design.

## 17. Academic references

The following are local course PDFs under the ignored references directory. Slide numbers are one-based PDF pages. The EV scheduling assumptions and numerical settings come from the project team.

| Course source | Verified pages/slides | Use in this formulation |
| --- | --- | --- |
| Dr. Teddy Lazebnik, *Introduction to Reinforcement Learning Course – Final project* | pp. 1–3 | p. 1 requires states, actions, rewards, dynamics and objective; p. 2 covers justified methods, tuning, metrics and report; pp. 2–3 describe assessment and submission expectations. |
| Lecture 1, *Introduction* | 9–10, 16–21, 24–29, 37–39 | Agent–environment loop, reward hypothesis, returns, value, observability and policy |
| Lecture 2, *Exploration and exploitation* | 6, 16–19 | Exploration versus exploitation and epsilon-greedy selection; here exploration draws only feasible commands |
| Lecture 3, *MDPs and dynamic programming* | 5–8, 13–16, 19–22, 25–28 | Transition kernel, Markov condition, discounted return, policies, and Bellman equations |
| Lecture 4, *Theory of dynamic programming* | 7–9, 13–18 | Fixed points and discounted Bellman contraction; scope of convergence argument |
| Lecture 5, *Model-free prediction* | 20–25 | Sampled TD targets and bootstrapping |
| Lecture 6, *Model-free control* | 12–17, 20–23 | On-policy SARSA and off-policy Q-learning |
| Lecture 7, *Function approximation* | 5–8, 15–18, 23–24 | Limits of tabulation, feature representations and approximate action values |
| Lecture 8, *Deep reinforcement learning* | 11–13, 16–20 | Deep Q-learning, correlated data and target networks as possible future methods |
