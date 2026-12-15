# Architectural decisions and research assumptions

| Adopted decision | Alternative considered | Justification |
| --- | --- | --- |
| Keep importable code in `src/ev_charging/` and tests outside the package. | Put the package directly at the repository root. | The source layout makes the import path explicit and keeps study files outside package discovery. |
| Declare project metadata and setuptools package discovery in `pyproject.toml`. Use a command-local source path for development checks. | Install the project in editable mode now. | The initial import uses only Python's standard library. The build backend is a build-time declaration for future packaging. |
| Target the Python 3.12 series and record CPython 3.12.13 as the development interpreter. | Promise compatibility across multiple minor versions. | The four students can reproduce the verified environment. Broader interpreter support can follow compatibility testing. |
| Keep configs, experiment protocols, tests, and docs in separate top-level directories. Add implementation modules when their behavior is approved. | Create all anticipated components up front. | Configuration files describe inputs, experiment records describe comparisons, and tests check correctness. Each can evolve independently. |

## Boundaries for later implementation

The simulator will own physical transitions and charging constraints. Baselines
and RL agents will choose actions using the available observations. Training
will update agents, and evaluation will measure frozen policies on shared
scenarios. Scientific plots and the GUI will consume recorded trajectories
and metrics so that a displayed electricity bill agrees with the evaluation.

## Open scientific decisions

- Steps 2.4 and 2.5 supply proposed synthetic defaults. The tariff and vehicle
  distributions to use for scientific comparisons remain open.
- The learning and tuning phases will choose state discretization and
  aggregation, hyperparameter search ranges, and search budgets.
- Comparable-service thresholds and final experimental protocols remain open,
  including scenario splits, statistical units, and uncertainty estimates.

For future decisions, record the phase, decision status, alternatives,
rationale, and any evidence that would prompt reconsideration.

## Approved Phase 1 mathematical decisions

The team approved the following decisions at the Phase 1 checkpoint. The
[mathematical formulation](MDP_FORMULATION.md) gives their equations and boundary cases.

| Approved initial model | Justification |
| --- | --- |
| For 1, 2, 3 and 6 points use grid caps of 11, 11, 16.5 and 33 kW, respectively. | One point isolates vehicle physics. Larger stations expose allocation decisions under a binding shared limit. |
| Retain discrete feasible-action constraints, action masking, and independent validation against requested power. Retain the target-capped grid-energy, battery-energy, SoC and remaining-demand equations. | Reserving requested power respects the grid cap. Billing actual grid input and counting battery gain separately accounts for losses. |
| Deliver constant requested power until target or interval end. Record both instantaneous peak and interval-average draw. | A short top-up can draw the full command while averaging much less over a quarter-hour. |
| Generate only within-day deadlines, allow delivery throughout the last eligible interval, and assess each departure shortage once after delivery. | The day closes with every admitted session accounted for, including departures at the terminal boundary. |
| Retain the finite-horizon expected-return objective and reward of negative electricity cost minus weighted departure shortage. Start with configurable γ = 1.0 and λ = 5 CU per unfulfilled battery kWh. | Equal daily weighting preserves the total-cost interpretation. The shortage weight makes the service trade-off explicit. |

## Supporting design proposals

| Proposal | Alternative considered | Rationale |
| --- | --- | --- |
| Give all online policies the exact current station and known tariff schedule. | Expose the pre-sampled day or assume bins are Markov. | Realized future offers remain private. Aggregation can merge states with different feasible actions or rewards. |
| Compare small cases to a discrete offline minimum-shortage schedule. | Treat all unmet demand as algorithm error. | Deadlines and capacity can make some demand impossible. A hindsight optimum measures attainable service with extra information. |

## Phase 2 implementation decisions — configuration and vehicle

- `SimulationConfig` is an immutable run specification. Its default is the
  one-point station. Use `for_station(n)` to select a reviewed count and grid
  cap together. The regular constructor accepts explicit custom configurations.
  Changing only the count there leaves the grid cap at its field default.
  The scenario generator uses 42 as the development seed.
- Configuration times are hours and minutes. Divisibility uses their decimal
  representations so a fractional-minute step can tile an episode exactly.
  The action alphabet is an immutable, strictly increasing tuple starting
  at zero. Levels stay within the point rating. Grid headroom constrains
  feasibility later and may be zero. Discounts of zero or one are valid.
- Each session takes a nonblank identifier and an explicit episode horizon
  for validation. The caller owns identifier uniqueness and calls the vehicle
  once per eligible interval. Steps are integer boundaries, with arrival
  inclusive and departure exclusive. Remaining time is in chargeable steps.
- Session inputs are fixed by contract. The only evolving quantity is stored
  battery energy in kWh. SoC and demand are derived on access. A vehicle
  arriving at or above target keeps all its energy and draws zero. Its
  physical power rating is independent of any station's action alphabet.
- A charge returns grid input, battery gain, loss and positive-draw duration.
  A valid positive power request on a full vehicle draws zero in this
  physical model. The station must still enforce the MDP action mask,
  including zero commands for satisfied vehicles and shared grid limits.
- A capped top-up assigns the target energy directly, avoiding tiny
  rounding residuals. Unit checks use an absolute tolerance of 1e-12 for
  the worked energy balance. This arithmetic tolerance is independent of
  future experimental thresholds for comparable service.

## Step 2.3 — deterministic single-charger environment

The [single-charger module](../src/ev_charging/environment/single_charger.py)
implements the one-point case of the [MDP](MDP_FORMULATION.md), sections 6–13.

- Construct `SingleChargerEnv(config, sessions, prices)` with one charger, an
  ordered sequence of `Vehicle` specifications and exactly one nonnegative
  finite CU/grid-kWh price per interval. The environment copies the prices
  and reconstructs each specification from admission fields, checking unique
  IDs and deadlines against the configured horizon. This ignores any prior
  charging history on a caller's vehicle. Each replay charges fresh vehicles.
- `reset()` clears time and totals, processes boundary zero and returns an
  `Observation`. At every boundary, process departures first. Within a batch,
  take offers in supplied order, admit the first if vacant and reject all
  overflow without a queue. A satisfied vehicle retains its slot. This makes
  admission reproducible across policies on the same ordered offers.
- The read-only `config`, `current_step`, `terminated`, `observation` and
  `feasible_actions` properties support inspecting a decision without advancing
  time. `Observation` records step, current price, grid cap and feasible kW
  commands. Its optional `VehicleObservation` gives capacity, current and
  target SoC, remaining battery kWh, eligible intervals and the smaller of
  vehicle and point power limits. An empty slot has no vehicle. Snapshots
  omit identifiers and future offers. A predetermined trace can have hidden
  future dependencies, so these observations alone need not be Markov across
  different traces.
- `step(action)` takes a scalar kW command. The feasible tuple filters the
  configured alphabet (initially 0, 5.5, 11) against point, vehicle and grid
  limits before delivery. Empty and satisfied points allow only zero. Use
  exact membership for discrete commands. An invalid request raises
  `ValueError` before the state changes.
- For interval t, `Vehicle.charge()` supplies the `ChargeResult` energies
  and draw duration. Cost is the price at t times actual grid kWh. The
  clock advances to t + 1, and the departing vehicle's residual battery
  kWh enters shortage once. Process arrivals, then compute the negative
  sum of cost and weighted shortage. Rejections contribute to all-offer
  service accounting and carry no direct penalty.
- The return tuple is `(observation, reward, terminated, info)`. A learner
  can select from the next observation's feasible actions and use the
  terminal flag to stop bootstrapping. The terminal observation has no
  price or actions. A further step raises `RuntimeError` until reset.
  `StepInfo` identifies the just-served vehicle and interval, requested
  power, tariff, charge, post-charge demand, power measurements, cost,
  departure flag, shortage and penalty. Its admission and rejection IDs
  describe the new boundary. Keep these diagnostics separate from agent inputs.
- `metrics` returns a detached `EpisodeMetrics` snapshot. Sum grid input,
  battery gain and loss (kWh), bills and undiscounted rewards (CU).
  Instantaneous power equals the request during positive draw, zero otherwise.
  Interval-average kW equals actual grid kWh divided by interval hours.
  Keep the maximum of each. At the initial discount of 1, cumulative reward
  equals the episode return.
- Count admissions, departures, completions and rejections. Count a completed
  session at departure with residual at most 1e-12 battery kWh. Preserve the
  actual residual for billing the penalty and reporting unmet demand. Track
  requested battery kWh separately for admissions and rejections so both
  service denominators can be reconstructed. At termination, admitted demand
  equals battery gain plus departure shortage within floating-point precision.

The [station tests](../tests/test_single_charger.py) include a complete
six-interval example. The short horizon and supplied prices are verification
inputs. The tariff profile and session distributions for research remain open.

## Steps 2.4 and 2.5 — synthetic daily inputs

All prices, rates and vehicle distributions below are proposed synthetic
inputs for simulator verification. They have no empirical calibration.
They leave the [approved MDP](MDP_FORMULATION.md) and the environment's
manual input interface unchanged.

### Published tariff and independent offers

[Period](../src/ev_charging/environment/profiles.py) stores a constant
`value` on `[start_minute, end_minute)` in integer minutes after midnight.
Both profiles use `interval_values` to validate ordered, contiguous coverage
of the entire day, finite nonnegative values and exact step alignment.
A change at 17:00 applies to the interval starting at 17:00. Short episodes
use a midnight prefix. Reject episodes longer than a day or boundaries that
would require interpolating or averaging across intervals.

[generate_prices](../src/ev_charging/environment/tariffs.py) expands
`DEFAULT_TARIFF` or a supplied sequence into one price per step. The tariff
can be published in advance if every competing online policy has equal
access. The realized future vehicle offers remain private.

| Hours after midnight | CU per grid kWh | Quarter-hours |
| --- | ---: | ---: |
| [0, 6) | 0.30 | 24 |
| [6, 17) | 0.60 | 44 |
| [17, 21) | 1.20 | 16 |
| [21, 22) | 0.60 | 4 |
| [22, 24) | 0.30 | 8 |

The time average is (32 × 0.30 + 48 × 0.60 + 16 × 1.20) / 96 = 0.60
CU/kWh. A bill depends on actual grid energy in each interval.

[ArrivalModel](../src/ev_charging/environment/arrivals.py) takes a tuple of
`rates` (initially `DEFAULT_RATES`) and a nonnegative `demand_multiplier`
m (initially 1). Its `expected_counts(config)` returns the mean count
μₜ = rₜ × N × Δt × m, where rₜ is the per-point hourly offer rate,
N counts chargers and Δt is in hours. All offers for t arrive at its start.

| Hours | rₜ | Mean per 15 minutes per point at m = 1 | Expected offers per point |
| --- | ---: | ---: | ---: |
| [0, 6) | 0.025 | 0.00625 | 0.15 |
| [6, 10) | 0.25 | 0.0625 | 1.00 |
| [10, 16) | 0.10 | 0.025 | 0.60 |
| [16, 20) | 0.25 | 0.0625 | 1.00 |
| [20, 24) | 0.05 | 0.0125 | 0.20 |

For each interval, `_poisson` sums independent unit-rate exponential gaps
until their cumulative length exceeds μₜ. Count the events up to μₜ. For
exactly k events the joint density of their ordered times, including the
probability of no further event before μₜ, is exp(−μₜ). The ordered region
has volume μₜᵏ/k! by symmetry of the k-dimensional cube. Hence
the offer count Xₜ has P(Xₜ = k) = exp(−μₜ) μₜᵏ / k!, including
P(Xₜ = 0) = exp(−μₜ).
Each interval starts afresh. Independent Poisson counts add, so daily
mean and variance both equal 2.95 × N × m. At m = 1 the means are
2.95, 5.90, 8.85 and 17.70 for 1, 2, 3 and 6 points.

Zero means return zero directly. For positive rates and multipliers require
1e−12 ≤ μₜ ≤ 30 after scaling. The lower bound limits sensitivity to finite
random-number precision. The upper bound limits expected work to at most
31 exponential draws per interval. Counts themselves remain uncapped.
These are implementation limits for low rates.

### Session generation and replay

`generate(config)` returns fresh `Vehicle` instances in boundary and draw
order with sequential IDs starting at `EV-1` per scenario. No station state
or action enters generation. Keep simultaneous offers, impossible requests
and offers during occupancy. Only the environment decides admission.

- Draw uniformly from `capacities_kwh` (40 through 100 in steps of 10).
  Draw initial SoC uniformly between `min_soc` and `max_soc` (0.10–0.60).
  Use fixed `target_soc` (0.80). The vehicle derives requested battery kWh
  as capacity times the positive part of target minus initial SoC.
- Use the smaller of `max_power_kw` (11 kW) and the configured point rating.
- Convert `min_stay_minutes` and `max_stay_minutes` (60 and 480) to exact
  step counts. Draw an integer uniformly between them inclusive (4–32 at
  15 minutes). Departure is min(arrival + sampled stay, horizon). At least
  one interval remains. Clipping can create artificial urgency, a spike in
  midnight departures and unavoidable shortages for late arrivals.

The stochastic model assumes independent increments conditional on time
and fixed settings, with independent vehicle draws. The clock and current
physical state suffice under these assumptions. A realized day is a fixed
input for deterministic replay given the same actions. Keep seeds, future
sessions and diagnostic traces outside policy observations. Use a private
`Random(config.random_seed)` for counts and a second instance seeded with
`"vehicle:<seed>"` for attributes. Changing attribute draws leaves arrival
times unchanged. Give future agents their own streams. Record the Python
version, settings and multiple scenario seeds for scientific comparisons.

Independent draws omit occupancy feedback, correlated commute patterns
and day-to-day variation in the underlying rates. Linear scaling assumes
demand grows with station size. Boundary batching can create artificial
ties. Fixed targets, constant power limits and published prices simplify
vehicle behavior and price uncertainty. Revisit these assumptions before
generalizing to a real station.

### Reproducing the checks

From the repository root with CPython 3.12.13, run the unit suite and the
separate [daily count diagnostic](../tests/check_arrival_statistics.py).

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_arrival_statistics.py
```

The diagnostic's `main()` compares mean, sample variance and zero-offer
frequency over seeds 0–9999 with 2.95, 2.95 and exp(−2.95). It uses complete
generated offers before admission and has no statistical pass threshold.
The [integration tests](../tests/test_generated_scenario.py) run
`SingleChargerEnv(config, model.generate(config), generate_prices(config))`.
The `replay` helper cycles through 11, 5.5 and 0 kW from interval zero,
substituting zero when infeasible. It returns interval diagnostics for seed
42 at ordinary and triple demand. This signal exercises accounting only.
This particular check exercises the one-point interface.

## Step 2.6 — shared station environment

The [station module](../src/ev_charging/environment/station.py) implements
the [MDP](MDP_FORMULATION.md) for all four reviewed configurations. The
slot assignment rule was approved in Step 2.6. The energy equations,
daily horizon, reward, and configured grid caps are unchanged.

### One engine and two interfaces

`ChargingStationEnv(config, sessions, prices)` copies and validates the
ordered session specifications and price sequence once. Its `config`,
`current_step` and `terminated` properties describe the run and clock.
`reset()` clears totals and outcomes, fills a fresh list of N empty slots,
processes the time-zero batch and returns the initial observation.
`step(action)` returns the next observation, reward in CU, termination flag
and diagnostics. Both manual and generated inputs use the same path.

[SingleChargerEnv](../src/ev_charging/environment/single_charger.py)
requires one point and forwards a scalar p as `(p,)`. It translates
observations and interval diagnostics into the original scalar records
and returns a detached, editable `EpisodeMetrics` copy. This preserves
existing callers while keeping validation, transitions, event ordering
and accounting in one place. `Vehicle.charge` still owns all battery physics.

### State and joint actions

`observation` is a frozen `StationObservation` with step, current price,
grid capacity, an ordered tuple of slots, `action_mask` and
`feasible_actions`. The zero-based slot index identifies a physical point.
`None` means vacant. An occupied point has a frozen `VehicleObservation`
containing battery capacity, current and target SoC, remaining battery kWh,
eligible steps left and the smaller of vehicle and point kW ratings.
A satisfied occupant remains visible. The observation excludes IDs,
session results, future offers, random seeds and other simulator internals.
Learning-specific aggregation remains deferred.

- A `JointAction` is a tuple of N requested grid-side kW values in slot
  order. The immutable `action_space` is the Cartesian product of the
  configured levels in ascending order, with the last slot varying fastest.
  With L levels, the zero-based action ID is the base-L number whose digits
  are the level indices. For two points, (11, 0) always has ID 6 at the
  three default levels, even when infeasible.
- `_observe` builds a new snapshot per boundary. `action_mask[j]` flags
  feasibility of permanent ID j. `feasible_actions` returns the filtered
  vectors in the same order. Positions in this shorter tuple may change.
  At termination every flag is false, the feasible tuple is empty and
  there is no current price. Another step raises `RuntimeError`.
- `_validate` checks tuple shape, scalar types and exact membership in
  the configured finite, nonnegative levels. `_limits` sets vacant and
  satisfied points to zero. `_fits` checks each point and the sum against
  the shared grid cap. Both masking and validation use this rule. Validation
  recomputes limits from live vehicles before the first charge. A bad
  request raises `ValueError` with no partial delivery, repair or advance.

For full 11 kW-capable, unsatisfied stations, count level-index vectors
with digits 0, 1, 2 whose sum is at most grid capacity divided by 5.5.
The coefficients of (1 + x + x²)ᴺ through that budget sum to 3, 6, 17
and 435 for N = 1, 2, 3 and 6. Materializing the product and checking
the mask takes O(N Lᴺ) space for the vectors and O(N Lᴺ) work per
boundary in the worst case. Six points with three levels have 729 vectors.
Revisit enumeration before using many more points or finer power levels.

### Delivery, events and accounting

1. Reserve the entire valid command for the interval. `_charge` calls
   each connected vehicle once at the same start time and records its
   `ChargeResult`. A battery can stop early. Its unused capacity stays
   idle for the rest of the interval. The loop never reallocates power.
2. Sum actual grid energy, battery gain and loss separately. The bill is
   current price times total grid kWh. All positive draws start together,
   so the interval peak equals the sum of requests with positive delivery.
   The average is total grid kWh divided by interval hours. Both are
   bounded by the reserved power, even for short top-ups.
3. Advance the clock. `_departures` closes every session due now and frees
   its slot. The shortage D sums only their post-delivery battery deficits.
   The final eligible interval follows this same sequence before termination.
4. `_process_arrivals` assigns new offers in supplied order to the lowest
   free index, rejecting overflow without a queue. Survivors never move.
   A completed vehicle holds its slot through its deadline. Thus admission
   and rejection are independent of charging actions on a fixed trace.
   Input order can affect which simultaneous customers are served.
5. Reward is −bill − λD, including each departure once. Rejections enter
   service accounting separately. Frozen `StationMetrics` snapshots retain
   counts, admitted and rejected demand, metered energies, costs, unmet
   demand, both power maxima and cumulative undiscounted reward. A learning
   return with γ below one requires separate discounting.

`StationStepInfo.slots` holds one `SlotInfo` per old slot with ID, request,
meter readings, residual and departure indicator. The station diagnostics
also contain interval totals, penalty, new (index, ID) admissions and
rejected IDs. `_record_result` appends a frozen `SessionResult` at departure
or rejection, including boundary-zero rejections. `session_results` returns
these records in closure order with ID, assigned index (None for rejection),
declared boundaries, requested, delivered and unmet battery kWh. Rejected
energy is entirely unmet. For fairness analysis, separate these offers
from admitted shortages. These diagnostics stay outside policy inputs.

### Verification

The [station tests](../tests/test_station.py) use `offer` and `station`
to construct exact demands and short traces. They check the integer action
counts, reference transition, fractional top-up, atomic rejection against
a control and simultaneous slot replacement. The [day tests](../tests/test_station_days.py)
use `replay` to select feasible position t modulo the current number of
choices. This test signal depends on ordering and has no optimization goal.
`check_meters` reconciles interval power and energy. `check_service`
compares individual outcomes with totals and departure events.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/test_station_days.py
```

The second command runs `main()` for seed 42 at each station size and
again with two points and triple demand. `CASES` lists (size, multiplier).
Simultaneous charging counts intervals with at least two positive draws.
Contention counts intervals when all occupants with positive starting
demand could not charge together at their full 11 kW rating. Actual
capacity checks allow 1e−12 kW numerical roundoff. Request validation
uses the exact cap. An invalid command aborts the demonstration.
These runs check simulator behavior. Demand scales with point count,
so cross-size differences cannot isolate the effect of grid capacity.

## Steps 2.7 and 2.8 — policy inputs and verification

The [interface guide](ENVIRONMENT_INTERFACE.md) specifies the decision
inputs and driver responsibilities. Steps 2.7 and 2.8 were approved.

- Keep the station as the only transition engine. `action_from_index` and
  `action_index` convert permanent identities, including masked vectors.
  `step_index` delegates to the existing tuple `step`. A separate wrapper
  would add a second interface to maintain without changing the transition.
  Reverse conversion uses a linear tuple search to avoid a second index
  structure. The normal indexed execution path uses direct lookup.
- Give decision methods only the current snapshot and `PublicStationInfo`.
  All supplied prices, including manual ones, represent published schedules
  under the current MDP. This explicit allowlist keeps seeds and realized
  sessions with the driver. Review equal access when adding policy callers.
- Keep fast regression tests, seeded invariant checks, distribution checks
  and timing runs [separately reproducible](../tests/README.md). Compare
  each stress scenario with a second feasible trace to check that charging
  cannot alter admissions or departures. No-action-choice days remain in
  the totals and are counted separately.
- Measure warmed reset and indexed execution separately from generation,
  assertions and action selection. Explicit enumeration remains appropriate
  for these checks. Profile the six-point workload before scaling training.
  No timing thresholds or final research protocols have been set.

## Step 2.9 — recording and offline reports

The [demonstration guide](SIMULATION_DEMONSTRATION.md)
documents generation, file schemas, checks and limitations.

- Record the pre-charge observation and old-slot diagnostics together.
  Join final service records by arrival boundary to include reset events.
  Keep the next occupant separate, including on immediate slot reuse.
  Existing public interfaces suffice without changing the MDP.
- Use a dedicated action seed (7 in the demonstrations) to sample legal
  permanent IDs. Only the current observation and public settings reach
  the selector. Keep scenario and revision information in evaluation files.
- Produce CSV, JSON and offline HTML from one immutable recording. Keep
  full numeric precision in data files and use null for undefined ratios.
  Show both admitted and all-offer denominators. Explicit step plots and
  individual session paths preserve decision and vehicle boundaries.
- Ignore only local, regenerable demonstration bundles under
  `results/demonstrations/`. Refuse a nonempty output directory to preserve
  previous runs. Future scientific results need a separate archival policy.

## Step 2.10 — final simulator review

The review found that the exporter inferred the default tariff from the
presence of an arrival model. The recorder now groups actual consecutive
prices for both metadata and HTML. After the correction, all 18 files
from the original three demonstrations reproduced byte for byte.
The project owner approved all ten steps, completing Phase 2.
The [phase plan](PROJECT_PLAN.md) records the test and browser checks.

### Interpreting departure shortages

For the six-point demonstration (scenario seed 42, action seed 7, demand
multiplier 1), EV-15 occupied slot 3 over steps [75, 81), from 18:45 to
20:15. Its request was 45.657145 battery kWh. Six quarter-hours at the
full 11 kW grid-side limit and 95% efficiency can add at most
11 × 1.5 × 0.95 = 15.675 battery kWh. At least **29.982145 kWh** must
remain unmet even if the vehicle always receives its maximum power.
The recorded delivery was 2.6125 kWh and the recorded deficit was
43.044645 kWh. This deadline precedes midnight, so clipping did not
cause this particular constraint.

For later baseline comparisons, report this individual lower bound
separately from observed deficits. The extra 13.0625 kWh for EV-15
cannot be called avoidable station-wide without checking competing
requests. The [offline comparison](OFFLINE_OPTIMIZATION.md#what-the-certificates-establish)
preserves admissions, deadlines, power levels and shared capacity and
establishes the station-wide minimum shortage. Attribution to specific
vehicles requires checking their allocations. Report rejected demand separately.

## Steps 3.1 and 3.2 — online policy contract and random baseline

Approved. See the [policy guide](BASELINE_POLICIES.md)
for the mathematical rule, reference cases and development measurements.

- A structural `SchedulingPolicy` protocol describes reset and selection.
  This lets deterministic and stochastic policies use the same driver
  without a base-class hierarchy or a training API.
- The caller owns episode boundaries. It creates or resets the policy
  and passes its bound decision method to the existing recorder. The
  policy owns only its seed and private stream. Keep all hidden inputs
  with the driver. The current public fields suffice for random choice.
- Use one uniform draw over the ascending feasible permanent IDs on
  every live step. Sampling per slot can violate the shared capacity,
  and skipping singleton draws changes later seeded choices.
- Keep `VerificationInputs` as a callable adapter to `RandomPolicy`.
  This preserves existing demonstration callers and avoids two samplers.
  The Phase 2 traces retain their original role as verification data.
  A matched evaluation protocol and scientific comparisons remain open.

## Steps 3.3 and 3.4 — deterministic online allocation

Approved. See the [objectives and development
checks](BASELINE_POLICIES.md#deterministic-policies).

- Share mask validation across policies. Predict target-capped useful
  battery gains from public fields. A high request can be partly unused.
  Only the station executes transitions and independently enforces limits.
- Immediate Charging favors balanced gains on an interval throughput tie.
  This proposed secondary objective has no episode-level fairness guarantee.
  FCFS ranks useful gains by observed arrival and then admission order.
  Both minimize reserved power on a remaining tie, then permanent ID.
- Keep the observation schema unchanged. FCFS observes every boundary.
  Fixed stays reveal when an occupant leaves, even when its slot is
  immediately reused. Early release, changing deadlines or skipped
  observations would require revisiting this choice.
- Keep the original export defaults. Optional policy labels distinguish
  the three development reports without classifying deterministic decisions
  as manual inputs. Keep local bundles under the existing demonstration
  ignore rule and use a fresh directory for each run.
- Estimate a lower bound from each admitted vehicle's discrete power limit.
  Only a later joint analysis can account for competing requests. No
  offline solution or scientific performance ranking is inferred.

## Steps 3.5 and 3.6 — deadline-aware allocation

Approved. The [policy guide](BASELINE_POLICIES.md#deadline-aware-policies)
records definitions, reference calculations, development results and limitations.

- Share lexicographic gain scoring across FCFS, EDF and LST. Each policy
  supplies its own slot order. Only FCFS needs arrival history. Recheck
  previous IDs and meters whenever the common scoring function changes.
- EDF orders by remaining intervals. Slot order breaks deadline ties as
  an engineering choice. Discrete joint commands and partial charging
  limit comparisons with classical scheduling models.
- LST uses the largest feasible power per slot under the current mask.
  Any individually feasible request can be paired with idle elsewhere.
  Continuous hours preserve partial-interval flexibility. Use exact
  computed slack, remaining intervals and slot as a transitive sort key.
  Keep the existing relative tolerance for action scores separately.
- Keep negative slack and recompute it every boundary. Exclude unchargeable
  occupants only from LST priority. Monitor their normal service records.
  Analyze urgency after recording, outside policy inputs.
- Use separate development outputs and both Random and Immediate as
  reference columns. Energy, cost, completion and physical bounds answer
  different questions. Scenario splits and final comparisons remain open.

## Step 3.7 — price-aware scheduling

Approved. See the [objective and evidence](BASELINE_POLICIES.md#price-aware-scheduling).

- Publish the configured shortage penalty as one trailing public field.
  A default preserves existing constructors. Passing the full configuration
  would expose the scenario seed. A constant would misprice custom cases.
- Reuse LST's discrete maximum, public feasible commands, useful battery
  gains and deterministic score comparison. Leave station dynamics,
  admission and rewards unchanged.
- Price the current command exactly and sort future tariffs once per active
  slot per decision. Independent continuous allocations make the estimate
  easy to verify and avoid an optimization dependency. They can overbook
  future capacity. Keep that failure visible in Case J and the development
  traces. Recompute each step without reserving future power.
- Measure actual consumption by price after recording. Separate service,
  cost and reward across matched cases. The comparable-service criterion
  and final evaluation remain open.

## Step 3.8 — privileged offline references

Approved. See [derivations, certificates and measured
gaps](OFFLINE_OPTIMIZATION.md).

- Extract fixed slots through an idle station replay. Copy immutable
  session inputs and keep all hindsight information in evaluation code.
- Solve two rational flow problems. Shared delivered energy gives a
  stronger physical bound when individual limits miss contention. It can
  still overstate delivery under discrete power reservations.
- Check primal feasibility and residual optimality independently. Use
  round-trip decimal inputs and reconcile every selected schedule with
  the unchanged floating-point station. Fail closed on disagreement.
- Construct separate feasible projections. Preserve the best of those
  two and the six online traces for each objective before examining
  exact schedules. Record any improvement from exact search separately.
- Bound discrete dynamic programming by station size, horizon, states
  and transitions. Exact equality between a bound and a verified discrete
  schedule can establish optimality without running that search.
- Optimize undiscounted economics and service separately. Break exact
  delivery ties by lower bill. Completion and matched-service optimization
  remain separate questions. No final evaluation threshold was selected.

## Step 3.9 — exploratory development benchmark

Approved. The [frozen study design](BASELINE_BENCHMARK.md)
uses a separate policy seed stream, prespecified examples and bounded
search eligibility. These are development choices.

- Retain empty days, all stochastic trials and exact incumbent provenance.
  Use scenario means to avoid overweighting days with three Random runs.
  Keep pooled ratios and within-day variation separately.
- Compare paired days within families. The same seed identifiers recur
  across families, so raw counts across settings are descriptive only.
- Track exact certificates separately by objective. A feasible improvement
  proves a loss even with open bounds. An unresolved tie never earns a hit.
- Reuse the station, recorder, original optimization checks and daily
  reports. Time an additional independent flow audit without changing
  the solver. Keep the benchmark dashboard local and separate from the GUI.
- Preserve primary and repeat runs in different ignored directories.
  Performance on these days cannot set a final comparable-service threshold.

## Step 3.10 — final technical review

Approved. Final technical verification passed and the project owner
provided visual acceptance. All ten Phase 3 steps are approved.
Phase 3 implementation is complete. Phase 4 has not started.

- Reject floating-point certificate fields before computing flow balances.
  A manually supplied 1 plus 1e−20 rounded to 1 and previously passed
  conservation. Exact solver outputs already meet the stricter check.
  Changing a tolerance would still permit some inexact certificates.
- Preserve the original 240-day analysis. Report the 229 nonempty days
  as a [separate sensitivity check](BASELINE_BENCHMARK.md#empty-day-sensitivity)
  because an empty day matches both optima for every policy.
- Average unrounded daily shortage differences before rounding the
  reported result. Preserve all prior evidence and compare fresh runs
  with both original runs, including every executable schedule.
