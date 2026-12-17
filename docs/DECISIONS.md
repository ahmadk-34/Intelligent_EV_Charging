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
- Step 4.1 supplies a provisional partition. The final representation,
  hyperparameter search ranges and search budgets remain open.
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
Phase 3 implementation was complete at this checkpoint, before Phase 4.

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

## Step 4.1 — provisional tabular representation

Approved for experimental use. See the [mathematical foundations](TABULAR_REPRESENTATION.md)
for the partition, examples, lecture pages and size calculations.

- Use the one-point station and its public records to preserve the baseline
  information boundary. Keep the simulator and scalar wrapper unchanged.
- Start with exact interval time. An hour-based clock shares observations
  but hides time to a tariff change. Keep a configurable current price band.
- Bin battery kWh and remaining intervals. Retain the exact largest legal
  level and compute urgency before aggregation. Binning SoC alone would
  conflate different battery capacities. Distinguish parked completion
  from vacancy because the slot remains unavailable.
- Preserve permanent column IDs for each catalogue. Validate against the
  live mask for both directions of conversion. The one-point legal IDs
  form a prefix, but the shared station's joint mask may have gaps.
- One terminal sentinel has no actions. Multi-point encodings, table
  storage, learning algorithms and tuning are outside this step. The
  aliasing examples rule out assuming an exact aggregated MDP. Compare
  coverage, service and cost on development data before choosing bins.

## Step 4.2 — sparse action values and masked selection

Approved. The [derivation and examples](TABULAR_REPRESENTATION.md#step-42-action-values-and-masked-selection)
separate the course results from these implementation choices.

- Bind each table to a single encoder. Keep only written pairs so reads
  and policy decisions leave coverage counts unchanged. Dense storage
  remains a candidate if measured occupancy justifies its fixed cost.
- Default unseen entries to zero. Nonpositive returns make this optimistic
  for costly actions. Other finite initial estimates remain configurable.
- Keep raw assignment separate from eligibility. Recompute the legal
  row from the public snapshot for every comparison and draw. A terminal
  snapshot has no row and no decision.
- Explore over all feasible IDs, including maximizers. Split exploitation
  uniformly across exact ties to avoid favoring idle by catalogue order.
  Use a private seeded generator for replay. Rewinding on reset preserves
  estimates. Future training needs an explicit seed plan across episodes.
- Keep epsilon explicit and fixed per policy instance. No schedule,
  learning rule, convergence claim or performance comparison is approved
  by these checks.

## Step 4.3 — masked Q-learning

Approved. See [the derivation and diagnostic](TABULAR_REPRESENTATION.md#step-43-masked-q-learning).

- Start with a one-step model-free update. The station supplies a complete
  reward, including any departure penalty. A live target uses the highest
  legal successor estimate. This lets the behavior policy explore while
  the target remains greedy. True termination ends the return.
- Keep the updater separate from selection. The driver supplies the
  configured discount as a scalar to keep scenario details private.
  Require a positive learning rate up to one. Frozen evaluation calls
  only the policy, avoiding even an explicit write of a zero estimate.
- Validate each sample and finish all calculations before changing one
  pair. Preserve the pre-update maximum when adjacent clock times share
  a key. Return the arithmetic for inspection.
- Continue the behavior stream across diagnostic episodes. Repeating a
  scenario exercises previously written entries. The rates, seeds and
  repetition count are verification inputs. Training budgets, tuning,
  coverage requirements and evaluation protocols remain open.

## Step 4.4 — masked SARSA

Approved. The [on-policy derivation](TABULAR_REPRESENTATION.md#step-44-masked-sarsa)
explains why the behavior policy also supplies the target action.

- Preserve the approved Q-learning module and reuse its immutable
  `QUpdate` result. A separate SARSA component reads one legal successor
  estimate and returns the same four quantities for audit.
- Let the driver choose each successor before updating and carry the
  pending ID into execution. A second draw can change even a greedy
  command when two physical steps share a key. Require the pending ID
  on every live transition, including when the discount is zero.
- At the horizon require no next action. Use the supplied reward once.
  Validate both snapshots and all arithmetic before the single write.
- Keep a continuous behavior stream across diagnostic days. Record
  the sampled IDs and compare them against independent seeded replay.
  Evaluate with a separate greedy policy and no updates. These settings
  test sequencing and reproducibility. Scientific comparisons, GLIE
  schedules and training budgets remain open.

## Step 4.5 — shared training and frozen evaluation

Approved. See the [training protocol and smoke results](TRAINING.md)
and [mathematical rationale](TABULAR_REPRESENTATION.md#step-45-episodic-training-and-frozen-evaluation).

- Define the budget by the ordered scenario list so all empty days and
  repetitions are explicit. Reserve 0–9999 for development because the
  earlier arrival diagnostics used this range. Keep experimental pools
  empty until approval and validate disjoint membership before use.
- Give each run a fresh table, visit ledger and continuous behavior
  stream. Change epsilon in place once per episode. Keeping the two
  update orders explicit protects SARSA's pre-write choice.
- Keep frozen days separate and restart their independent tie stream
  at each checkpoint for matched replay. The extra evaluations must
  leave the training trajectory unchanged. Count unseen decisions
  relative to actual training visits, including explicit zero updates.
- Reuse the recorder's service definitions and physical audits for both
  modes. The development curves motivate reporting shortages beside
  costs. No schedule was selected by performance.
- Use versioned data-only JSON with an exact encoder and catalogue.
  Preserve explicit default entries and visits. Exact training resume
  would also need generator state and a defined continuation boundary.

## Step 4.6 — investigating declining frozen returns

Scientific review passed. The project owner confirmed Safari acceptance.
The [prospective design](TABULAR_STUDY.md) records
the hypotheses and the [results](TABULAR_RESULTS.md) preserve the negative
findings. These choices apply to this study only.

- Allocate disjoint experimental pools above 9999. Keep development
  replays separate. Pair scenario blocks, use independent behavior
  streams and restart the same tie stream for each validation batch.
- Use constant exploration for the budget curves. Decaying to the same
  endpoint at each budget would change behavior at earlier episodes.
- Screen rates and schedules first, then resolution and prior. This saves
  computation at the cost of missing possible interactions. Refit both
  finalists per algorithm on fresh blocks and rank by nominal reward.
  Keep service measures visible because lower bills can reflect inaction.
- Recommend coarse bins and α = 0.5 for both. Use linear ε and zero
  initialization for Q-learning, constant ε = 0.3 and −25 CU for SARSA.
  Both paired prior intervals span zero. Keep existing defaults unchanged.
- Reserve the final 256 IDs. Neither validation set is a final estimate.
  No seed, policy checkpoint or service threshold is approved for deployment.

## Step 4.7 — frozen one-point comparison

The [protocol](COMPARISON_PROTOCOL.md) preceded execution. See the
[evidence](COMPARISON_RESULTS.md) for review.

- Lock the ten Step 4.6 episode-2000 files by SHA-256. Preserve the five
  paired training blocks in every load. Selecting a favorable individual
  fit would bias the comparison. No tuning or training is allowed.
- Lock 40000–40287 for this comparison only. Reuse each realized day
  across policies. Keep all earlier roles separate, including the 256
  project-wide final-test IDs. No Phase 4 exclusivity was found for them.
- Resample days and matched training blocks as crossed units. Sharing
  days accounts for common traffic. Sharing block indices preserves the
  paired training inputs. Report the weak precision from only five fits.
- Require the two admitted service intervals to lie within ±2 percentage
  points before interpreting a smaller bill as comparable-service savings.
  This proposed research margin applies here only. It is neither a course
  requirement nor a calibrated customer preference.
- Attempt bounded discrete search on every open objective. One charger
  makes the search tractable. Keep separate proofs for maximum delivery
  and minimum penalized cost because their solutions may differ.

## Step 4.8 — final Phase 4 verification

Closes Phase 4. See the [summary](PHASE4_SUMMARY.md) and the
[Step 4.7 addenda](COMPARISON_RESULTS.md#post-experiment-addendum-a--theoretical-grounding).

- Correct two numeric transcription errors in the results document
  against the original records: the 0.5× Q-learning minus SARSA interval
  endpoint from −2.38 to −2.37, and the nominal Price-Aware grid energy
  from 47.20 to 47.19 kWh. A full sweep of 198 reported values found no
  other discrepancy. Neither correction changes any conclusion, and the
  second reflects that Price-Aware drew marginally less grid energy than
  Immediate, consistent with its 278 of 288 maximum-delivery days.
- Harden only `experiments/run_comparison.py`. Fit directories now use
  the zero-padded `fit_000` convention the study writes, and a loaded
  summary must carry the trial index requested. Confining the change to
  this one file is deliberate: the Step 4.6 manifest pins
  `run_tabular_study.py`, `tabular_design.py`, `tabular_measure.py` and
  every `src/` file, so editing any of them would invalidate the study
  audit and force re-running 11,040,000 learning updates.
- Preserve `results/demonstrations/tabular_step47` unchanged as the
  original Step 4.7 evidence, and publish the Step 4.8 re-run separately
  as `tabular_step47_verified`. The hardened file's digest is pinned in
  the original manifest, so the original directory can no longer be
  re-analyzed with the current tree. Equivalence is demonstrated instead:
  the decompressed daily records are byte-identical and every one of the
  2,532 differing values in `analysis.json` lies under the
  machine-dependent `selection_us_step` timer.
- Preserve `docs/COMPARISON_PROTOCOL.md` byte for byte so its pinned
  SHA-256 digest stays valid. Post-experiment theory and course-reference
  material goes in clearly labelled addenda to the results document, never
  into the preregistered methodology.
- Record in the results document and the HTML report that neither
  learner beat any deterministic baseline, that one charger leaves little
  economic headroom, that the four work-conserving baselines are one
  behavior, that the Q-learning initial value came from an inconclusive
  near-tie resolved deterministically rather than by randomization, that
  the 0.5× and 3× conditions are off-distribution transfer, and that
  multi-charger contention motivates further work without predicting its
  outcome.
- Cite the lecturer's convergence conditions rather than implying
  convergence. Lecture 6 pp. 15 and 23 require Robbins-Monro step sizes,
  which a constant α = 0.5 violates, and p. 17 notes a fixed ε is not
  GLIE. Both frozen settings are finite-budget empirical fits.

### Project-owner decisions at the Phase 4 checkpoint

Recorded after the owner approved the Phase 4 scientific and technical
verification and gave visual acceptance of the revised HTML report.

- **Reserve the 256 final-test scenario IDs for Phase 6.** The pool is
  `partitions().test`, drawn from the shuffled 10000–35399 block and
  spanning 10071–35353. It is now allocated exclusively to the
  project-wide held-out evaluation in Phase 6. No Phase 5 activity may
  read, generate or score these days. Earlier documents left the
  allocation open; this entry closes it.
- **Keep the ±2 percentage-point comparable-service margin as the
  historical Phase 4 value.** It stays exactly as preregistered in the
  [protocol](COMPARISON_PROTOCOL.md) so Step 4.7 remains interpretable
  as executed, and it is not retroactively changed. It remains an
  uncalibrated engineering tolerance: it rejected Price-Aware against
  Immediate, so it is strict enough to deny equivalence to a policy the
  project considers good.
- **Calibration of that margin must happen before the final held-out
  evaluation, not after.** Any revised margin must be justified and
  written down before any reserved final-test day is generated or
  scored, consistent with the
  [formulation](MDP_FORMULATION.md#13-evaluation-metrics-and-feasibility-reference)
  requirement to select the service margin, aggregation and uncertainty
  method before final evaluation. A margin chosen after seeing held-out
  outcomes would invalidate the comparison it is meant to support. The
  Phase 4 value carries no commitment to reuse.

## Step 5.1 — deep RL foundations and multi-charger features

Representation only. See the [foundations](DEEP_RL_FOUNDATIONS.md).

- Investigate approximation because a product table has exponentially
  many cells. Its six-point float64 bound is 361.15 EiB. The two-point
  row bound exceeds 192,000 updates by a factor of 45. Reachability is
  unmeasured for multiple points.
- Set the agent state to the current observation, with no recurrent
  carry, following Lecture 7 p. 7. The approved MDP argues the process is
  Markov in the full modeled state for fixed known schedules.
- Hand-build the features rather than learning a representation. The
  physics is known, and an auditable map keeps a negative Phase 5 result
  attributable between representation and algorithm. The cost is that the
  network cannot repair a feature we failed to supply.
- A full 11 kW interval supplies 2.6125 battery kWh. The Phase 4 default
  positive bin edges are 0.5, 1, 2, 4, 8 and 16 times this energy.
  The coarse fit uses 1, 4 and 8. Step 5.4A uses individually executable
  power for urgency. See the exclusive thresholds below.
- Emit ten exact zeros for a vacant point, and `occupied = satisfied = 1`
  with a positive `steps_left_norm` for a vehicle at target. Both leave
  only the idle command, but a satisfied vehicle still blocks its point
  until its declared departure, which the network must be able to see.
- Order charger blocks by ascending physical slot index. Arrivals fill
  the lowest free point, so the ordering is meaningful and deterministic.
  No permutation invariance is assumed, and none is implemented.
- Use the approved separate action-out networks with exact widths
  18/28/38/68 and 3/9/27/729 permanent outputs. ID 7 is (11, 5.5)
  at two points and (0, 0, 0, 0, 11, 5.5) at six. Keep padding for tests.
  Action-in could reduce output growth. The approved action-out design
  permits one-pass scoring but exposes each output to sparse direct
  supervision (Lecture 7 p. 24 and Lecture 8 p. 11).
- Enforce feasibility outside the approximator by driving infeasible
  scores to minus infinity before any maximization. No weight setting can
  then select an infeasible command. Keep per-vehicle and shared-grid
  causes separable so contention can be measured rather than assumed.
- Future DQN combines approximation, bootstrapping and off-policy
  learning. No general convergence guarantee applies (Lecture 7 p. 36
  and Lecture 8 p. 18).
- Preserve the historical Phase 4 directory-wide verifier. Use static
  dependency closures for Phase 5.

## Step 5.2 — network architecture and experimental provenance

Architecture only. See the [foundations](DEEP_RL_FOUNDATIONS.md).

- Keep the Phase 4 snapshot at `e608d873`. Strict verification needs
  the ignored study and verified comparison artifacts as well as the
  original revision. In the current tree verify all original hashes,
  compare scientific records and reproduce the analysis.
- Record future experiments by transitive import closure from declared
  entry modules rather than by directory glob, computed statically with
  `ast` so recording imports nothing and cannot execute project code.
  Report drift in four separate categories — changed, missing, newly
  required, environment — so a failure names what moved. A file added to
  the package and imported by nobody appears in none of them.
- Declare configs and inputs explicitly, because the closure pins source
  text and not behaviour. Phase 5 code must not reach modules through
  `importlib` with a computed name, which static analysis cannot see.
- Across the ten frozen fits, the union contains 642 distinct coarse
  keys out of an alphabet bound of 2,808 (22.86%). Reachability for
  multi-point tables remains unknown.
- Preserve the standard-library mathematical reference and historical
  environment. The numerical layers take vectors, while selection
  helpers import masking utilities from the feature module. Conditional
  acceleration approval is recorded below.
- Make the output layer affine with zero initial bias. Every reward here
  is at most zero, so the head must represent negative values; a
  non-negative output activation could not represent the function.
- Use He scaling for hidden ReLUs and inverse fan-in variance for tanh
  and affine outputs. Retain a linear control and configurable hidden
  sizes. Architecture hyperparameters have not been selected.
- Implement both squared error and Huber without selecting either. The
  shortage penalty of 5 CU per unmet battery kWh lands in a single
  interval at departure, so one transition can carry a 200 CU error while
  neighbours carry fractions of a CU; Huber caps that gradient at delta.
- Mask infeasible outputs before maximization and reject empty masks
  for selection. The numerical helper uses the lowest tied index.
  The policy uses the seeded uniform rule adopted in Step 5.3.
- Implement no optimiser in Step 5.2. The gradient interface returns
  per-parameter gradients, which is all SGD or Adam needs. Note that
  Adam's adaptive step does not restore the Robbins-Monro condition that
  Phase 4 already violated, so a Phase 5 result will again be a
  finite-budget empirical fit.
- Monitor large value estimates (Lecture 8 pp. 18 and 29). The empirical
  maximum penalized cost of 729.70 CU is only a scale reference. The
  Step 5.4A bounds below replace the original peak-tariff interpretation.

## Step 5.3 — experience replay infrastructure

Infrastructure only. See the [foundations](DEEP_RL_FOUNDATIONS.md).

- Use Phase 4's seeded uniform choice among exact feasible maxima.
  Seed 100 with idle actions and an initialized network produced zero
  ties in the four development trajectories. Trained tie rates are unknown.
- Give scenario generation, policy draws and replay separate RNG state.
  Seed assignment and independence limits appear below.
- Store feasibility masks as one integer with an explicit catalogue
  width, preserving exact semantics through a round-trip test. Measured
  saving at six points is 96.6%, from 5,928 bytes to 200.
- Validate every transition at construction and refuse an infeasible
  executed action, an empty current mask, mismatched widths, non-finite
  values, a boolean posing as an action ID, and any disagreement between
  the terminal flag and an empty successor mask in either direction.
- Copy caller sequences into tuples and packed integers so stored
  experience cannot be mutated through an external reference. Keep the
  replay module's import closure empty of other project modules, so no
  simulator or scenario object can enter storage even by accident.
- Bind a buffer to one station shape on its first transition so a
  one-point and a six-point representation can never mix in a batch.
- Sample uniformly without replacement within a mini-batch. Defer
  prioritised replay, which needs importance weights to stay unbiased
  and would add a confound before a baseline exists. Record that uniform
  sampling under-draws the departure-penalty transitions that carry the
  largest learning signal.
- Expose capacity and warm-up as validated parameters without selecting
  values, since neither is fixed by theory and both are experiments.
- Experience replay may mix older policies. The proposed greedy
  bootstrap may also differ from the behavior policy even without replay.
- The original pre-hardening six-point timing projected 28.1 hours per
  2,000-day fit. The audit projected 28.50 hours. At 120 full fits that
  is 142.52 days, versus 68.29 days at the historical mixed budget of
  115,000 experimental days. These are serial projections (§17.3).

## Step 5.4A — handover corrections and regression checks

The project owner approved the audit and separate station-specific
networks. See the [mathematical derivations](DEEP_RL_FOUNDATIONS.md).

- Preserve all feature widths. Version `station/2` uses the largest
  catalogue level within the point, vehicle and grid limits with the
  other points idle. For positive demand, zero capability means blocked.
  At positive capability compare demand to the energy available in all
  remaining intervals and after waiting one interval. Strict excess
  means infeasible first, then must charge, otherwise can wait. Equality
  is sufficient. Validate public observations against the exact joint
  mask before scoring. Empty two- and six-point padded inputs can coincide.
- Reject nonfinite parameters, intermediate values, gradients and loss
  results. Keep the hand-derived standard-library network independently
  usable. Do not infer convergence from gradient agreement.
- Validate replay batches atomically. Retain declared dimensions on
  clear. Future imports must match the full encoder and catalogue
  identity recorded in the fit manifest (§14.3).
- Pin regular parent package initializers and declared files. Interpreter,
  system, architecture and declared distribution mismatches block replay.
  Git metadata differences are informational. Test edits are confined
  to temporary packages.
- Keep matched scenario IDs in a separate allocation. Derive five
  role-specific seeds with `phase5_seeds` (§15). Isolated generator
  state alone cannot establish statistical independence.
- For the default synthetic generator at most 24 admissions per point
  can request up to 70 kWh each. Shortage is bounded by 1,680N kWh.
  For grid cap K, the fixed schedule bounds the bill by 14.4K CU.
  A full day at the maximum price would instead give 28.8K CU (§7.7).
- The owner approved a future isolated `.venv-torch/` backend subject to
  equivalence verification. No package version is selected. Preserve
  `.venv` and defer installation until separately authorized. Compare
  CPU weights, predictions, gradients, masked decisions and repeated
  execution at prespecified tolerances. Report failures before any use
  in experiments. Treat MPS as a separate possible investigation.

## Step 5.4B — isolated tensor environment

- Step 5.4A is approved. The owner authorized PyTorch and its required
  dependencies in the ignored `.venv-torch/` only. The original default
  environment stays dependency-free. The optional extra pins 2.15.0.
  A CPython 3.12 macOS arm64 wheel lock pins all ten distributions and
  their hashes. Both diagnostic manifests verify package versions.
- Use one CPU thread and float64 as the initial numerical reference.
  The [environment study](PYTORCH_ENVIRONMENT.md) found float32 MPS
  functional but slower on these synchronized small calls. MPS lacks
  float64 here. More CPU threads also increased some update costs.
  Timing evidence alone cannot validate parameter or gradient equivalence.
- Step 5.4B is ready for review. Keep the Python implementation intact.
  Step 5.4C would verify explicitly shared weights, gradients and masked
  decisions before any deep control implementation or training.

## Step 5.4C — optional accelerated action-value network

- Step 5.4B is approved. Step 5.4C is ready for review. Use CPU float64
  with the exact station layouts, affine head and Python initializer.
  Copy parameters into independent storage to preserve orientation and
  remove differences in RNG algorithms from the comparison. Keep the
  Python network unchanged as the independent reference.
- Require versioned parameter JSON with a trusted expected architecture.
  Preserve the approved feature and catalogue order. A future fitted
  model also needs a verified manifest for source, settings and identity.
- Compute fixed-target half-square or Huber terms only at feasible
  selected IDs and average over rows. Leave the future loss choice open.
- Preserve exact seeded uniform tie-breaking. Return close lower scores
  for review without promoting them. A tiny tanh case changes the exact
  maximizer set within numerical tolerance. [Section 20](DEEP_RL_FOUNDATIONS.md#20--step-54c--cpu-tensor-implementation)
  records the counterexample and all 12 initial comparisons. Defer
  scientific use pending the separate Step 5.4D audit. No control
  algorithm or training choice is approved by these checks.

## Step 5.4D — Independent backend audit

Preserve exact maxima and seeded draws. The approved combined float64
tolerance applies to direct numerical comparisons. Treat finite differences
as a separate estimator and reject ReLU region changes. The bounded audit
passed and permits masked control development.
See [verification and limitations](BACKEND_EQUIVALENCE.md).

## Step 5.4E — Masked DQN

Count warm-up and update frequency in stored decisions. Count target
copies in completed optimizer steps. Never send terminal states through
bootstrap inference. Use the existing fixed reward and exact masks.
Neither loss nor optimizer has been selected by performance.
See [verification and limitations](DEEP_CONTROL.md).

## Step 5.4F — Station integration

Use the same physical and service audits as the tabular evaluation.
Separate learner timing, simulation and logging from setup. The
six-point estimate is conditional on batch 16 and one update per
four decisions. No long run or tuning is authorized here.
See [verification and limitations](DEEP_CONTROL.md).

## Step 5.5 — Masked Double DQN

Use Lecture 8 p. 20 with the same frozen copy schedule and architecture
as DQN. Separate online exact-tie draws during bootstrap from behavior
to avoid shifting exploration. Correlated networks can still be biased.
See [verification and limitations](DEEP_CONTROL.md).

## Step 5.6 — Reproducible deep pilots

Keep training, validation and development IDs separate by construction.
Restore JSON policies in an evaluator with no learner. Anchor recorded
files to a separately retained SHA-256 digest. Rebuild training state by
replaying the ordered prefix. Retire the pilot fixtures from independent
performance claims. No pilot result determines future settings.
See [verification and limitations](DEEP_TRAINING.md).

## Step 5.7A — Development diagnosis and prospective design

Steps 5.4D–5.6 are technically approved. Preserve the four pilot records
and their consumed days. Measure shortage sampling on actual replay
batches, distinguish forced idle from avoidable idle, and compare
one-factor probes on matched development days. Keep the known terminal
decision separate from claims about multistep learning. The
[diagnostic record](DEEP_DIAGNOSTICS.md) shows sparse saturated feedback,
partial recovery and regressions. Retain the physical model and reward.
Use verified fit-level restart from seed. Frozen weights support scoring
only. The short process comparison supports budgeting serially.

The [proposed study](DEEP_RL_STUDY.md) limits combinations and keeps a
fixed anchor so algorithm effects can be examined separately from
setting selection. Prefer balanced screening with repeated training and
fresh confirmation, subject to approval. A smaller budget reduces seed
coverage. The larger tier includes six-charger selection. No tier,
winning configuration or Phase 6 equivalence margin is approved here.
Preserve the historical service rule and keep the final reserve sealed.

## Step 5.7B — Balanced approval and numerical stop

The project owner approved Step 5.7A and the balanced design. Freeze
[the protocol](DEEP_RL_STUDY.md) and the conditional jobs before opening
each partition. After all 112 screening fits, Double DQN C06 exceeded
the 100000 absolute Q limit on day 418 in its second two-charger
finalist repetition. The [stop record](DEEP_STUDY_STOP.md) preserves
all scores, completed finalist outcomes and limitations. Treat this
as a scientific failure. No automatic replacement, exclusion, retry,
threshold change or promotion is permitted. The remaining design
requires review. The original defaults, service rule and withheld
partitions remain unchanged.

## Steps 5.7B and 5.8 — Owner-approved continuation and evidence lock

On 17 December 2026 the project owner approved the [post-observation
amendment](DEEP_AMENDMENT_APPROVAL.md) following [forensic review](DEEP_STABILITY.md).
The [original study](DEEP_RL_STUDY.md) and failed C06 attempt stay intact.
Bind the approval, original tree, forensic digests and loaded sources in
a separate continuation manifest. Use the same production updates,
daily numerical guards and original assignments. Retain losslessly
compressed per-update diagnostics to stay within the aggregate byte cap.
A numerical breach terminates that fit and disqualifies a finalist pair.
An integrity violation would halt the study. No replacement, reclassification
or retry. Retain the one historical reconstruction outside statistical
counts and inside compute and storage accounting.

Require three successful complete repetitions at each finalist size,
finite accounting, no violations, verified restoration and positive
delivery per size. Applying the unchanged score selected C01 for both
algorithms. Keep C00 as the fixed comparison. After confirmation, withhold
incomplete paired estimates and show only labeled survivor descriptions
for affected methods. The [results](DEEP_RESULTS.md) retain every failure.
The primary remains unresolved. Conditioning on stability can bias
selection and leaves unequal candidate counts. Choosing a new primary,
pooling partial blocks or tuning on confirmation would undermine the
original comparison. The historical service check remains descriptive.
No transfer to the reserved pool, final equivalence margin or scientific
acceptance follows from this checkpoint.
