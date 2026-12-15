# Charging station interface

## 1. Responsibilities

[ChargingStationEnv](../src/ev_charging/environment/station.py) executes
the [finite-horizon MDP](MDP_FORMULATION.md) for a fixed ordered list of
vehicle offers and a published tariff. It owns physical slots, feasibility,
metering, events and reward. The caller constructs the scenario and supplies
commands. [Vehicle](../src/ev_charging/environment/vehicle.py) owns battery
physics. All four reviewed station sizes use this engine.

## 2. Public API and a complete episode

Run this example from the repository root with `PYTHONPATH=src` and the
project interpreter. The independent random choices are verification inputs.

```python
from random import Random

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

config = SimulationConfig.for_station(2)
offers = ArrivalModel().generate(config)
prices = generate_prices(config)
env = ChargingStationEnv(config, offers, prices)

public = env.public_info
state = env.reset()
inputs = Random("interface-check")
done = False
while not done:
    valid_ids = [j for j, ok in enumerate(state.action_mask) if ok]
    index = inputs.choice(valid_ids)
    state, reward, done, diagnostics = env.step_index(index)

assert state.step == len(public.prices_per_kwh)
assert len(env.session_results) == len(offers)
print(env.metrics)
```

| Station API | Meaning |
| --- | --- |
| `ChargingStationEnv(config, sessions, prices)` | Validate and copy session specifications and exactly one finite nonnegative price per step. Initialize the first boundary. |
| `public_info`, `observation` | Frozen public settings and current decision snapshot. |
| `reset()` | Replay the initial boundary and return a fresh observation. |
| `action_space`, `action_mask`, `feasible_actions` | Permanent tuples, current Boolean flags, and legal tuples. |
| `action_from_index(j)`, `action_index(a)` | Convert between permanent ID and tuple in either direction. |
| `step(a)`, `step_index(j)` | Execute one validated interval. Both return `(next_observation, reward, terminated, info)`. |
| `current_step`, `terminated` | Clock boundary and true horizon status. |
| `config`, `metrics`, `session_results` | Driver access to the full configuration, cumulative station totals and finalized service records. |

For example, on two occupied points with both vehicles able to draw 11 kW,
`step_index(4)` and `step((5.5, 5.5))` produce identical transitions from
the same initial state. Calling both in sequence advances two intervals.
[SingleChargerEnv](../src/ev_charging/environment/single_charger.py) retains
its scalar commands, single vehicle field and detached metric copies.

## 3. Observation fields and units

`StationObservation` contains immutable values and tuples.

| Field | Semantics |
| --- | --- |
| `step` | Zero-based decision interval t, or H at termination. |
| `price_per_kwh` | Current CU per grid kWh, or None at H. |
| `grid_capacity_kw` | Station limit on simultaneous requested grid kW. |
| `slots` | Fixed physical order. None is vacant. A satisfied vehicle retains its position. |
| `action_mask` | One Boolean per permanent ID. |
| `feasible_actions` | Currently executable joint kW tuples in permanent order. |

Each occupied slot is a frozen `VehicleObservation`. `capacity_kwh` is usable
battery capacity. `current_soc` and `target_soc` are fractions in [0, 1].
`remaining_demand_kwh` is nonnegative battery energy. `remaining_steps`
includes the current chargeable interval. `power_limit_kw` is the smaller
of point and vehicle power limits. State aggregation is deferred to Phase 4.

## 4. Published information and hidden scenario data

An online decision receives only the current observation and the frozen
`PublicStationInfo` record. The driver supplies identical fields to every
competitor. `prices_per_kwh` covers the whole episode, including future
tariffs. **Every supplied sequence, including a manual one, is treated as
published in advance.** Do not use this contract for a hidden price process
without reviewing the information model first.

The other public fields are `action_space`, `step_hours`,
`charging_efficiency`, `charger_power_limit_kw` and `grid_capacity_kw`.
Step 3.7 also publishes `shortage_penalty` in CU per unmet battery kWh.
This fixed objective coefficient lets every policy price residual demand.
The station passes the configured value explicitly. The trailing field
defaults to the simulation default for legacy six-argument constructors.
The number of slots and schedule length determine station size and horizon.
Never encode future vehicle realizations in public fields.

Keep the environment, its bound methods, `config` (contains the seed),
offer list, generation and evaluation RNGs, IDs, diagnostics, service
records and offline schedules in the driver. Python attribute privacy is
a convention. Enforce the scientific boundary through the objects passed
to decision code, review of its inputs and tests comparing indistinguishable
histories. Never provide a callback that captures the environment. Future
learners may use observed transitions and scalar rewards for updates.

## 5. Joint actions and stable indices

One coordinate per fixed slot specifies requested grid kW. For L configured
levels and N slots, the Cartesian product contains Lᴺ tuples. The last
coordinate varies fastest. Each base-L digit gives the level position for
one slot. For two default chargers the full mapping is

| ID | Tuple (kW) | ID | Tuple (kW) | ID | Tuple (kW) |
| ---: | --- | ---: | --- | ---: | --- |
| 0 | (0, 0) | 3 | (5.5, 0) | 6 | (11, 0) |
| 1 | (0, 5.5) | 4 | (5.5, 5.5) | 7 | (11, 5.5) |
| 2 | (0, 11) | 5 | (5.5, 11) | 8 | (11, 11) |

Conversion describes identity even for masked vectors and after termination.
Only built-in integer IDs from zero through Lᴺ − 1 are accepted. Negative
indices, Booleans, floats and out-of-range IDs raise `ValueError`.
`_validate_levels` checks tuple length, numeric types and configured levels
for encoding and physical validation. Encoding uses tuple lookup in the
permanent space. Decoding directly indexes that tuple.

## 6. Action masks

`state.action_mask[j]` controls whether `public.action_space[j]` is available.
A position in `state.feasible_actions` is temporary. Never store it as a
permanent ID. A live idle-only state has bit zero true and all others false.
At H all bits are false and the feasible tuple is empty.

`step_index` decodes the ID and delegates to `step`. The engine rechecks
the complete request against live limits before any delivery, even when
a caller used an earlier mask. Positive power on an empty or satisfied
point, exceeding a vehicle rating or exceeding the shared grid cap raises
`ValueError` without advancing the episode. An early finish cannot justify
an excessive command.

## 7. Lifecycle

1. Generate or supply an ordered scenario. Construct the engine.
2. Use `reset()` to restore boundary zero, including time-zero admissions
   and rejections. Prior energy, accounting and service history are cleared.
   Any new time-zero records belong to the fresh episode.
3. Select a feasible permanent ID or tuple from current public inputs.
4. Execute exactly one command and consume the returned next observation.
   Continue while the returned terminal flag is false.
5. Read the final metrics and session results. Save these immutable values
   before resetting. Existing snapshots remain valid.
6. Reset for the same offers and tariff or construct a new engine for a
   new scenario. Independent engines reconstruct their own vehicles.

All positive draws start together. A vehicle stops at target, with no
mid-interval reassignment. After billing the interval, release departures,
then admit arrivals in scenario order to the lowest vacant slots. No queue
or early release exists. Identical offers therefore have identical admission,
slot and departure outcomes under different feasible schedules.

## 8. Reward and termination

For grid consumption g in kWh, price c in CU/grid kWh, and the sum D of
post-charge battery deficits departing now, reward is −cg − λD CU. Charge
each shortage exactly once. Rejected demand is measured separately.
The final interval permits charging before final departures. The next
state at H has zero continuation value. A further valid command raises
`RuntimeError` until reset. No time-limit truncation flag is needed for
this true finite horizon.

## 9. Diagnostics and operational metrics

`StationStepInfo` contains interval energy, bill, penalty, instantaneous
and average kW, old slot readings, new admissions and rejections. Use
`SlotInfo.departed` to associate an ending shortage with the old occupant.
`StationMetrics` tracks cumulative grid kWh, battery gain, loss, cost,
admitted and rejected counts and demand, completed and departed sessions,
departure shortage, power peaks and undiscounted reward. A discounted
learning return must be computed separately when γ differs from one.

`session_results` contains one immutable `SessionResult` per rejected or
departed offer. It includes the ID, slot (None for rejection), boundaries,
requested, delivered and unmet battery kWh. Pending occupants enter this
collection only on departure. Preserve both admitted and all-offer service
denominators for evaluation.

## 10. Reproducibility

Use separate random streams for scenarios, verification actions and later
learning. Record software versions, settings, seeds and the action mapping.
Future training should draw independent scenarios from the training split.
Tune on separate validation scenarios. Freeze settings and replay identical
held-out offers, tariff and order for final paired comparisons. Development
seeds are verification inputs. Final experimental splits remain open.

## 11. Tests and invariants

See [test commands](../tests/README.md). At each boundary, let B be
cumulative battery gain, U admitted departure shortage, P pending demand
on active slots and J rejected demand, all in battery kWh. Then

- admitted requested energy = B + U + P,
- all requested energy seen so far = B + U + P + J,
- admissions = departures + current occupants.

At H, P and occupancy equal zero. Each offer must have one final outcome.
The checks also cover grid energy = B + losses, cumulative reward =
−bill − λU, and average kW ≤ instantaneous kW ≤ requested kW ≤ cap.
Stored energy cannot decrease or exceed capacity. An above-target arrival
retains its initial energy. Verification uses 1e−12 absolute and relative
tolerances for floating-point comparisons, with exact action membership,
counts and identifiers. These arithmetic tolerances are independent of
future scientific service thresholds.

## 12. Known limitations

Explicit masks check up to Lᴺ tuples each boundary. Six default slots
require 729 entries. Reverse lookup scans the permanent tuple. Profile
representative workloads before optimizing. Timing depends on hardware
and scenario composition. Synthetic rates, fixed efficiency, no queue and
midnight clipping limit interpretation. Finite stress testing increases
confidence without proving correctness for all inputs.

## 13. Guidance for future baselines and learners

Provide the same observation and public settings to each decision method.
Use permanent IDs and the live mask for exploration, exploitation and
nonterminal next-state targets. Never bootstrap at H. Log the exact features
and any later aggregation. Keep diagnostic data out of the decision path.
Report rejections independently of charging choices, since scheduling alone
cannot change admission under these rules. Label any comparator with
future offers as an offline reference.
