"""Simultaneous discrete charging at fixed slots behind a shared grid cap."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import fsum, isfinite

from ev_charging.config import SimulationConfig
from ev_charging.environment.vehicle import ChargeResult, Vehicle


JointAction = tuple[float, ...]
# Only the completion count tolerates roundoff. Bill and penalize actual kWh.
COMPLETION_TOLERANCE_KWH = 1e-12


@dataclass(frozen=True, slots=True)
class PublicStationInfo:
    """Published settings, with shortage priced per unmet battery kWh."""

    prices_per_kwh: tuple[float, ...]
    action_space: tuple[JointAction, ...]
    step_hours: float
    charging_efficiency: float
    charger_power_limit_kw: float
    grid_capacity_kw: float
    shortage_penalty: float = SimulationConfig().shortage_penalty


@dataclass(frozen=True, slots=True)
class VehicleObservation:
    """Current physical state with fractional SoCs and eligible steps left."""

    capacity_kwh: float
    current_soc: float
    target_soc: float
    remaining_demand_kwh: float
    remaining_steps: int
    power_limit_kw: float


@dataclass(frozen=True, slots=True)
class StationObservation:
    """Current operational inputs. Slot position identifies the charger."""

    step: int
    price_per_kwh: float | None
    grid_capacity_kw: float
    slots: tuple[VehicleObservation | None, ...]
    action_mask: tuple[bool, ...]
    feasible_actions: tuple[JointAction, ...]


@dataclass(frozen=True, slots=True)
class SlotInfo:
    """One slot's interval meter and post-charge state before replacement."""

    vehicle_id: str | None
    requested_power_kw: float
    charge: ChargeResult
    remaining_demand_kwh: float
    departed: bool


@dataclass(frozen=True, slots=True)
class StationStepInfo:
    """Metered interval totals and events at its ending boundary.

    slots describes the old occupants. admissions contains (slot, ID) pairs
    for the next interval. Keep these diagnostics outside policy inputs.
    """

    step: int
    price_per_kwh: float
    slots: tuple[SlotInfo, ...]
    grid_energy_kwh: float
    battery_gain_kwh: float
    loss_kwh: float
    instantaneous_kw: float
    average_kw: float
    electricity_cost: float
    departure_shortage_kwh: float
    shortage_penalty: float
    admissions: tuple[tuple[int, str], ...]
    rejected_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SessionResult:
    """Final battery service in kWh. A missing slot indicates rejection."""

    vehicle_id: str
    slot: int | None
    arrival_step: int
    departure_step: int
    requested_kwh: float
    delivered_kwh: float
    unmet_kwh: float


@dataclass(frozen=True, slots=True)
class StationMetrics:
    """Running energy, service, peak power and CU totals since reset.

    Requested, delivered and unmet demand are battery-side kWh. Completed
    sessions are counted at departure. Cumulative reward is undiscounted.
    """

    grid_energy_kwh: float = 0.0
    battery_gain_kwh: float = 0.0
    loss_kwh: float = 0.0
    electricity_cost: float = 0.0
    admitted_requested_kwh: float = 0.0
    unmet_kwh: float = 0.0
    admitted: int = 0
    departed: int = 0
    completed: int = 0
    rejected: int = 0
    rejected_requested_kwh: float = 0.0
    peak_instantaneous_kw: float = 0.0
    peak_average_kw: float = 0.0
    cumulative_reward: float = 0.0


class ChargingStationEnv:
    """Replay offers with tuple or indexed commands and published prices.

    All supplied prices, including manual traces, are known in advance.
    Give online policies only public_info and the current observation.
    """

    def __init__(
        self,
        config: SimulationConfig,
        sessions: Sequence[Vehicle],
        prices: Sequence[float],
    ) -> None:
        self._config = config
        self._horizon = config.intervals_per_episode
        self._prices = tuple(prices)
        if len(self._prices) != self._horizon:
            raise ValueError("Supply exactly one price per episode interval")
        for price in self._prices:
            if (
                type(price) not in (int, float)
                or not isfinite(price)
                or price < 0
            ):
                raise ValueError("Prices must be finite and nonnegative")

        self._arrivals: dict[int, list[Vehicle]] = {}
        seen: set[str] = set()
        for session in sessions:
            if not isinstance(session, Vehicle):
                raise ValueError("Each session must be a Vehicle")
            # Re-run Vehicle validation against this episode's horizon.
            spec = replace(session, episode_intervals=self._horizon)
            if spec.vehicle_id in seen:
                raise ValueError("Vehicle identifiers must be unique")
            seen.add(spec.vehicle_id)
            self._arrivals.setdefault(spec.arrival_step, []).append(spec)
        self._actions = tuple(
            product(config.power_levels_kw, repeat=config.num_chargers)
        )
        self._public_info = PublicStationInfo(
            prices_per_kwh=self._prices,
            action_space=self._actions,
            step_hours=config.step_hours,
            charging_efficiency=config.charging_efficiency,
            charger_power_limit_kw=config.charger_power_limit_kw,
            grid_capacity_kw=config.grid_capacity_kw,
            shortage_penalty=config.shortage_penalty,
        )
        self.reset()

    @property
    def public_info(self) -> PublicStationInfo:
        """Return immutable public settings without seeds or scenario data."""
        return self._public_info

    @property
    def config(self) -> SimulationConfig:
        """Return the immutable episode configuration."""
        return self._config

    @property
    def current_step(self) -> int:
        """Zero-based interval index, equal to the horizon at termination."""
        return self._step

    @property
    def terminated(self) -> bool:
        """Whether the final departure boundary has been processed."""
        return self._step == self._horizon

    @property
    def metrics(self) -> StationMetrics:
        """Return immutable station totals since reset."""
        return self._metrics

    @property
    def session_results(self) -> tuple[SessionResult, ...]:
        """Return completed records for departed and rejected offers only."""
        return tuple(self._results)

    @property
    def action_space(self) -> tuple[JointAction, ...]:
        """All configured vectors in lexicographic order, last slot fastest."""
        return self._actions

    def action_from_index(self, index: int) -> JointAction:
        """Decode a permanent ID, independent of current feasibility."""
        if type(index) is not int or not 0 <= index < len(self._actions):
            raise ValueError("Expected a valid nonnegative integer action ID")
        return self._actions[index]

    def action_index(self, action: JointAction) -> int:
        """Encode a configured tuple, even if currently masked."""
        self._validate_levels(action)
        return self._actions.index(action)

    def step_index(
        self, index: int,
    ) -> tuple[StationObservation, float, bool, StationStepInfo]:
        """Decode a permanent ID and execute it through the joint step."""
        return self.step(self.action_from_index(index))

    @property
    def observation(self) -> StationObservation:
        """Return the immutable current decision boundary."""
        return self._observation

    @property
    def action_mask(self) -> tuple[bool, ...]:
        """Return one feasibility flag per permanent action index."""
        return self.observation.action_mask

    @property
    def feasible_actions(self) -> tuple[JointAction, ...]:
        """Return currently legal commands in fixed action-space order."""
        return self.observation.feasible_actions

    def reset(self) -> StationObservation:
        """Clear totals, process time-zero offers and return initial state."""
        self._step = 0
        self._slots: list[Vehicle | None] = [None] * self.config.num_chargers
        self._metrics = StationMetrics()
        self._results: list[SessionResult] = []
        self._process_arrivals()
        self._observation = self._observe()
        return self.observation

    def _record_result(self, v: Vehicle, slot: int | None) -> None:
        """Close an offer at departure or immediately upon rejection."""
        requested = v.requested_energy_kwh
        unmet = v.remaining_demand_kwh
        self._results.append(SessionResult(
            vehicle_id=v.vehicle_id,
            slot=slot,
            arrival_step=v.arrival_step,
            departure_step=v.departure_step,
            requested_kwh=requested,
            delivered_kwh=requested - unmet,
            unmet_kwh=unmet,
        ))

    def _process_arrivals(
        self,
    ) -> tuple[tuple[tuple[int, str], ...], tuple[str, ...]]:
        """Assign each offer to the lowest vacancy in scenario order."""
        admitted = []
        rejected = []
        free = (i for i, v in enumerate(self._slots) if v is None)
        for spec in self._arrivals.get(self._step, ()):
            slot = next(free, None)
            demand = spec.requested_energy_kwh
            m = self.metrics
            if slot is None:
                rejected.append(spec.vehicle_id)
                self._record_result(spec, None)
                self._metrics = replace(
                    m, rejected=m.rejected + 1,
                    rejected_requested_kwh=m.rejected_requested_kwh + demand,
                )
            else:
                self._slots[slot] = replace(
                    spec, episode_intervals=self._horizon
                )
                admitted.append((slot, spec.vehicle_id))
                self._metrics = replace(
                    m, admitted=m.admitted + 1,
                    admitted_requested_kwh=m.admitted_requested_kwh + demand,
                )
        return tuple(admitted), tuple(rejected)

    def _limits(self) -> tuple[float, ...]:
        """Bound each request independently of total station headroom."""
        return tuple(
            0.0 if v is None or v.target_reached
            else min(v.max_power_kw, self.config.charger_power_limit_kw)
            for v in self._slots
        )

    def _fits(self, action: JointAction, limits: tuple[float, ...]) -> bool:
        """Check a vector of configured levels against all physical limits."""
        return fsum(action) <= self.config.grid_capacity_kw and all(
            power <= limit for power, limit in zip(action, limits, strict=True)
        )

    def _observe(self) -> StationObservation:
        """Build a fresh snapshot and mask once per decision boundary."""
        slots = tuple(
            None if v is None else VehicleObservation(
                capacity_kwh=v.capacity_kwh,
                current_soc=v.current_soc,
                target_soc=v.target_soc,
                remaining_demand_kwh=v.remaining_demand_kwh,
                remaining_steps=v.remaining_steps(self._step),
                power_limit_kw=min(
                    v.max_power_kw, self.config.charger_power_limit_kw
                ),
            )
            for v in self._slots
        )
        limits = self._limits()
        mask = tuple(
            not self.terminated and self._fits(action, limits)
            for action in self._actions
        )
        price = None if self.terminated else self._prices[self._step]
        return StationObservation(
            step=self._step,
            price_per_kwh=price,
            grid_capacity_kw=self.config.grid_capacity_kw,
            slots=slots,
            action_mask=mask,
            feasible_actions=tuple(
                a for a, allowed in zip(self._actions, mask) if allowed
            ),
        )

    def _validate_levels(self, action: JointAction) -> None:
        """Check permanent alphabet membership without using the mask."""
        if type(action) is not tuple or len(action) != len(self._slots):
            raise ValueError("Supply a tuple with one kW request per slot")
        for power in action:
            # Membership in the validated alphabet implies finite and >= 0.
            if (
                type(power) not in (int, float)
                or power not in self.config.power_levels_kw
            ):
                raise ValueError("Each request must be a configured kW level")

    def _validate(self, action: JointAction) -> None:
        """Validate all components against live state before any delivery."""
        self._validate_levels(action)
        if not self._fits(action, self._limits()):
            raise ValueError("Infeasible slot or shared grid power request")

    def _charge(self, v: Vehicle | None, power: float) -> SlotInfo:
        """Apply a reserved command, retaining the old occupant's readings."""
        if v is None:
            return SlotInfo(None, power, ChargeResult(0, 0, 0, 0), 0.0, False)
        charge = v.charge(
            current_step=self._step,
            requested_power_kw=power,
            step_hours=self.config.step_hours,
            efficiency=self.config.charging_efficiency,
        )
        return SlotInfo(
            v.vehicle_id, power, charge, v.remaining_demand_kwh,
            v.departure_step == self._step + 1,
        )

    def _departures(self) -> float:
        """Release all due slots and return total post-charge shortage."""
        shortages = []
        for slot, v in enumerate(self._slots):
            if v is not None and v.departure_step == self._step:
                shortages.append(v.remaining_demand_kwh)
                self._record_result(v, slot)
                self._slots[slot] = None
        shortage = fsum(shortages)
        m = self.metrics
        completed = sum(k <= COMPLETION_TOLERANCE_KWH for k in shortages)
        self._metrics = replace(
            m,
            departed=m.departed + len(shortages),
            completed=m.completed + completed,
            unmet_kwh=m.unmet_kwh + shortage,
        )
        return shortage

    def step(
        self, action: JointAction,
    ) -> tuple[StationObservation, float, bool, StationStepInfo]:
        """Apply one joint command and return state, reward, done, info.

        Invalid requests raise ValueError atomically. A terminal episode
        requires reset before another command.
        """
        if self.terminated:
            raise RuntimeError("Episode is over. Call reset before stepping.")
        self._validate(action)
        t = self._step
        price = self._prices[t]
        slots = tuple(
            self._charge(v, power)
            for v, power in zip(self._slots, action, strict=True)
        )
        grid = fsum(s.charge.grid_energy_kwh for s in slots)
        gain = fsum(s.charge.battery_gain_kwh for s in slots)
        loss = fsum(s.charge.loss_kwh for s in slots)
        peak = fsum(
            s.requested_power_kw for s in slots if s.charge.grid_energy_kwh > 0
        )
        average = grid / self.config.step_hours
        cost = price * grid

        self._step += 1
        shortage = self._departures()
        admissions, rejected = self._process_arrivals()
        penalty = self.config.shortage_penalty * shortage
        reward = -cost - penalty
        m = self.metrics
        self._metrics = replace(
            m,
            grid_energy_kwh=m.grid_energy_kwh + grid,
            battery_gain_kwh=m.battery_gain_kwh + gain,
            loss_kwh=m.loss_kwh + loss,
            electricity_cost=m.electricity_cost + cost,
            peak_instantaneous_kw=max(m.peak_instantaneous_kw, peak),
            peak_average_kw=max(m.peak_average_kw, average),
            cumulative_reward=m.cumulative_reward + reward,
        )
        info = StationStepInfo(
            step=t,
            price_per_kwh=price,
            slots=slots,
            grid_energy_kwh=grid,
            battery_gain_kwh=gain,
            loss_kwh=loss,
            instantaneous_kw=peak,
            average_kw=average,
            electricity_cost=cost,
            departure_shortage_kwh=shortage,
            shortage_penalty=penalty,
            admissions=admissions,
            rejected_ids=rejected,
        )
        self._observation = self._observe()
        return self.observation, reward, self.terminated, info
