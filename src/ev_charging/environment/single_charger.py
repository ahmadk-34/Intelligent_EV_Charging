"""Backward-compatible scalar interface to the shared station engine."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from ev_charging.config import SimulationConfig
from ev_charging.environment.station import (
    COMPLETION_TOLERANCE_KWH as COMPLETION_TOLERANCE_KWH,
    ChargingStationEnv,
    VehicleObservation,
)
from ev_charging.environment.vehicle import ChargeResult, Vehicle


@dataclass(frozen=True, slots=True)
class Observation:
    """Decision boundary with optional vehicle and CU per grid kWh."""

    step: int
    price_per_kwh: float | None
    grid_capacity_kw: float
    vehicle: VehicleObservation | None
    feasible_actions: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StepInfo:
    """Meter readings and cost for the old interval, then boundary events.

    remaining_demand_kwh belongs to the vehicle that just charged. Identifiers
    are for tracing only. Prices are CU per grid kWh, costs and penalties CU.
    """

    step: int
    vehicle_id: str | None
    price_per_kwh: float
    requested_power_kw: float
    charge: ChargeResult
    remaining_demand_kwh: float
    instantaneous_kw: float
    average_kw: float
    electricity_cost: float
    departed: bool
    departure_shortage_kwh: float
    shortage_penalty: float
    admitted_id: str | None
    rejected_ids: tuple[str, ...]


@dataclass(slots=True)
class EpisodeMetrics:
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


class SingleChargerEnv:
    """Replay fixed offers and prices with a single discrete kW action.

    Supply Vehicle instances as session specifications. Only their admission
    fields are copied. Input order breaks ties at a common arrival boundary.
    """

    def __init__(
        self,
        config: SimulationConfig,
        sessions: Sequence[Vehicle],
        prices: Sequence[float],
    ) -> None:
        if config.num_chargers != 1:
            raise ValueError("SingleChargerEnv requires one charger")
        self._station = ChargingStationEnv(config, sessions, prices)

    @property
    def config(self) -> SimulationConfig:
        """Return the immutable episode configuration."""
        return self._station.config

    @property
    def current_step(self) -> int:
        """Return the station clock, including the terminal boundary."""
        return self._station.current_step

    @property
    def terminated(self) -> bool:
        """Whether the final departure boundary has been processed."""
        return self._station.terminated

    @property
    def metrics(self) -> EpisodeMetrics:
        """Preserve the original independent, editable metrics snapshot."""
        return EpisodeMetrics(**asdict(self._station.metrics))

    def reset(self) -> Observation:
        """Replay the fixed scenario from its first decision boundary."""
        self._station.reset()
        return self.observation

    @property
    def feasible_actions(self) -> tuple[float, ...]:
        """Return the allowed scalar kW commands at this boundary."""
        return tuple(a[0] for a in self._station.feasible_actions)

    @property
    def observation(self) -> Observation:
        """Expose the only slot using the original observation format."""
        state = self._station.observation
        return Observation(
            step=state.step,
            price_per_kwh=state.price_per_kwh,
            grid_capacity_kw=state.grid_capacity_kw,
            vehicle=state.slots[0],
            feasible_actions=self.feasible_actions,
        )

    def step(self, action: float) -> tuple[Observation, float, bool, StepInfo]:
        """Apply a scalar request and return state, CU reward, done, info."""
        _, reward, done, data = self._station.step((action,))
        slot = data.slots[0]
        info = StepInfo(
            step=data.step,
            vehicle_id=slot.vehicle_id,
            price_per_kwh=data.price_per_kwh,
            requested_power_kw=slot.requested_power_kw,
            charge=slot.charge,
            remaining_demand_kwh=slot.remaining_demand_kwh,
            instantaneous_kw=data.instantaneous_kw,
            average_kw=data.average_kw,
            electricity_cost=data.electricity_cost,
            departed=slot.departed,
            departure_shortage_kwh=data.departure_shortage_kwh,
            shortage_penalty=data.shortage_penalty,
            admitted_id=data.admissions[0][1] if data.admissions else None,
            rejected_ids=data.rejected_ids,
        )
        return self.observation, reward, done, info
