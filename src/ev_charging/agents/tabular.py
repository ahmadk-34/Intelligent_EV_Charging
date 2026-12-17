"""Finite one-point keys and masked permanent columns for tabular control."""

from bisect import bisect_left
from dataclasses import KW_ONLY, dataclass
from math import isfinite
from typing import Literal

from ev_charging.environment.station import (
    JointAction,
    PublicStationInfo,
    StationObservation,
    VehicleObservation,
)


Urgency = Literal[
    "empty", "satisfied", "blocked", "infeasible", "must_charge", "can_wait",
]


@dataclass(frozen=True, slots=True)
class TabularState:
    """One live row key. None in a field means that quantity is absent."""

    time_bin: int
    price_bin: int
    urgency: Urgency
    remaining_bin: int | None
    energy_bin: int | None
    max_id: int


def _nonnegative(value: float) -> bool:
    """Exclude booleans, non-numeric inputs and non-finite readings."""
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _check_edges(edges: tuple[float, ...], *, steps: bool = False) -> None:
    """Require immutable ascending positive upper bounds, integral for time."""
    if not isinstance(edges, tuple) or any(
        not _nonnegative(x) or x == 0 or (steps and type(x) is not int)
        for x in edges
    ) or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Expected increasing positive bin edges in a tuple")


def _check_vehicle(
    vehicle: VehicleObservation, steps_left: int, charger_kw: float,
) -> None:
    """Check ranges without reconstructing battery demand from rounded SoC."""
    if not isinstance(vehicle, VehicleObservation) or not (
        type(vehicle.remaining_steps) is int
        and 1 <= vehicle.remaining_steps <= steps_left
        and _nonnegative(vehicle.capacity_kwh) and vehicle.capacity_kwh > 0
        and _nonnegative(vehicle.remaining_demand_kwh)
        and vehicle.remaining_demand_kwh <= vehicle.capacity_kwh
        and _nonnegative(vehicle.power_limit_kw)
        and vehicle.power_limit_kw <= charger_kw
        and _nonnegative(vehicle.current_soc) and vehicle.current_soc <= 1
        and _nonnegative(vehicle.target_soc) and vehicle.target_soc <= 1
    ):
        raise ValueError("Invalid one-point vehicle observation")


@dataclass(frozen=True, slots=True)
class TabularEncoder:
    """Bind a partition to one station's public settings and permanent IDs."""

    public_info: PublicStationInfo
    _: KW_ONLY
    time_bin_steps: int = 1
    price_edges: tuple[float, ...] = (0.45, 0.90)
    remaining_edges: tuple[int, ...] = (1, 2, 4, 8, 16)
    energy_edges_kwh: tuple[float, ...] = (
        1.30625, 2.6125, 5.225, 10.45, 20.9, 41.8,
    )

    def __post_init__(self) -> None:
        """Validate the partition, public schedule and one-point alphabet."""
        if type(self.time_bin_steps) is not int or self.time_bin_steps < 1:
            raise ValueError("Expected a positive integer time bin width")
        _check_edges(self.price_edges)
        _check_edges(self.remaining_edges, steps=True)
        _check_edges(self.energy_edges_kwh)
        info = self.public_info
        if not isinstance(info, PublicStationInfo) or not (
            isinstance(info.prices_per_kwh, tuple) and info.prices_per_kwh
            and all(_nonnegative(p) for p in info.prices_per_kwh)
            and _nonnegative(info.step_hours) and info.step_hours > 0
            and _nonnegative(info.charging_efficiency)
            and 0 < info.charging_efficiency <= 1
            and _nonnegative(info.charger_power_limit_kw)
            and _nonnegative(info.grid_capacity_kw)
            and _nonnegative(info.shortage_penalty)
        ):
            raise ValueError("Invalid public station settings")
        actions = info.action_space
        if not isinstance(actions, tuple) or not actions:
            raise ValueError("Missing permanent actions")
        previous = -1.0
        for action in actions:
            if not (
                isinstance(action, tuple) and len(action) == 1
                and _nonnegative(action[0])
                and previous < action[0] <= info.charger_power_limit_kw
            ):
                raise ValueError("Expected ordered single-charger commands")
            previous = action[0]
        if actions[0] != (0,):
            raise ValueError("Permanent ID zero must be idle")

    def feasible_ids(self, observation: StationObservation) -> tuple[int, ...]:
        """Read legal columns from a consistent public snapshot, empty at H."""
        info = self.public_info
        horizon = len(info.prices_per_kwh)
        if not isinstance(observation, StationObservation) or not (
            type(observation.step) is int and 0 <= observation.step <= horizon
            and _nonnegative(observation.grid_capacity_kw)
            and observation.grid_capacity_kw == info.grid_capacity_kw
            and isinstance(observation.slots, tuple)
            and len(observation.slots) == 1
        ):
            raise ValueError("Invalid station observation")
        mask = observation.action_mask
        if not (
            isinstance(mask, tuple) and len(mask) == len(info.action_space)
            and all(type(flag) is bool for flag in mask)
        ):
            raise ValueError("Expected a Boolean mask over permanent IDs")
        ids = tuple(i for i, flag in enumerate(mask) if flag)
        commands = tuple(info.action_space[i] for i in ids)
        if commands != observation.feasible_actions:
            raise ValueError("Feasible commands disagree with the mask")

        price = observation.price_per_kwh
        vehicle = observation.slots[0]
        if observation.step == horizon:
            if price is not None or vehicle is not None or ids:
                raise ValueError("Invalid terminal observation")
            return ()
        if (price is None or not _nonnegative(price)
                or price != info.prices_per_kwh[observation.step]):
            raise ValueError("Expected the published current price")

        # Reject even a mutually consistent mask and list if both are stale.
        limit = 0.0
        if vehicle is not None:
            steps_left = horizon - observation.step
            _check_vehicle(vehicle, steps_left, info.charger_power_limit_kw)
            if vehicle.remaining_demand_kwh > 0:
                limit = min(vehicle.power_limit_kw, info.grid_capacity_kw)
        expected = tuple(p <= limit for (p,) in info.action_space)
        if mask != expected:
            raise ValueError("Mask disagrees with live one-point limits")
        return ids

    def action(
        self, observation: StationObservation, index: int,
    ) -> JointAction:
        """Decode only a currently feasible permanent table column."""
        ids = self.feasible_ids(observation)
        if type(index) is not int or index not in ids:
            raise ValueError("Expected a feasible permanent action ID")
        return self.public_info.action_space[index]

    def action_id(
        self, observation: StationObservation, action: JointAction,
    ) -> int:
        """Return the permanent column of a legal singleton kW command."""
        if (isinstance(action, tuple) and len(action) == 1
                and _nonnegative(action[0])):
            for index in self.feasible_ids(observation):
                if action == self.public_info.action_space[index]:
                    return index
        raise ValueError("Expected a feasible single-charger action")

    def encode(self, observation: StationObservation) -> TabularState | None:
        """Return a hashable live key or None after the final departure."""
        ids = self.feasible_ids(observation)
        if not ids:
            return None
        info = self.public_info
        time = observation.step // self.time_bin_steps
        price = bisect_left(
            self.price_edges, info.prices_per_kwh[observation.step],
        )
        vehicle = observation.slots[0]
        if vehicle is None:
            return TabularState(time, price, "empty", None, None, 0)

        steps = vehicle.remaining_steps
        deadline = bisect_left(self.remaining_edges, steps)
        demand = vehicle.remaining_demand_kwh
        if demand == 0:
            return TabularState(time, price, "satisfied", deadline, None, 0)

        energy = bisect_left(self.energy_edges_kwh, demand)
        max_id = ids[-1]
        urgency: Urgency
        if max_id == 0:
            urgency = "blocked"
        else:
            power = info.action_space[max_id][0]
            gain = info.charging_efficiency * (power * info.step_hours)
            if demand > steps * gain:
                urgency = "infeasible"
            elif demand > (steps - 1) * gain:
                urgency = "must_charge"
            else:
                urgency = "can_wait"
        return TabularState(time, price, urgency, deadline, energy, max_id)
