"""Single-session battery physics for constant grid power over an interval."""

from dataclasses import InitVar, dataclass, field
from math import isfinite


@dataclass(frozen=True, slots=True)
class ChargeResult:
    """One interval's metered energies (kWh) and time drawing power (hours)."""

    grid_energy_kwh: float
    battery_gain_kwh: float
    loss_kwh: float
    charging_hours: float


@dataclass(slots=True, kw_only=True)
class Vehicle:
    """A vehicle session, available on [arrival_step, departure_step).

    Session inputs describe the vehicle at admission and are fixed by contract.
    SoCs are fractions. episode_intervals validates the deadline at admission.
    The caller supplies a unique vehicle_id and calls charge once per interval.
    Only _stored_energy_kwh evolves during the session.
    """

    vehicle_id: str
    capacity_kwh: float
    initial_soc: float
    target_soc: float
    arrival_step: int
    departure_step: int
    max_power_kw: float
    episode_intervals: InitVar[int]
    _stored_energy_kwh: float = field(init=False, repr=False)

    def __post_init__(self, episode_intervals: int) -> None:
        if not isinstance(self.vehicle_id, str) or not self.vehicle_id.strip():
            raise ValueError("vehicle_id must be a nonblank string")
        if not _finite(self.capacity_kwh) or self.capacity_kwh <= 0:
            raise ValueError("capacity_kwh must be finite and positive")
        for soc in (self.initial_soc, self.target_soc):
            if not _finite(soc) or not 0 <= soc <= 1:
                raise ValueError("SoC must be a finite fraction in [0, 1]")
        if not _finite(self.max_power_kw) or self.max_power_kw < 0:
            raise ValueError("max_power_kw must be finite and nonnegative")
        steps = (self.arrival_step, self.departure_step, episode_intervals)
        if any(type(step) is not int for step in steps):
            raise ValueError("Session boundaries must be integer step indices")
        arrival, departure, horizon = steps
        if not 0 <= arrival < departure <= horizon:
            raise ValueError("Session needs at least one within-day interval")
        self._stored_energy_kwh = self.initial_soc * self.capacity_kwh

    @property
    def stored_energy_kwh(self) -> float:
        """Current battery-side energy in kWh."""
        return self._stored_energy_kwh

    @property
    def current_soc(self) -> float:
        """Fraction of usable capacity currently stored."""
        return self._stored_energy_kwh / self.capacity_kwh

    @property
    def requested_energy_kwh(self) -> float:
        """Additional battery kWh requested at arrival."""
        initial_energy = self.capacity_kwh * self.initial_soc
        return max(0.0, self.capacity_kwh * self.target_soc - initial_energy)

    @property
    def remaining_demand_kwh(self) -> float:
        """Battery kWh still needed, zero at or above target."""
        target_energy = self.target_soc * self.capacity_kwh
        return max(0.0, target_energy - self._stored_energy_kwh)

    @property
    def target_reached(self) -> bool:
        """Whether the battery holds at least the target energy."""
        return self.remaining_demand_kwh == 0.0

    def remaining_steps(self, current_step: int) -> int:
        """Count eligible steps left, including the current eligible step."""
        if type(current_step) is not int or current_step < 0:
            raise ValueError("current_step must be a nonnegative integer")
        first = max(current_step, self.arrival_step)
        return max(0, self.departure_step - first)

    def charge(
        self, *, current_step: int, requested_power_kw: float,
        step_hours: float, efficiency: float,
    ) -> ChargeResult:
        """Apply one eligible interval and return actual delivery and losses.

        A valid request at/above target draws zero. Station action validation
        must separately mask positive commands for satisfied vehicles.
        """
        if type(current_step) is not int or not (
            self.arrival_step <= current_step < self.departure_step
        ):
            raise ValueError("Charging step must fall within the session")
        if not _finite(requested_power_kw) or not (
            0 <= requested_power_kw <= self.max_power_kw
        ):
            raise ValueError("Requested power exceeds vehicle bounds")
        if not _finite(step_hours) or step_hours <= 0:
            raise ValueError("step_hours must be finite and positive")
        if not _finite(efficiency) or not 0 < efficiency <= 1:
            raise ValueError("efficiency must be finite and in (0, 1]")

        demand = self.remaining_demand_kwh
        if requested_power_kw == 0 or demand == 0:
            return ChargeResult(0.0, 0.0, 0.0, 0.0)

        grid_to_target = demand / efficiency
        grid = min(requested_power_kw * step_hours, grid_to_target)
        if not isfinite(grid):
            raise ValueError("Interval grid energy exceeds float range")
        # On a capped top-up, use the exact endpoint to avoid a residual from
        # division followed by multiplication.
        target_energy = self.capacity_kwh * self.target_soc
        if grid == grid_to_target:
            gain = demand
            self._stored_energy_kwh = target_energy
        else:
            gain = min(efficiency * grid, demand)
            self._stored_energy_kwh = min(
                self._stored_energy_kwh + gain, target_energy
            )
        charging_hours = min(step_hours, grid / requested_power_kw)
        return ChargeResult(grid, gain, grid - gain, charging_hours)


def _finite(value: float) -> bool:
    """Check for a finite numeric input, excluding Boolean flags."""
    return type(value) in (int, float) and isfinite(value)
