"""Configuration for a finite-horizon charging episode."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Self


@dataclass(frozen=True, slots=True, kw_only=True)
class SimulationConfig:
    """Episode settings. Power is grid-side kW and efficiency is a fraction.

    shortage_penalty is cost units per unmet battery kWh. discount_factor
    applies per interval. random_seed identifies the development run.
    Use for_station to select a reviewed charger-count/grid-capacity pair.
    """

    duration_hours: float = 24.0
    step_minutes: float = 15.0
    charging_efficiency: float = 0.95
    num_chargers: int = 1
    charger_power_limit_kw: float = 11.0
    grid_capacity_kw: float = 11.0
    power_levels_kw: tuple[float, ...] = (0.0, 5.5, 11.0)
    shortage_penalty: float = 5.0
    discount_factor: float = 1.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        for name in (
            "duration_hours", "step_minutes", "charging_efficiency",
            "charger_power_limit_kw", "grid_capacity_kw", "shortage_penalty",
            "discount_factor",
        ):
            value = getattr(self, name)
            if type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.duration_hours <= 0 or self.step_hours <= 0:
            raise ValueError("Episode and interval durations must be positive")
        if self._interval_count.denominator != 1:
            raise ValueError("Episode duration must contain whole intervals")
        if type(self.num_chargers) is not int or self.num_chargers < 1:
            raise ValueError("num_chargers must be a positive integer")
        if type(self.random_seed) is not int:
            raise ValueError("random_seed must be an integer")
        if not 0 < self.charging_efficiency <= 1:
            raise ValueError("charging_efficiency must be in (0, 1]")
        if min(self.charger_power_limit_kw, self.grid_capacity_kw) < 0:
            raise ValueError("Power limits must be nonnegative")
        if not 0 <= self.discount_factor <= 1 or self.shortage_penalty < 0:
            raise ValueError("Discount must be in [0, 1] and penalty >= 0")
        levels = self.power_levels_kw
        if not isinstance(levels, tuple) or not levels:
            raise ValueError("power_levels_kw must be a nonempty tuple")
        if any(type(p) not in (int, float) or not isfinite(p)
               or not 0 <= p <= self.charger_power_limit_kw for p in levels):
            raise ValueError("Power levels must be finite and within limits")
        if levels[0] != 0 or any(a >= b for a, b in zip(levels, levels[1:])):
            raise ValueError("Power levels must strictly increase from zero")

    @property
    def _interval_count(self) -> Fraction:
        # Validate decimal time settings exactly, including fractional minutes.
        minutes = Fraction(str(self.duration_hours)) * 60
        return minutes / Fraction(str(self.step_minutes))

    @property
    def step_hours(self) -> float:
        """Return the length of one decision interval in hours."""
        return self.step_minutes / 60

    @property
    def intervals_per_episode(self) -> int:
        """Return the exact number of complete decision intervals."""
        return int(self._interval_count)

    @classmethod
    def for_station(cls, num_chargers: int) -> Self:
        """Return default settings with the approved grid cap for this size."""
        capacities = {1: 11.0, 2: 11.0, 3: 16.5, 6: 33.0}
        if type(num_chargers) is not int or num_chargers not in capacities:
            raise ValueError("Approved station sizes are 1, 2, 3 and 6")
        return cls(
            num_chargers=num_chargers,
            grid_capacity_kw=capacities[num_chargers],
        )
