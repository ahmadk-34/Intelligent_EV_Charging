"""Shared validation for synthetic prices and hourly arrival rates."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from ev_charging.config import SimulationConfig


@dataclass(frozen=True, slots=True)
class Period:
    """One constant value on [start_minute, end_minute) after midnight."""

    start_minute: int
    end_minute: int
    value: float

    def __post_init__(self) -> None:
        bounds = (self.start_minute, self.end_minute)
        if any(type(bound) is not int for bound in bounds):
            raise ValueError("Boundaries must be integer minutes")
        if not 0 <= self.start_minute < self.end_minute <= 1440:
            raise ValueError("Period must span a positive part of one day")
        if type(self.value) not in (int, float) or not isfinite(self.value):
            raise ValueError("Period value must be finite")
        if self.value < 0:
            raise ValueError("Period value must be nonnegative")


def interval_values(
    config: SimulationConfig, periods: Sequence[Period]
) -> tuple[float, ...]:
    """Expand a complete ordered day for an episode starting at midnight.

    Shorter episodes use a prefix. Every change must fall on a step boundary.
    """
    if config.duration_hours > 24:
        raise ValueError("Daily profiles support episodes up to 24 hours")
    step = Fraction(str(config.step_minutes))
    horizon = config.intervals_per_episode
    values: list[float] = []
    minute = 0
    for period in periods:
        if not isinstance(period, Period) or period.start_minute != minute:
            raise ValueError("Expected contiguous periods from midnight")
        minute = period.end_minute
        stop = minute / step
        if stop.denominator != 1:
            raise ValueError("Period boundary falls inside an interval")
        values.extend([period.value] * (min(int(stop), horizon) - len(values)))
    if minute != 1440:
        raise ValueError("Periods must cover the entire day")
    return tuple(values)
