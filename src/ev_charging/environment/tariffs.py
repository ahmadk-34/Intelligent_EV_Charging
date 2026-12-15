"""Proposed synthetic time-of-use electricity prices in CU per grid kWh."""

from collections.abc import Sequence

from ev_charging.config import SimulationConfig
from ev_charging.environment.profiles import Period, interval_values


DEFAULT_TARIFF = (
    Period(0, 360, 0.30),
    Period(360, 1020, 0.60),
    Period(1020, 1260, 1.20),
    Period(1260, 1320, 0.60),
    Period(1320, 1440, 0.30),
)


def generate_prices(
    config: SimulationConfig, periods: Sequence[Period] = DEFAULT_TARIFF
) -> tuple[float, ...]:
    """Return published prices for each interval using [start, end) bands."""
    return interval_values(config, periods)
