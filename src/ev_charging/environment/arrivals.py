"""Seeded synthetic Poisson offers, independent of scheduling and admission."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from random import Random

from ev_charging.config import SimulationConfig
from ev_charging.environment.profiles import Period, interval_values
from ev_charging.environment.vehicle import Vehicle


DEFAULT_RATES = (
    Period(0, 360, 0.025),
    Period(360, 600, 0.25),
    Period(600, 960, 0.10),
    Period(960, 1200, 0.25),
    Period(1200, 1440, 0.05),
)


def _poisson(mean: float, rng: Random) -> int:
    """Count unit-rate exponential arrivals over a span of length mean."""
    if mean == 0:
        return 0
    count = 0
    elapsed = rng.expovariate(1.0)
    while elapsed <= mean:
        count += 1
        elapsed += rng.expovariate(1.0)
    return count


@dataclass(frozen=True, slots=True, kw_only=True)
class ArrivalModel:
    """Proposed independent session distributions and daily rate profile.

    Rates are offers per charger-hour. The dimensionless demand multiplier
    scales counts. SoC bounds are fractions and stay bounds are inclusive.
    """

    rates: tuple[Period, ...] = DEFAULT_RATES
    demand_multiplier: float = 1.0
    capacities_kwh: tuple[float, ...] = (40, 50, 60, 70, 80, 90, 100)
    min_soc: float = 0.10
    max_soc: float = 0.60
    target_soc: float = 0.80
    min_stay_minutes: int = 60
    max_stay_minutes: int = 480
    max_power_kw: float = 11.0

    def __post_init__(self) -> None:
        if not isinstance(self.rates, tuple) or not self.rates:
            raise ValueError("Supply a nonempty tuple of rate periods")
        capacities = self.capacities_kwh
        if not isinstance(capacities, tuple) or not capacities:
            raise ValueError("Supply a nonempty tuple of battery capacities")
        parameters = (
            self.demand_multiplier, self.min_soc, self.max_soc,
            self.target_soc, self.max_power_kw, *self.capacities_kwh,
        )
        if any(type(x) not in (int, float) or not isfinite(x)
               for x in parameters):
            raise ValueError("Vehicle inputs and multiplier must be finite")
        if self.demand_multiplier < 0 or self.max_power_kw < 0:
            raise ValueError("Multiplier and power must be nonnegative")
        if min(self.capacities_kwh) <= 0:
            raise ValueError("Capacities must be positive")
        if not 0 <= self.min_soc <= self.max_soc <= 1:
            raise ValueError("Initial SoC bounds must be ordered in [0, 1]")
        if not 0 <= self.target_soc <= 1:
            raise ValueError("Target SoC must lie in [0, 1]")
        bounds = (self.min_stay_minutes, self.max_stay_minutes)
        if any(type(x) is not int or x <= 0 for x in bounds):
            raise ValueError("Stay bounds must be positive integer minutes")
        if self.min_stay_minutes > self.max_stay_minutes:
            raise ValueError("Stay bounds must be ordered positive minutes")

    def expected_counts(self, config: SimulationConfig) -> tuple[float, ...]:
        """Return validated Poisson means per interval across all points."""
        rates = interval_values(config, self.rates)
        if self.demand_multiplier == 0:
            return (0.0,) * len(rates)
        exposure = config.num_chargers * config.step_hours
        means = tuple(r * exposure * self.demand_multiplier for r in rates)
        # Limit per-interval work and avoid sampling below RNG precision.
        for rate, mean in zip(rates, means):
            if rate and not 1e-12 <= mean <= 30:
                raise ValueError("Positive step means must be in [1e-12, 30]")
        return means

    def generate(self, config: SimulationConfig) -> tuple[Vehicle, ...]:
        """Sample fresh offers using the configuration seed and step size.

        Sample parking time in whole intervals, then clip at the horizon.
        Keep every offer in generation order, including simultaneous ones.
        """
        means = self.expected_counts(config)
        step = Fraction(str(config.step_minutes))
        shortest = self.min_stay_minutes / step
        longest = self.max_stay_minutes / step
        if shortest.denominator != 1 or longest.denominator != 1:
            raise ValueError("Stay bounds must align with decision intervals")

        counts = Random(config.random_seed)
        attributes = Random(f"vehicle:{config.random_seed}")
        horizon = len(means)
        power = min(self.max_power_kw, config.charger_power_limit_kw)
        offers: list[Vehicle] = []
        for t, mean in enumerate(means):
            for _ in range(_poisson(mean, counts)):
                stay = attributes.randint(int(shortest), int(longest))
                offers.append(Vehicle(
                    vehicle_id=f"EV-{len(offers) + 1}",
                    capacity_kwh=attributes.choice(self.capacities_kwh),
                    initial_soc=attributes.uniform(self.min_soc, self.max_soc),
                    target_soc=self.target_soc,
                    arrival_step=t,
                    departure_step=min(t + stay, horizon),
                    max_power_kw=power,
                    episode_intervals=horizon,
                ))
        return tuple(offers)
