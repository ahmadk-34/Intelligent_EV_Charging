"""Fixed admissions and immutable realized inputs for offline evaluation."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isclose

from ev_charging.config import SimulationConfig
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.vehicle import Vehicle
from ev_charging.recording import Recording, checks, run_episode


def rational(value: float) -> Fraction:
    """Use the shortest round-trip decimal of a simulator input."""
    return Fraction(str(value))


def reconcile(actual: float, expected: float | Fraction) -> None:
    """Fail closed on a disagreement between mathematics and meters."""
    if not isclose(actual, float(expected), abs_tol=1e-9, rel_tol=1e-12):
        raise ArithmeticError(f"Unreconciled reading {actual} vs {expected}")


@dataclass(frozen=True, slots=True)
class Request:
    """One original offer in input order. A missing slot means rejection."""

    vehicle_id: str
    arrival: int
    departure: int
    slot: int | None
    demand: Fraction
    maximum_kw: Fraction
    capacity: float
    initial_soc: float
    target_soc: float
    rating_kw: float

    @property
    def window(self) -> range:
        """Return the half-open stay in decision steps."""
        return range(self.arrival, self.departure)


@dataclass(frozen=True, slots=True)
class Problem:
    """Privileged snapshot. Never pass this object to an online selector."""

    config: SimulationConfig
    prices: tuple[float, ...]
    offers: tuple[Request, ...]

    @property
    def admitted(self) -> tuple[Request, ...]:
        """Keep fixed-slot sessions only, preserving original input order."""
        return tuple(v for v in self.offers if v.slot is not None)

    @property
    def demand(self) -> Fraction:
        """Total admitted battery request in kWh."""
        return sum((v.demand for v in self.admitted), Fraction())

    @property
    def conversion(self) -> Fraction:
        """Battery kWh per requested grid kW sustained for a step."""
        return (rational(self.config.charging_efficiency)
                * rational(self.config.step_minutes) / 60)

    @property
    def individual_limit(self) -> Fraction:
        """Maximum battery delivery ignoring shared competition."""
        factor = self.conversion
        return sum((min(v.demand, v.maximum_kw * factor * len(v.window))
                    for v in self.admitted), Fraction())

    def station(self) -> ChargingStationEnv:
        """Restore fresh mutable vehicles for independent simulator replay."""
        vehicles = [
            Vehicle(vehicle_id=v.vehicle_id, capacity_kwh=v.capacity,
                    initial_soc=v.initial_soc, target_soc=v.target_soc,
                    max_power_kw=v.rating_kw, arrival_step=v.arrival,
                    departure_step=v.departure,
                    episode_intervals=len(self.prices))
            for v in self.offers
        ]
        return ChargingStationEnv(self.config, vehicles, self.prices)

    def verify(self, day: Recording) -> None:
        """Reconcile scenario, assignments and transition checks."""
        expected = {
            v.vehicle_id: (v.slot, v.arrival, v.departure, v.demand)
            for v in self.offers
        }
        actual = {
            s.vehicle_id: (s.slot, s.arrival_step, s.departure_step,
                           rational(s.requested_kwh))
            for s in day.sessions
        }
        if (actual != expected or day.config != self.config
                or tuple(i.info.price_per_kwh for i in day.intervals)
                != self.prices or not all(checks(day).values())
                or any(not i.before.action_mask[i.action_index]
                       for i in day.intervals)):
            raise ValueError("Inconsistent replay or admission mapping")


def build_problem(
    config: SimulationConfig, offers: Sequence[Vehicle],
    prices: Sequence[float],
) -> Problem:
    """Obtain slots from an all-idle replay without mutating input vehicles."""
    env = ChargingStationEnv(config, offers, prices)
    day = run_episode(env, lambda state, public: 0)
    slots = {s.vehicle_id: s.slot for s in day.sessions}
    requests = []
    for v in offers:
        limit = min(config.grid_capacity_kw, config.charger_power_limit_kw,
                    v.max_power_kw)
        maximum = max(p for p in config.power_levels_kw if p <= limit)
        requests.append(Request(
            v.vehicle_id, v.arrival_step, v.departure_step,
            slots[v.vehicle_id], rational(v.requested_energy_kwh),
            rational(maximum),
            v.capacity_kwh, v.initial_soc, v.target_soc, v.max_power_kw,
        ))
    problem = Problem(config, tuple(prices), tuple(requests))
    problem.verify(day)
    return problem
