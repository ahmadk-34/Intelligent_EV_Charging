"""Immutable evaluation traces from the station's public transition API."""

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from itertools import groupby
from math import fsum, isclose

from ev_charging.config import SimulationConfig
from ev_charging.environment.station import (
    COMPLETION_TOLERANCE_KWH,
    ChargingStationEnv,
    JointAction,
    PublicStationInfo,
    SessionResult,
    StationMetrics,
    StationObservation,
    StationStepInfo,
)


Selector = Callable[[StationObservation, PublicStationInfo], int]
Summary = dict[str, int | float | None]


@dataclass(frozen=True, slots=True)
class Interval:
    """Decision, old-slot meters, and accounting after the ending boundary."""

    before: StationObservation
    action_index: int
    action_kw: JointAction
    info: StationStepInfo
    reward: float
    totals: StationMetrics

    @property
    def requested_kw(self) -> float:
        """Sum the commands reserved at the start of the interval."""
        return fsum(self.action_kw)

    @property
    def excess_kw(self) -> float:
        """Largest positive excess among reserved, peak and mean power."""
        peak = max(self.requested_kw, self.info.instantaneous_kw,
                   self.info.average_kw)
        return max(0.0, peak - self.before.grid_capacity_kw)


@dataclass(frozen=True, slots=True)
class Recording:
    """One complete episode, including its final immutable service records."""

    config: SimulationConfig
    intervals: tuple[Interval, ...]
    sessions: tuple[SessionResult, ...]

    @property
    def metrics(self) -> StationMetrics:
        """Return the actual final station totals after all departures."""
        return self.intervals[-1].totals

    def tariff_bands(self) -> Iterator[tuple[int, int, float]]:
        """Yield start step, exclusive end step and CU/kWh for each run."""
        prices = (row.info.price_per_kwh for row in self.intervals)
        start = 0
        for price, group in groupby(prices):
            end = start + sum(1 for _ in group)
            yield start, end, price
            start = end


def run_episode(env: ChargingStationEnv, select: Selector) -> Recording:
    """Reset, execute one day and keep diagnostics outside the selector."""
    state = env.reset()
    trace = []
    while not env.terminated:
        index = select(state, env.public_info)
        before = state
        state, reward, _, info = env.step_index(index)
        trace.append(Interval(
            before, index, env.action_from_index(index), info, reward,
            env.metrics,
        ))
    sessions = sorted(
        env.session_results,
        key=lambda r: (r.arrival_step, r.slot is None, r.slot or 0),
    )
    return Recording(env.config, tuple(trace), tuple(sessions))


def outcome(session: SessionResult) -> str:
    """Classify an offer using the station's departure tolerance."""
    if session.slot is None:
        return "Rejected"
    if session.unmet_kwh <= COMPLETION_TOLERANCE_KWH:
        return "Completed"
    return "Incomplete"


def _ratio(numerator: float, denominator: float) -> float | None:
    """Leave a rate undefined when its population or energy base is zero."""
    return numerator / denominator if denominator else None


def summarize(day: Recording) -> Summary:
    """Keep all station totals and add per-population service measures."""
    m = day.metrics
    offered = len(day.sessions)
    demand = fsum(r.requested_kwh for r in day.sessions)
    return {
        **asdict(m),
        "offered": offered,
        "incomplete": m.departed - m.completed,
        "offered_requested_kwh": demand,
        "cost_per_battery_kwh": _ratio(m.electricity_cost, m.battery_gain_kwh),
        "effective_grid_price": _ratio(m.electricity_cost, m.grid_energy_kwh),
        "admitted_completion_rate": _ratio(m.completed, m.admitted),
        "all_offer_completion_rate": _ratio(m.completed, offered),
        "admitted_fulfillment": _ratio(m.battery_gain_kwh,
                                       m.admitted_requested_kwh),
        "all_offer_fulfillment": _ratio(m.battery_gain_kwh, demand),
        "rejection_rate": _ratio(m.rejected, offered),
        "capacity_violations": sum(i.excess_kw > 1e-12 for i in day.intervals),
        "max_excess_kw": max(i.excess_kw for i in day.intervals),
    }


def checks(day: Recording) -> dict[str, bool]:
    """Audit the recorded intervals and session totals against the station."""
    m = day.metrics
    rows = day.intervals
    sessions = day.sessions
    accepted = [s for s in sessions if s.slot is not None]
    rejected = [s for s in sessions if s.slot is None]

    def same(a: float, b: float) -> bool:
        return isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)

    return {
        "Grid energy and losses": (
            same(m.grid_energy_kwh, m.battery_gain_kwh + m.loss_kwh)
            and same(m.grid_energy_kwh, fsum(i.info.grid_energy_kwh
                                             for i in rows))
            and same(m.battery_gain_kwh, fsum(s.delivered_kwh
                                              for s in sessions))
        ),
        "Admitted and offered demand": (
            same(m.admitted_requested_kwh, m.battery_gain_kwh + m.unmet_kwh)
            and same(fsum(s.requested_kwh for s in accepted),
                     m.admitted_requested_kwh)
            and same(fsum(s.requested_kwh for s in rejected),
                     m.rejected_requested_kwh)
            and same(fsum(s.unmet_kwh for s in accepted), m.unmet_kwh)
        ),
        "Sessions and departures": (
            len(sessions) == m.admitted + m.rejected
            and len({s.vehicle_id for s in sessions}) == len(sessions)
            and len(accepted) == m.admitted == m.departed
            and sum(outcome(s) == "Completed" for s in accepted) == m.completed
        ),
        "Bill and reward": (
            same(fsum(i.info.electricity_cost for i in rows),
                 m.electricity_cost)
            and same(fsum(i.reward for i in rows), m.cumulative_reward)
            and same(m.cumulative_reward, -m.electricity_cost
                     - day.config.shortage_penalty * m.unmet_kwh)
        ),
        "Shared grid capacity": all(i.excess_kw <= 1e-12 for i in rows),
    }
