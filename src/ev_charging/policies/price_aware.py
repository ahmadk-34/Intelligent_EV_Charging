"""One-step decisions with independent continuous future energy estimates."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import fsum, isfinite

from ev_charging.environment.station import (
    JointAction, PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import (
    battery_gains, best_index, maximum_power_kw, scoring_indices,
)


@dataclass(frozen=True, slots=True)
class FutureWindow:
    """One vehicle's battery capacity per step and sorted (CU/kWh, step)."""

    limit_kwh: float
    opportunities: tuple[tuple[float, int], ...]
    penalty: float

    def allocations(
        self, residual: float,
    ) -> Iterator[tuple[int, float, float]]:
        """Yield relaxed (step, battery kWh, unit cost) cheapest first."""
        if self.limit_kwh == 0:
            return
        for price, step in self.opportunities:
            if residual <= 0 or price > self.penalty:
                break
            amount = min(residual, self.limit_kwh)
            yield step, amount, price
            residual -= amount

    def estimate(self, residual: float) -> float:
        """Price the residual once, including any unmet battery demand."""
        costs = []
        for _, amount, price in self.allocations(residual):
            costs.append(amount * price)
            residual -= amount
        return fsum(costs) + residual * self.penalty


def future_windows(
    observation: StationObservation, public_info: PublicStationInfo,
) -> dict[int, FutureWindow]:
    """Prepare one future price order per active slot on a validated step."""
    eta = public_info.charging_efficiency
    penalty = public_info.shortage_penalty
    prices = public_info.prices_per_kwh
    t = observation.step
    if not isfinite(penalty) or penalty < 0:
        raise ValueError("Expected a finite nonnegative shortage penalty")
    if not isfinite(prices[t]) or prices[t] < 0:
        raise ValueError("Invalid current tariff")
    windows = {}
    for i, vehicle in enumerate(observation.slots):
        if vehicle is None or vehicle.remaining_demand_kwh == 0:
            continue
        limit = maximum_power_kw(observation, i) * public_info.step_hours
        opportunities = []
        for k in range(t + 1, t + vehicle.remaining_steps):
            if not isfinite(prices[k]) or prices[k] < 0:
                raise ValueError("Invalid future tariff before departure")
            opportunities.append((prices[k] / eta, k))
        windows[i] = FutureWindow(
            eta * limit, tuple(sorted(opportunities)), penalty,
        )
    return windows


def action_score(
    observation: StationObservation, public_info: PublicStationInfo,
    windows: dict[int, FutureWindow], action: JointAction,
) -> tuple[float, float, float, float]:
    """Return negative estimated cost and three maximizing tie criteria."""
    gains = battery_gains(observation, public_info, action)
    delivered = fsum(gains)
    price = public_info.prices_per_kwh[observation.step]
    current = price * delivered / public_info.charging_efficiency
    future = fsum(
        windows[i].estimate(vehicle.remaining_demand_kwh - gains[i])
        for i, vehicle in enumerate(observation.slots)
        if vehicle is not None and vehicle.remaining_demand_kwh > 0
    )
    return (
        -(current + future), delivered,
        -fsum(g * g for g in gains), -fsum(action),
    )


class PriceAwarePolicy:
    """Minimize current bill plus relaxed future bills and penalties."""

    def reset(self) -> None:
        """Keep no episode state or persistent tariff cache."""

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Score feasible joint commands against the same future windows."""
        indices = scoring_indices(observation, public_info)
        windows = future_windows(observation, public_info)
        return best_index({
            i: action_score(observation, public_info, windows,
                            public_info.action_space[i])
            for i in indices
        })
