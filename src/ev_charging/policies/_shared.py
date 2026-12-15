"""Shared public mask checks, one-interval predictions and tie handling."""

from math import fsum, isclose, isfinite

from ev_charging.environment.station import (
    JointAction, PublicStationInfo, StationObservation,
)


def feasible_indices(
    observation: StationObservation, public_info: PublicStationInfo,
) -> list[int]:
    """Check public decision fields without recomputing physical limits."""
    step = observation.step
    prices = public_info.prices_per_kwh
    actions = public_info.action_space
    mask = observation.action_mask
    if type(step) is not int or not 0 <= step <= len(prices):
        raise ValueError("Observation step outside the published horizon")
    if not actions or len(mask) != len(actions):
        raise ValueError("Expected one mask entry per permanent action")
    if any(type(flag) is not bool for flag in mask):
        raise ValueError("Action mask entries must be Boolean")
    if step == len(prices):
        if (
            observation.price_per_kwh is not None
            or any(mask)
            or observation.feasible_actions
        ):
            raise ValueError("Terminal state cannot have a price or actions")
        raise RuntimeError("Cannot select an action after termination")
    if (
        observation.price_per_kwh != prices[step]
        or observation.grid_capacity_kw != public_info.grid_capacity_kw
    ):
        raise ValueError("Observation disagrees with public price or capacity")
    if not mask[0] or actions[0] != (0,) * len(observation.slots):
        raise ValueError("A live station must allow idle at index zero")
    indices = [i for i, allowed in enumerate(mask) if allowed]
    if tuple(actions[i] for i in indices) != observation.feasible_actions:
        raise ValueError("Mask and feasible actions disagree")
    return indices


def scoring_indices(
    observation: StationObservation, public_info: PublicStationInfo,
) -> list[int]:
    """Validate live slot fields before gain prediction and tracking."""
    indices = feasible_indices(observation, public_info)
    if not (
        isfinite(public_info.step_hours) and public_info.step_hours > 0
        and 0 < public_info.charging_efficiency <= 1
    ):
        raise ValueError("Invalid interval length or charging efficiency")
    remaining = len(public_info.prices_per_kwh) - observation.step
    for vehicle in observation.slots:
        if vehicle is not None and (
            type(vehicle.remaining_steps) is not int
            or not 1 <= vehicle.remaining_steps <= remaining
            or not isfinite(vehicle.remaining_demand_kwh)
            or vehicle.remaining_demand_kwh < 0
        ):
            raise ValueError("Invalid remaining time or battery demand")
    return indices


def maximum_power_kw(observation: StationObservation, slot: int) -> float:
    """Largest legal discrete request with other points free to idle."""
    return max(action[slot] for action in observation.feasible_actions)


def battery_gains(
    observation: StationObservation, public_info: PublicStationInfo,
    action: JointAction,
) -> tuple[float, ...]:
    """Predict battery kWh by slot for an already feasible public command."""
    return tuple(
        0.0 if vehicle is None else min(
            vehicle.remaining_demand_kwh,
            public_info.charging_efficiency * (power * public_info.step_hours),
        )
        for vehicle, power in zip(observation.slots, action, strict=True)
    )


def best_index(scores: dict[int, tuple[float, ...]]) -> int:
    """Maximize each coordinate in turn, then minimize permanent ID."""
    candidates = list(scores)
    for column in range(len(scores[candidates[0]])):
        if len(candidates) == 1:
            break
        best = max(scores[i][column] for i in candidates)
        # Anchor ties at this stage's optimum to avoid chaining near ties.
        candidates = [
            i for i in candidates
            if isclose(scores[i][column], best, rel_tol=1e-12)
        ]
    return min(candidates)


def priority_index(
    observation: StationObservation, public_info: PublicStationInfo,
    indices: list[int], priority: list[int],
) -> int:
    """Maximize gains in slot priority order, then minimize kW and ID."""
    scores = {}
    for index in indices:
        action = public_info.action_space[index]
        gains = battery_gains(observation, public_info, action)
        scores[index] = tuple(gains[i] for i in priority) + (-fsum(action),)
    return best_index(scores)
