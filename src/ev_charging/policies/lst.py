"""Least continuous slack first under discrete charging constraints."""

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import (
    maximum_power_kw, priority_index, scoring_indices,
)


def slack_order(
    observation: StationObservation, public_info: PublicStationInfo,
) -> list[tuple[float, int, int]]:
    """Rank chargeable slots by (slack hours, remaining steps, slot).

    Use a validated live observation. A feasible individual level can
    always be paired with idle on every other slot under the shared cap.
    """
    priorities = []
    for i, vehicle in enumerate(observation.slots):
        if vehicle is None or vehicle.remaining_demand_kwh == 0:
            continue
        maximum_kw = maximum_power_kw(observation, i)
        if maximum_kw == 0:
            continue
        available = vehicle.remaining_steps * public_info.step_hours
        rate = maximum_kw * public_info.charging_efficiency
        required = vehicle.remaining_demand_kwh / rate
        priorities.append((available - required, vehicle.remaining_steps, i))
    # Exact tuple ordering keeps close but unequal slack values transitive.
    return sorted(priorities)


class LSTPolicy:
    """Recompute slack at every boundary, retaining negative values."""

    def reset(self) -> None:
        """Keep no episode state."""

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Give the least flexible chargeable vehicle first priority."""
        indices = scoring_indices(observation, public_info)
        order = slack_order(observation, public_info)
        return priority_index(
            observation, public_info, indices, [i for _, _, i in order],
        )
