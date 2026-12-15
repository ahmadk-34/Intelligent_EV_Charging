"""Earliest deadline first with simultaneous, discrete charging commands."""

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import priority_index, scoring_indices


class EDFPolicy:
    """Prioritize the nearest departure, breaking ties by slot index."""

    def reset(self) -> None:
        """Keep no episode state."""

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Use remaining eligible intervals, including the current one."""
        indices = scoring_indices(observation, public_info)
        deadlines = sorted(
            (vehicle.remaining_steps, i)
            for i, vehicle in enumerate(observation.slots)
            if vehicle is not None and vehicle.remaining_demand_kwh > 0
        )
        return priority_index(
            observation, public_info, indices, [i for _, i in deadlines],
        )
