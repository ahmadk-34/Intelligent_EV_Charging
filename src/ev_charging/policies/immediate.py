"""Greedy useful battery delivery at the current decision boundary."""

from math import fsum

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import (
    battery_gains, best_index, scoring_indices,
)


class ImmediateChargingPolicy:
    """Maximize total gain, then favor balanced gains and lower requests."""

    def reset(self) -> None:
        """Keep no episode state."""

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Score feasible joint commands using only this interval."""
        scores = {}
        for index in scoring_indices(observation, public_info):
            action = public_info.action_space[index]
            gains = battery_gains(observation, public_info, action)
            scores[index] = (
                fsum(gains), -fsum(g * g for g in gains), -fsum(action),
            )
        return best_index(scores)
