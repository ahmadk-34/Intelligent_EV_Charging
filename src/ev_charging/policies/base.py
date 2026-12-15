"""Public decision boundary shared by online scheduling policies."""

from typing import Protocol

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)


class SchedulingPolicy(Protocol):
    """A driver resets the policy before passing live station snapshots."""

    def reset(self) -> None:
        """Restore episode-local state, including any policy random stream."""
        ...

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Return a feasible permanent ID or reject a terminal observation."""
        ...
