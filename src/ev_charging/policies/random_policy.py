"""Uniform random selection over feasible joint charging commands."""

from random import Random

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import feasible_indices


class RandomPolicy:
    """Choose each feasible permanent ID with equal probability."""

    def __init__(self, seed: int) -> None:
        if type(seed) is not int:
            raise ValueError("Supply an explicit integer policy seed")
        self._seed = seed
        self._rng = Random(seed)

    def reset(self) -> None:
        """Rewind the private stream to the constructor seed."""
        self._rng.seed(self._seed)

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Draw once per live interval, including idle-only intervals."""
        return self._rng.choice(feasible_indices(observation, public_info))
