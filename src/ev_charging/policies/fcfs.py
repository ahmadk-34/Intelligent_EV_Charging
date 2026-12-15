"""Preemptive interval allocation by observed admission order."""

from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.policies._shared import priority_index, scoring_indices


class FCFSPolicy:
    """Track public occupancy from step zero through each live boundary."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget the last boundary and each slot's (arrival, departure)."""
        self._step = -1
        self._stays: tuple[tuple[int, int] | None, ...] = ()

    def _observe_stays(
        self, observation: StationObservation,
    ) -> tuple[tuple[int, int] | None, ...]:
        """Keep survivors and date new arrivals, including slot reuse."""
        step = observation.step
        if step not in (self._step, self._step + 1):
            raise ValueError("Reset FCFS and observe every step from zero")
        if self._stays and len(self._stays) != len(observation.slots):
            raise ValueError("Station size changed during the episode")
        stays = []
        for i, vehicle in enumerate(observation.slots):
            old = self._stays[i] if self._stays else None
            if old is not None and old[1] > step:
                if vehicle is None or step + vehicle.remaining_steps != old[1]:
                    raise ValueError("Occupant left early or deadline changed")
                stays.append(old)
            elif vehicle is None:
                stays.append(None)
            else:
                stays.append((step, step + vehicle.remaining_steps))
        return tuple(stays)

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Prioritize older eligible occupants, then minimize requested kW."""
        indices = scoring_indices(observation, public_info)
        stays = self._observe_stays(observation)
        priority = sorted(
            (stay[0], i)
            for i, (stay, vehicle) in enumerate(zip(stays, observation.slots))
            if stay is not None and vehicle is not None
            and vehicle.remaining_demand_kwh > 0
        )
        selected = priority_index(
            observation, public_info, indices, [i for _, i in priority],
        )
        self._step, self._stays = observation.step, stays
        return selected
