"""Sparse one-point action values and masked epsilon-greedy decisions."""

from collections.abc import Iterator
from math import isfinite
from random import Random

from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)


def _finite(value: float) -> float:
    """Accept only built-in numbers representable as finite floats."""
    if type(value) not in (int, float):
        raise ValueError("Expected a finite number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("Number exceeds the float range") from error
    if not isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def _maximizers(values: dict[int, float]) -> tuple[int, ...]:
    """Keep all exact maxima in a nonempty, already masked row."""
    best = max(values.values())
    return tuple(index for index, value in values.items() if value == best)


class SparseQTable:
    """Store explicit assignments for one encoder and action catalogue."""

    def __init__(
        self, encoder: TabularEncoder, *, initial_value: float = 0.0,
    ) -> None:
        if not isinstance(encoder, TabularEncoder):
            raise ValueError("Expected a one-point tabular encoder")
        self._encoder = encoder
        self._initial_value = _finite(initial_value)
        self._rows: dict[TabularState, dict[int, float]] = {}

    @property
    def encoder(self) -> TabularEncoder:
        """Return the partition and public settings bound to this table."""
        return self._encoder

    @property
    def initial_value(self) -> float:
        """Return the estimate used for absent pairs."""
        return self._initial_value

    def entries(self) -> Iterator[tuple[TabularState, int, float]]:
        """Yield explicit assignments without exposing mutable rows."""
        for state, row in self._rows.items():
            for action_id, value in row.items():
                yield state, action_id, value

    @property
    def state_count(self) -> int:
        """Count distinct states with an explicit assignment."""
        return len(self._rows)

    @property
    def pair_count(self) -> int:
        """Count distinct assigned pairs, including explicit defaults."""
        return sum(len(row) for row in self._rows.values())

    def _check_pair(self, state: TabularState, action_id: int) -> None:
        """Require a live key and a permanent column for raw storage."""
        if not isinstance(state, TabularState):
            raise ValueError("Expected a live tabular state")
        size = len(self.encoder.public_info.action_space)
        if type(action_id) is not int or not 0 <= action_id < size:
            raise ValueError("Invalid permanent action ID")

    def get(self, state: TabularState, action_id: int) -> float:
        """Read a raw column, including masked IDs, without adding entries."""
        self._check_pair(state, action_id)
        row = self._rows.get(state)
        if row is None:
            return self._initial_value
        return row.get(action_id, self._initial_value)

    def set(self, state: TabularState, action_id: int, value: float) -> None:
        """Assign a raw column without performing a learning update."""
        self._check_pair(state, action_id)
        number = _finite(value)
        self._rows.setdefault(state, {})[action_id] = number

    def feasible_values(
        self, observation: StationObservation,
    ) -> dict[int, float]:
        """Return a detached legal row for a single validated snapshot."""
        # encode validates the whole mask against the current public limits.
        state = self.encoder.encode(observation)
        if state is None:
            raise ValueError("A terminal observation has no action values")
        return {
            index: self.get(state, index)
            for index, allowed in enumerate(observation.action_mask)
            if allowed
        }

    def max_value(self, observation: StationObservation) -> float:
        """Return the highest feasible estimate at a live decision."""
        return max(self.feasible_values(observation).values())

    def maximizers(self, observation: StationObservation) -> tuple[int, ...]:
        """Return every feasible maximizing ID in permanent order."""
        return _maximizers(self.feasible_values(observation))


class EpsilonGreedyPolicy:
    """Sample legal permanent IDs using a private, replayable stream."""

    def __init__(
        self, table: SparseQTable, *, epsilon: float, seed: int,
    ) -> None:
        if not isinstance(table, SparseQTable):
            raise ValueError("Expected a sparse Q-table")
        if type(seed) is not int:
            raise ValueError("Supply an explicit integer policy seed")
        self.set_epsilon(epsilon)
        self._table = table
        self._seed = seed
        self._rng = Random(seed)

    def set_epsilon(self, epsilon: float) -> None:
        """Change exploration without rewinding the policy stream."""
        value = _finite(epsilon)
        if not 0 <= value <= 1:
            raise ValueError("Epsilon must be in [0, 1]")
        self._epsilon = value

    def reset(self) -> None:
        """Rewind policy randomness while preserving all table values."""
        self._rng.seed(self._seed)

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Explore uniformly or choose uniformly among feasible maxima."""
        if public_info != self._table.encoder.public_info:
            raise ValueError("Public settings differ from the table's encoder")
        values = self._table.feasible_values(observation)
        if len(values) == 1:
            return next(iter(values))
        if self._rng.random() < self._epsilon:
            return self._rng.choice(tuple(values))
        return self._rng.choice(_maximizers(values))
