"""One-step masked Q-learning over the public station interface."""

from dataclasses import KW_ONLY, dataclass

from ev_charging.agents.action_values import SparseQTable, _finite
from ev_charging.environment.station import StationObservation


@dataclass(frozen=True, slots=True)
class QUpdate:
    """Values from one verified backup, all in reward units."""

    previous_value: float
    target: float
    td_error: float
    new_value: float


@dataclass(frozen=True, slots=True)
class QLearning:
    """Update a shared table independently of behavior action selection."""

    table: SparseQTable
    _: KW_ONLY
    learning_rate: float
    discount_factor: float

    def __post_init__(self) -> None:
        """Validate the table and explicit per-transition parameters."""
        if not isinstance(self.table, SparseQTable):
            raise ValueError("Expected a sparse Q-table")
        if not 0 < _finite(self.learning_rate) <= 1:
            raise ValueError("Learning rate must be in (0, 1]")
        if not 0 <= _finite(self.discount_factor) <= 1:
            raise ValueError("Discount factor must be in [0, 1]")

    def update(
        self,
        observation: StationObservation,
        action_id: int,
        reward: float,
        next_observation: StationObservation,
        terminated: bool,
    ) -> QUpdate:
        """Validate one station step and write only its executed pair."""
        if type(terminated) is not bool:
            raise ValueError("Expected a Boolean termination flag")
        reward = _finite(reward)
        encoder = self.table.encoder
        state = encoder.encode(observation)
        if state is None:
            raise ValueError("Cannot update from a terminal observation")
        # Raw lookup validates the permanent ID before indexing the mask.
        previous = self.table.get(state, action_id)
        if not observation.action_mask[action_id]:
            raise ValueError("Executed action is infeasible")

        if terminated:
            if encoder.encode(next_observation) is not None:
                raise ValueError("Expected the terminal station boundary")
            target = reward
        else:
            # max_value validates a live successor and uses only legal IDs.
            best = self.table.max_value(next_observation)
            target = _finite(reward + self.discount_factor * best)
        if next_observation.step != observation.step + 1:
            raise ValueError("Expected consecutive station boundaries")

        # Finish all reads before writing, even if both keys coincide.
        error = _finite(target - previous)
        new = target if self.learning_rate == 1 else _finite(
            previous + self.learning_rate * error
        )
        result = QUpdate(previous, target, error, new)
        self.table.set(state, action_id, new)
        return result
