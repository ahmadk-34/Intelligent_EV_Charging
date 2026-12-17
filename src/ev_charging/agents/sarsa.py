"""On-policy temporal-difference control for one charging point."""

from dataclasses import KW_ONLY, dataclass

from ev_charging.agents.action_values import SparseQTable, _finite
from ev_charging.agents.q_learning import QUpdate
from ev_charging.environment.station import StationObservation


@dataclass(frozen=True, slots=True)
class SARSA:
    """Learn from an executed ID and the behavior policy's pending ID."""

    table: SparseQTable
    _: KW_ONLY
    learning_rate: float
    discount_factor: float

    def __post_init__(self) -> None:
        """Require the same parameter ranges as the Q-learning updater."""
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
        next_action_id: int | None = None,
    ) -> QUpdate:
        """Apply one sample. Carry the supplied live next ID into execution."""
        if type(terminated) is not bool:
            raise ValueError("Expected a Boolean termination flag")
        reward = _finite(reward)
        encoder = self.table.encoder
        state = encoder.encode(observation)
        if state is None:
            raise ValueError("Cannot update from a terminal observation")
        successor = encoder.encode(next_observation)
        if next_observation.step != observation.step + 1:
            raise ValueError("Expected consecutive station boundaries")
        if terminated != (successor is None):
            raise ValueError("Termination disagrees with the next observation")

        # get validates the permanent ID, including its type and bounds.
        previous = self.table.get(state, action_id)
        if not observation.action_mask[action_id]:
            raise ValueError("Executed action is infeasible")
        if successor is None:
            if next_action_id is not None:
                raise ValueError("A terminal transition has no next action")
            target = reward
        else:
            if next_action_id is None:
                raise ValueError("Supply the selected next action")
            continuation = self.table.get(successor, next_action_id)
            if not next_observation.action_mask[next_action_id]:
                raise ValueError("Selected next action is infeasible")
            target = _finite(reward + self.discount_factor * continuation)

        # The two keys, and even both IDs, may coincide.
        error = _finite(target - previous)
        new = target if self.learning_rate == 1 else _finite(
            previous + self.learning_rate * error
        )
        result = QUpdate(previous, target, error, new)
        self.table.set(state, action_id, new)
        return result
