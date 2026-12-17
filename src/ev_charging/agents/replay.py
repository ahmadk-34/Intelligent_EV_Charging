"""Experience replay for multi-charger value approximation.

Step 5.3 infrastructure only. This module stores validated transitions
and draws uniform mini-batches without replacement. It computes no
temporal-difference target, holds no target network and runs no training
loop; those belong to a later step.

Lecture 7 p. 43 defines the mechanism: store experience, sample past
transitions, apply an SGD update, and reuse old data. Lecture 8 p. 17
gives the reason: replay reduces the correlation between consecutive
updates and supports mini-batches instead of plain SGD. Lecture 7 p. 43
also states the cost that comes with it, and Lecture 8 p. 18 makes it
explicit: the buffer holds data from a mixture of past policies, so
replay is what adds the off-policy corner of the deadly triad.

Nothing here stores a simulator, a scenario seed, an offer stream or any
other privileged object. A transition holds encoded public features,
feasibility masks, one permanent action ID, one reward and one flag.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random

MAX_ACTIONS = 3 ** 6


def _finite(value: float) -> bool:
    """Reject booleans, non-numeric inputs and non-finite readings."""
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True, slots=True)
class ActionMask:
    """A feasibility mask packed into one integer, exact semantics kept.

    A tuple of 729 booleans costs several kilobytes once the pointer
    array is counted. The same information is 729 bits, which CPython
    stores in roughly a hundred bytes. ``bits`` is a non-negative integer
    whose bit ``i`` is set when permanent action ``i`` is feasible, and
    ``size`` is the catalogue width so trailing zeros stay meaningful.
    """

    bits: int
    size: int

    def __post_init__(self) -> None:
        """Keep the packed value inside the declared catalogue width."""
        if type(self.size) is not int or not 1 <= self.size <= MAX_ACTIONS:
            raise ValueError("Mask size outside the permanent catalogue")
        if type(self.bits) is not int or self.bits < 0:
            raise ValueError("Mask bits must be a non-negative integer")
        if self.bits >> self.size:
            raise ValueError("Mask has bits beyond the catalogue width")

    @classmethod
    def pack(cls, mask: Sequence[bool]) -> "ActionMask":
        """Pack a boolean sequence, rejecting non-boolean entries."""
        if not mask:
            raise ValueError("Expected a nonempty mask")
        bits = 0
        for index, allowed in enumerate(mask):
            if type(allowed) is not bool:
                raise ValueError("Mask entries must be booleans")
            if allowed:
                bits |= 1 << index
        return cls(bits, len(mask))

    def unpack(self) -> tuple[bool, ...]:
        """Recover the original boolean tuple exactly."""
        return tuple(bool(self.bits >> i & 1) for i in range(self.size))

    def allows(self, index: int) -> bool:
        """Whether one permanent action ID is feasible."""
        if type(index) is not int or not 0 <= index < self.size:
            raise ValueError("Action ID outside the catalogue")
        return bool(self.bits >> index & 1)

    @property
    def count(self) -> int:
        """Number of feasible commands."""
        return self.bits.bit_count()

    @property
    def empty(self) -> bool:
        """True when no command is feasible, which marks a terminal state."""
        return self.bits == 0


@dataclass(frozen=True, slots=True)
class Transition:
    """One validated step, immutable and free of simulator references.

    ``state`` and ``next_state`` are encoded public feature vectors.
    ``action`` is a permanent catalogue ID that was feasible under
    ``mask``. ``terminal`` records whether the successor closed the day,
    in which case ``next_mask`` admits no command.
    """

    state: tuple[float, ...]
    mask: ActionMask
    action: int
    reward: float
    next_state: tuple[float, ...]
    next_mask: ActionMask
    terminal: bool

    def __post_init__(self) -> None:
        """Validate shapes, finiteness, feasibility and terminal logic."""
        if not isinstance(self.mask, ActionMask) or not isinstance(
            self.next_mask, ActionMask
        ):
            raise ValueError("Masks must be packed ActionMask values")
        for vector in (self.state, self.next_state):
            if type(vector) is not tuple or not vector:
                raise ValueError("States must be nonempty tuples")
            if not all(map(_finite, vector)):
                raise ValueError("States must contain finite numbers")
        if len(self.state) != len(self.next_state):
            raise ValueError("Successor state has a different width")
        if self.mask.size != self.next_mask.size:
            raise ValueError("Successor mask has a different width")
        if type(self.terminal) is not bool:
            raise ValueError("terminal must be a boolean")
        if not _finite(self.reward):
            raise ValueError("Reward must be a finite number")
        if self.mask.empty:
            raise ValueError("No action was available in the current state")
        if not self.mask.allows(self.action):
            raise ValueError(
                f"Action {self.action} was infeasible when it was executed"
            )
        # A closed day admits no command; a live successor must admit the
        # idle vector at least. The approved MDP guarantees both.
        if self.terminal != self.next_mask.empty:
            raise ValueError(
                "terminal must agree with an empty successor mask"
            )

        if not self.mask.allows(0) or (
            not self.terminal and not self.next_mask.allows(0)
        ):
            raise ValueError("A live mask must allow idle")

    @property
    def features(self) -> int:
        """Encoded feature width this transition was built for."""
        return len(self.state)

    @property
    def actions(self) -> int:
        """Permanent catalogue width this transition was built for."""
        return self.mask.size


def build(
    state: Sequence[float], mask: Sequence[bool], action: int, reward: float,
    next_state: Sequence[float], next_mask: Sequence[bool], terminal: bool,
) -> Transition:
    """Pack and validate one transition from plain sequences.

    Inputs are copied into tuples and packed integers, so a caller that
    later mutates its own lists cannot change what was stored.
    """
    if type(action) is not int or action is True or action is False:
        raise ValueError("Action must be a plain integer catalogue ID")
    return Transition(
        state=tuple(float(v) for v in _checked(state)),
        mask=ActionMask.pack(mask),
        action=action,
        reward=float(reward) if _finite(reward) else reward,
        next_state=tuple(float(v) for v in _checked(next_state)),
        next_mask=ActionMask.pack(next_mask),
        terminal=terminal,
    )


def _checked(values: Sequence[float]) -> Sequence[float]:
    """Reject a non-sequence before the tuple conversion hides the type."""
    if isinstance(values, (str, bytes)) or not isinstance(
        values, (list, tuple)
    ):
        raise ValueError("Expected a list or tuple of features")
    if not all(map(_finite, values)):
        raise ValueError("States must contain finite numbers")
    return values


class ReplayBuffer:
    """Bounded circular store with a private, reproducible sample stream.

    The buffer is bound to one station configuration: the first accepted
    transition fixes the feature width and catalogue width, and every
    later transition must match. That prevents a one-point and a
    six-point representation from mixing in one batch.
    """

    def __init__(
        self, capacity: int, *, seed: int, features: int | None = None,
        actions: int | None = None,
    ) -> None:
        """Bind a capacity, a dedicated stream and an optional shape."""
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if type(seed) is not int or seed is True or seed is False:
            raise ValueError("Supply an explicit integer replay seed")
        for value in (features, actions):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Declared widths must be positive integers")
        self._capacity = capacity
        self._seed = seed
        self._rng = Random(seed)
        self._items: list[Transition] = []
        self._cursor = 0
        self._added = 0
        self._declared = (features, actions)
        self._features = features
        self._actions = actions

    # -------------------------------------------------------------- shape

    @property
    def capacity(self) -> int:
        """Maximum stored transitions before the oldest is replaced."""
        return self._capacity

    @property
    def added(self) -> int:
        """Total transitions ever appended, including evicted ones."""
        return self._added

    @property
    def features(self) -> int | None:
        """Bound feature width, or None before the first transition."""
        return self._features

    @property
    def actions(self) -> int | None:
        """Bound catalogue width, or None before the first transition."""
        return self._actions

    @property
    def full(self) -> bool:
        """Whether the next append will evict the oldest transition."""
        return len(self._items) == self._capacity

    def __len__(self) -> int:
        """Stored transitions, never above the capacity."""
        return len(self._items)

    def __iter__(self) -> Iterator[Transition]:
        """Iterate from oldest to newest, which is the eviction order."""
        if not self.full:
            return iter(tuple(self._items))
        return iter(tuple(self._items[self._cursor:]
                          + self._items[:self._cursor]))

    # ------------------------------------------------------------- writing

    def append(self, transition: Transition) -> None:
        """Store one transition, replacing the oldest once full."""
        self.extend((transition,))

    def extend(self, transitions: Sequence[Transition]) -> None:
        """Validate the entire batch before committing shape or data."""
        batch = tuple(transitions)
        features, actions = self._features, self._actions
        for item in batch:
            if not isinstance(item, Transition):
                raise ValueError("Expected a validated Transition")
            if features is None:
                features = item.features
            if actions is None:
                actions = item.actions
            if item.features != features or item.actions != actions:
                raise ValueError(
                    f"Transition shape {item.features}x{item.actions} "
                    f"does not match the buffer's {features}x{actions}"
                )
        self._features, self._actions = features, actions
        for item in batch:
            self._store(item)

    def _store(self, transition: Transition) -> None:
        """Write one already validated item in circular FIFO order."""
        if self.full:
            self._items[self._cursor] = transition
            self._cursor = (self._cursor + 1) % self._capacity
        else:
            self._items.append(transition)
        self._added += 1

    # ------------------------------------------------------------ sampling

    def ready(self, warmup: int) -> bool:
        """Whether enough experience has accumulated to start learning."""
        if type(warmup) is not int or warmup < 1:
            raise ValueError("warmup must be a positive integer")
        return len(self._items) >= warmup

    def sample(self, batch_size: int) -> tuple[Transition, ...]:
        """Draw a uniform mini-batch without replacement.

        Lecture 8 p. 16 notes that mini-batches usually work better than
        single samples. Sampling without replacement keeps one stored
        transition from appearing twice in the same gradient step.
        """
        if type(batch_size) is not int or batch_size is True or (
            batch_size is False
        ):
            raise ValueError("batch_size must be a plain integer")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if batch_size > len(self._items):
            raise ValueError(
                f"Requested {batch_size} transitions but only "
                f"{len(self._items)} are stored"
            )
        return tuple(self._rng.sample(self._items, batch_size))

    def reset_stream(self) -> None:
        """Rewind the sampling stream without discarding experience."""
        self._rng.seed(self._seed)

    def clear(self) -> None:
        """Keep declared widths and the stream, release inferred widths."""
        self._items.clear()
        self._cursor = 0
        self._added = 0
        self._features, self._actions = self._declared
