"""Masked network policy with Phase 4's seeded uniform tie-breaking.

Step 5.3 adopts the Phase 4 rule: among the feasible actions attaining
the exact maximum value, choose uniformly from a private, replayable
random stream. ``EpsilonGreedyPolicy`` in
:mod:`ev_charging.agents.action_values` applies the same rule to a sparse
table. The tie distribution agrees even when RNG consumption differs.

Separate generators isolate mutable state. Use distinct seeds for the
different roles. Equal seeds can reproduce the same underlying draws.

No learning happens in this module. It selects actions only.
"""

from math import isfinite
from random import Random

from ev_charging.agents.features import StationFeatureEncoder
from ev_charging.agents.network import ActionValueNetwork
from ev_charging.environment.station import (
    PublicStationInfo,
    StationObservation,
)


def maximizers(
    values: list[float] | tuple[float, ...], mask: tuple[bool, ...],
) -> tuple[int, ...]:
    """Feasible action IDs attaining the exact maximum value.

    Equality is exact, matching the Phase 4 tabular rule. Two actions tie
    only when their predicted values are numerically equal, which happens
    routinely with a freshly initialized network and with masked rows
    that share a value.
    """
    if len(values) != len(mask) or not mask:
        raise ValueError("Expected one value per permanent action")
    if not all(type(m) is bool for m in mask):
        raise ValueError("Mask entries must be booleans")
    feasible = [i for i, allowed in enumerate(mask) if allowed]
    if not feasible:
        raise ValueError("No feasible action; a terminal state has no action")
    if not all(type(values[i]) in (int, float) and isfinite(values[i])
               for i in feasible):
        raise ValueError("Feasible values must be finite numbers")
    best = max(values[i] for i in feasible)
    return tuple(i for i in feasible if values[i] == best)


def select_uniform(
    network: ActionValueNetwork, features: list[float] | tuple[float, ...],
    mask: tuple[bool, ...], rng: Random,
) -> int:
    """Greedy choice with a uniform draw among the feasible maxima."""
    if not isinstance(rng, Random):
        raise ValueError("Supply an explicit random.Random stream")
    if len(mask) != network.outputs:
        raise ValueError("Mask does not match the output width")
    best = maximizers(network.forward(features), tuple(mask))
    return best[0] if len(best) == 1 else rng.choice(best)


class MaskedGreedyPolicy:
    """Greedy network policy over the permanent catalogue.

    Implements the project's ``SchedulingPolicy`` contract, so it can be
    driven by the same recorder and benchmark code as every Phase 3
    baseline and the Phase 4 tabular agents.
    """

    def __init__(
        self, network: ActionValueNetwork, encoder: StationFeatureEncoder, *,
        seed: int,
    ) -> None:
        """Bind a network, an encoder and a private policy stream."""
        if not isinstance(network, ActionValueNetwork):
            raise ValueError("Expected an action-value network")
        if not isinstance(encoder, StationFeatureEncoder):
            raise ValueError("Expected a station feature encoder")
        if type(seed) is not int or seed is True or seed is False:
            raise ValueError("Supply an explicit integer policy seed")
        if encoder.dimension != network.inputs:
            raise ValueError(
                f"Encoder emits {encoder.dimension} features but the network "
                f"expects {network.inputs}"
            )
        if len(encoder.public_info.action_space) != network.outputs:
            raise ValueError(
                "Network outputs do not match the permanent catalogue"
            )
        self._network = network
        self._encoder = encoder
        self._seed = seed
        self._rng = Random(seed)

    def reset(self) -> None:
        """Rewind policy randomness, leaving the network weights alone."""
        self._rng.seed(self._seed)

    def select_action(
        self, observation: StationObservation, public_info: PublicStationInfo,
    ) -> int:
        """Return a feasible permanent ID, refusing a terminal snapshot."""
        if public_info != self._encoder.public_info:
            raise ValueError("Public settings differ from the encoder's")
        return select_uniform(
            self._network, self._encoder.encode(observation),
            observation.action_mask, self._rng,
        )
