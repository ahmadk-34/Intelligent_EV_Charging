"""Double DQN changes only the live-row continuation value."""

from __future__ import annotations

from random import Random

from ev_charging.agents.dqn import DQN, DQNConfig, torch


class DoubleDQN(DQN):
    """Choose with online scores, evaluate with independent frozen weights."""

    def __init__(self, config: DQNConfig) -> None:
        super().__init__(config)
        # Phase 5 reserves the low three bits for role tags 0 through 4.
        self.seeds["bootstrap"] = (self.seeds["ties"] & ~7) | 5
        self.bootstrap = Random(self.seeds["bootstrap"])
        self.bootstrap_ties = 0
        self.bootstrap_near = 0

    def _continuation(self, states: torch.Tensor,
                      masks: torch.Tensor) -> torch.Tensor:
        """Inherit terminal filtering and no-grad from DQN.targets."""
        scores = self.online.masked(self.online.forward(states), masks)
        best, indices = scores.max(dim=1)
        exact = scores == best[:, None]
        near = torch.isclose(scores, best[:, None], rtol=2e-12, atol=2e-12)
        self.bootstrap_near += (near & ~exact & masks).any(dim=1).sum().item()
        # Only exact ties need a Python RNG call, in live batch order.
        tied = torch.where(exact.sum(dim=1) > 1)[0].tolist()
        self.bootstrap_ties += len(tied)
        for i in tied:
            indices[i] = self.bootstrap.choice(torch.where(exact[i])[0].tolist())
        target = self.target.forward(states)
        return target.gather(1, indices[:, None]).flatten()
