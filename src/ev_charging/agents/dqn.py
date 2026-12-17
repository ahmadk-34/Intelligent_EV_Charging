"""Masked deep control over public features and packed replay transitions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from random import Random
from time import perf_counter

from ev_charging.agents.network import NetworkSpec
from ev_charging.agents.replay import ActionMask, ReplayBuffer, Transition
from ev_charging.agents.torch_network import TorchActionValueNetwork, torch
from ev_charging.config import SimulationConfig
from ev_charging.provenance import phase5_seeds
from ev_charging.training import Exploration


@dataclass(frozen=True, slots=True)
class DQNConfig:
    """Pilot settings. Frequencies count decisions, sync counts updates."""

    chargers: int = 1
    hidden: tuple[int, ...] = (128, 128)
    activation: str = "relu"
    capacity: int = 512
    warmup: int = 32
    batch: int = 16
    frequency: int = 4
    sync: int = 8
    optimizer: str = "adam"
    learning_rate: float = 0.001
    huber_delta: float | None = 1.0
    exploration: Exploration = Exploration("linear", 0.8, 0.1)
    decay_decisions: int = 192
    master: int = 5405
    run: int = 0

    def __post_init__(self) -> None:
        """Validate dimensions, probability schedule and reachable thresholds."""
        SimulationConfig.for_station(self.chargers)
        NetworkSpec(8 + 10*self.chargers, 3**self.chargers, self.hidden,
                    self.activation)
        phase5_seeds(self.master, self.run)
        if not isinstance(self.exploration, Exploration):
            raise ValueError("Expected an exploration schedule")
        if self.optimizer not in ("sgd", "adam"):
            raise ValueError("Expected sgd or adam")
        for count in (self.capacity, self.batch, self.frequency, self.sync,
                      self.decay_decisions):
            if type(count) is not int or count < 1:
                raise ValueError("Expected positive integer counts")
        if (type(self.warmup) is not int or not 0 <= self.warmup <= self.capacity
                or self.batch > self.capacity):
            raise ValueError("Unreachable replay settings")
        numbers = [self.learning_rate]
        if self.huber_delta is not None:
            numbers.append(self.huber_delta)
        for x in numbers:
            if type(x) not in (float, int) or not 0 < x < float("inf"):
                raise ValueError("Expected positive finite optimizer settings")


@dataclass(frozen=True, slots=True)
class Update:
    """One optimizer step with pre-step diagnostics and post-step sync flag."""

    decision: int
    update: int
    replay_size: int
    loss: float
    mean_td: float
    mean_abs_td: float
    max_abs_td: float
    max_abs_q: float
    max_abs_target: float
    gradient_norm: float
    synced: bool


def features_tensor(rows: object) -> torch.Tensor:
    """Materialize encoded public vectors as explicit CPU binary64."""
    return torch.tensor(rows, dtype=torch.float64, device="cpu")


class DQN:
    """One independent online learner. Only observe writes to replay."""

    def __init__(self, config: DQNConfig) -> None:
        if not isinstance(config, DQNConfig):
            raise ValueError("Expected DQNConfig")
        self.config = config
        self.gamma = SimulationConfig.for_station(config.chargers).discount_factor
        self.seeds = phase5_seeds(config.master, config.run)
        self.explore = Random(self.seeds["exploration"])
        self.ties = Random(self.seeds["ties"])
        self.online = TorchActionValueNetwork.for_station(
            config.chargers, config.hidden, config.activation,
            self.seeds["initialization"])
        self.target = TorchActionValueNetwork(self.online.to_reference())
        for p in self.target.parameters():
            p.requires_grad_(False)
        spec = self.online.spec
        self.replay = ReplayBuffer(config.capacity, seed=self.seeds["replay"],
                                   features=spec.inputs, actions=spec.outputs)
        method = torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
        self.optimizer = method(self.online.parameters(), lr=config.learning_rate,
                                foreach=False)
        self.decisions = self.updates = 0
        self.seconds: Counter[str] = Counter()
        self.near_ties = 0
        self.failure: str | None = None

    @property
    def epsilon(self) -> float:
        """Exploration at the next decision, without resetting between days."""
        length = self.config.decay_decisions
        return self.config.exploration.at(min(self.decisions, length - 1), length)

    def select(self, state: tuple[float, ...], mask: tuple[bool, ...]) -> int:
        """Use only the current public encoding and Boolean catalogue mask."""
        if self.failure:
            raise RuntimeError(self.failure)
        spec = self.online.spec
        if (type(state) is not tuple or len(state) != spec.inputs
                or any(type(x) is not float or not isfinite(x) for x in state)
                or type(mask) is not tuple or len(mask) != spec.outputs
                or not ActionMask.pack(mask).allows(0)):
            raise ValueError("Invalid live state or mask")
        if self.explore.random() < self.epsilon:
            return self.explore.choice([i for i, ok in enumerate(mask) if ok])
        choice = self.online.select(features_tensor(state), torch.tensor(mask),
                                    self.ties)
        self.near_ties += bool(choice.near_ties)
        return choice.action

    def _continuation(self, states: torch.Tensor,
                      masks: torch.Tensor) -> torch.Tensor:
        """Only live successors reach this masked maximum."""
        values = self.target.forward(states)
        return self.target.masked(values, masks).amax(dim=1)

    def targets(self, batch: tuple[Transition, ...]) -> torch.Tensor:
        """Build stopped targets with no inference on terminal successors."""
        spec = self.online.spec
        if not batch or any(
            not isinstance(t, Transition) or t.features != spec.inputs
            or t.actions != spec.outputs for t in batch
        ):
            raise ValueError("Expected transitions for one station")
        with torch.no_grad():
            y = features_tensor([t.reward for t in batch])
            live = [i for i, t in enumerate(batch) if not t.terminal]
            if live:
                states = features_tensor([batch[i].next_state for i in live])
                masks = torch.tensor([batch[i].next_mask.unpack() for i in live])
                y[live] += self.gamma * self._continuation(states, masks)
            if not y.isfinite().all().item():
                raise ArithmeticError("Nonfinite target")
            return y

    def _synchronize(self) -> None:
        """Hard-copy complete tensors while keeping disjoint parameter storage."""
        with torch.no_grad():
            for dst, src in zip(self.target.parameters(), self.online.parameters(),
                                strict=True):
                dst.copy_(src)

    def observe(self, transition: Transition) -> Update | None:
        """Append once, sample on the decision clock and abort failed fits."""
        if self.failure:
            raise RuntimeError(self.failure)
        cfg = self.config
        start = perf_counter()
        self.replay.append(transition)
        self.decisions += 1
        self.seconds["insert"] += perf_counter() - start
        if (self.decisions % cfg.frequency
                or not self.replay.ready(max(cfg.warmup, cfg.batch))):
            return None
        start = perf_counter()
        batch = self.replay.sample(cfg.batch)
        self.seconds["sampling"] += perf_counter() - start
        try:
            return self._update(batch)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            self.failure = (f"Decision {self.decisions}, completed updates "
                            f"{self.updates}: {exc}")
            raise

    def _update(self, batch: tuple[Transition, ...]) -> Update:
        """Compute one semi-gradient step and validate optimizer state."""
        start = perf_counter()
        y = self.targets(batch)
        self.seconds["targets"] += perf_counter() - start
        start = perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        x = features_tensor([t.state for t in batch])
        masks = torch.tensor([t.mask.unpack() for t in batch])
        actions = torch.tensor([t.action for t in batch], dtype=torch.int64)
        values = self.online.forward(x)
        loss = self.online.action_loss(values, masks, actions, y,
                                       huber_delta=self.config.huber_delta)
        td = y - values.detach().gather(1, actions[:, None]).flatten()
        self.seconds["forward_loss"] += perf_counter() - start
        start = perf_counter()
        loss.backward()
        params = tuple(self.online.parameters())
        norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(p.grad) for p in params
        ])).item()
        if not isfinite(norm):
            raise ArithmeticError("Nonfinite gradient norm")
        self.seconds["backward"] += perf_counter() - start
        start = perf_counter()
        self.optimizer.step()
        state = [v for row in self.optimizer.state.values()
                 for v in row.values() if torch.is_tensor(v)]
        if any(not v.detach().isfinite().all().item() for v in (*params, *state)):
            raise ArithmeticError("Nonfinite optimizer state or parameter")
        self.updates += 1
        sync = self.updates % self.config.sync == 0
        if sync:
            self._synchronize()
        self.seconds["optimizer"] += perf_counter() - start
        return Update(self.decisions, self.updates, len(self.replay),
                      loss.item(), td.mean().item(), td.abs().mean().item(),
                      td.abs().max().item(), values.detach().abs().max().item(),
                      y.abs().max().item(), norm, sync)
