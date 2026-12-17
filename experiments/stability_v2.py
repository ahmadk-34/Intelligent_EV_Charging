"""Durable observation of the existing learners, with no study advancement."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Callable, Iterator

from ev_charging.agents.double_dqn import DoubleDQN
from ev_charging.agents.dqn import DQN, Update, features_tensor, torch
from ev_charging.agents.features import StationFeatureEncoder
from ev_charging.agents.replay import Transition, build
from ev_charging.deep_episode import reconcile
from ev_charging.deep_training import canonical
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.evaluation.frozen import episode_record
from ev_charging.recording import Interval, Recording

LIMIT = 100_000
GUARDS = ("max_abs_q", "max_abs_td", "gradient_norm")


def durable(path: Path, record: dict) -> None:
    """Publish a new standalone record, never replacing an existing record."""
    with path.open("xb") as stream:
        stream.write(canonical(record).encode())
        stream.flush()
        os.fsync(stream.fileno())


class Journal:
    """Exclusive directory and append-only records with a rolling checksum."""

    def __init__(self, root: Path, header: dict):
        root.mkdir(parents=True, exist_ok=False)
        self.root = root
        self.chain = "0"*64
        self.closed = False
        self.day = self.update = 0
        self.log = root/"trace.jsonl"
        self.emit("start", schema="stability/2", **header)

    def emit(self, event: str, **data) -> None:
        if self.closed:
            raise RuntimeError("Closed evidence")
        record = dict(event=event, day=self.day, update=self.update, **data)
        body = canonical(record)
        checksum = sha256((self.chain+body).encode()).hexdigest()
        with self.log.open("ab") as stream:
            stream.write((checksum+" "+body+"\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.chain = checksum

    def fail(self, category: str, **detail) -> None:
        """Keep failures separate from successful scientific manifests."""
        if self.closed:
            raise RuntimeError("Already terminated")
        durable(self.root/"failed.json", dict(category=category, day=self.day,
                                             update=self.update, chain=self.chain,
                                             **detail))
        self.closed = True

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, kind, exc, traceback) -> None:
        if exc is not None and not self.closed:
            self.fail("exception", error=repr(exc))


def records(root: Path, *, partial: bool = False) -> Iterator[dict]:
    """Accept a torn last line only on explicit interrupted-prefix inspection."""
    chain = "0"*64
    with (root/"trace.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                if partial and not (root/"failed.json").exists():
                    return
                raise ValueError("Truncated trace")
            digest, body = line[:-1].split(b" ", 1)
            chain = sha256(chain.encode()+body).hexdigest()
            if chain.encode() != digest:
                raise ValueError("Changed journal record")
            yield json.loads(body)
    marker = root/"failed.json"
    if marker.exists() and json.loads(marker.read_bytes())["chain"] != chain:
        raise ValueError("Changed journal length")


def stats(x: torch.Tensor) -> list | None:
    """Count, minimum, mean and maximum, or null for an empty class."""
    if not x.numel():
        return None
    return [x.numel(), x.min().item(), x.mean().item(), x.max().item()]


def norms(model) -> list[float]:
    """Global norm followed by individual weight and bias norms."""
    with torch.no_grad():
        values = torch.stack([p.norm() for p in model.parameters()])
        return [values.norm().item(), *values.tolist()]


class Observer:
    """Attach diagnostics to one learner without a second optimizer or draw."""

    def attach(self, journal: Journal) -> None:
        self.journal = journal
        self.origins = OrderedDict()
        self.prefix = None
        journal.emit("initial", online=norms(self.online), target=norms(self.target),
                     seeds=self.seeds, config=asdict(self.config))

    def meter(self, item: Transition, shortage: float) -> Update | None:
        """Store external labels only for the lifetime of replay entries."""
        if len(self.origins) == self.config.capacity:
            self.origins.popitem(last=False)
        self.origins[id(item)] = (self.decisions+1, shortage > 1e-12)
        return self.observe(item)

    def targets(self, batch: tuple[Transition, ...]) -> torch.Tensor:
        """Use actual targets and sample identities. No new exploration or ties."""
        y = super().targets(batch)
        with torch.no_grad():
            q = self.online.forward(features_tensor([t.state for t in batch]))
            mask = torch.tensor([t.mask.unpack() for t in batch])
            chosen = torch.tensor([t.action for t in batch])
            selected = q.gather(1, chosen[:, None]).flatten()
            errors = y-selected
            origin = [self.origins[id(t)] for t in batch]
            penalty = torch.tensor([x[1] for x in origin])
            terminal = torch.tensor([t.terminal for t in batch])
            rewards = features_tensor([t.reward for t in batch])
            if (y.requires_grad or not torch.equal(y[terminal], rewards[terminal])
                    or len(set(origin)) != len(batch)):
                raise ArithmeticError("Target or sample invariant")
            index = int(q.abs().argmax().item())
            i, a = divmod(index, q.size(1))
            witness = dict(row=i, insertion=origin[i][0], action=a, q=q[i, a].item(),
                           feasible=bool(mask[i, a]), mask=batch[i].mask.bits,
                           sampled=batch[i].action, sampled_q=selected[i].item(),
                           reward=batch[i].reward, terminal=batch[i].terminal,
                           target=y[i].item(), td=errors[i].item())
            delta = self.config.huber_delta
            self.pending = dict(
                q=stats(q), feasible=stats(q[mask]), infeasible=stats(q[~mask]),
                above_limit=[dict(row=r, action=c, q=q[r, c].item(),
                                  feasible=bool(mask[r, c]), sampled=batch[r].action,
                                  insertion=origin[r][0])
                             for r, c in (q.abs() > LIMIT).nonzero().tolist()],
                selected=stats(selected), target_values=stats(y), td=stats(errors),
                terminal_count=int(terminal.sum()), penalties=int(penalty.sum()),
                saturated_penalties=(int((errors[penalty].abs() > delta).sum())
                                     if delta is not None else None),
                insertions=[x[0] for x in origin], witness=witness)
        return y

    def _update(self, batch: tuple[Transition, ...]) -> Update:
        self.pending = {}
        try:
            result = super()._update(batch)
        except Exception as exc:
            self.journal.emit("aborted_update", attempted=self.updates+1,
                              decision=self.decisions, error=repr(exc),
                              **self.pending)
            raise
        self.journal.update = result.update
        data = asdict(result)
        del data["update"]
        if (abs(self.pending["witness"]["q"]) != result.max_abs_q
                or any(p.requires_grad or p.grad is not None
                       for p in self.target.parameters())
                or self.optimizer.param_groups[0]["lr"] != self.config.learning_rate):
            raise ArithmeticError("Observer disagreement or learner drift")
        if result.synced and any(not torch.equal(a, b) for a, b in zip(
                self.online.parameters(), self.target.parameters(), strict=True)):
            raise ArithmeticError("Synchronization mismatch")
        self.journal.emit("update", **data, **self.pending, prefix=self.prefix,
                          online=norms(self.online),
                          target=norms(self.target), lr=self.config.learning_rate)
        return result


class ObservedDQN(Observer, DQN):
    """DQN using the original target and optimizer methods."""


class ObservedDouble(Observer, DoubleDQN):
    """Double DQN with the original online tie stream."""


def recorded_day(agent: ObservedDQN | ObservedDouble, env: ChargingStationEnv,
                 check: Callable[[], None]) -> tuple:
    """Mirror train_day while labeling actual departures outside the learner."""
    log = agent.journal
    log.day += 1
    seed = env.config.random_seed
    log.emit("begin", seed=seed)
    obs = env.reset()
    encoder = StationFeatureEncoder(env.public_info)
    state = encoder.encode(obs)
    trace, updates, penalty_rows = [], [], []
    while not env.terminated:
        check()
        action = agent.select(state, obs.action_mask)
        after, reward, done, info = env.step_index(action)
        successor = encoder.encode(after)
        reconcile(info, reward, env.config)
        item = build(state, obs.action_mask, action, reward, successor,
                     after.action_mask, done)
        if info.departure_shortage_kwh > 1e-12:
            penalty_rows.append(agent.decisions+1)
        m = env.metrics
        agent.prefix = [m.cumulative_reward, m.electricity_cost, m.battery_gain_kwh,
                        m.admitted, m.completed, m.rejected, m.unmet_kwh]
        result = agent.meter(item, info.departure_shortage_kwh)
        if result is not None:
            updates.append(result)
        trace.append(Interval(obs, action, env.action_from_index(action),
                              info, reward, env.metrics))
        obs, state = after, successor
    recording = Recording(env.config, tuple(trace), env.session_results)
    episode = episode_record(recording, 0, 0, {})
    if episode.metrics["capacity_violations"]:
        raise ArithmeticError("Capacity violation")
    log.emit("day", seed=seed, metrics=episode.metrics, actions=episode.actions,
             penalty_rows=penalty_rows)
    return episode, tuple(updates)


def stop_if_unstable(log: Journal, seed: int, updates: tuple[Update, ...]) -> bool:
    """Preserve the original day boundary, strict inequality and three guards."""
    if not updates:
        return False
    peaks = {k: max(getattr(u, k) for u in updates)
             for k in (*GUARDS, "max_abs_target")}
    triggers = {k: dict(first=next(u.update for u in updates if getattr(u, k) > LIMIT),
                        peak=max(updates, key=lambda u: getattr(u, k)).update)
                for k in GUARDS if peaks[k] > LIMIT}
    if triggers:
        log.fail("numerical", seed=seed, limit=LIMIT, comparison=">",
                 triggers=triggers, peaks=peaks)
    return bool(triggers)
