"""Detached, immutable policy snapshots for public station evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from ev_charging.agents.dqn import features_tensor, torch
from ev_charging.agents.features import StationFeatureEncoder
from ev_charging.agents.network import NetworkSpec
from ev_charging.agents.torch_network import TorchActionValueNetwork
from ev_charging.deep_episode import station
from ev_charging.environment.station import PublicStationInfo, StationObservation
from ev_charging.evaluation.frozen import episode_record
from ev_charging.recording import run_episode


@dataclass(frozen=True, slots=True)
class FrozenPolicy:
    """Immutable model text and evaluation stream identity, without a learner."""

    spec: NetworkSpec
    text: str
    digest: str
    evaluation_seed: int

    def restore(self) -> TorchActionValueNetwork:
        """Check the caller's digest and validate parameter JSON."""
        if sha256(self.text.encode()).hexdigest() != self.digest:
            raise ValueError("Wrong checkpoint digest")
        if type(self.evaluation_seed) is not int or self.evaluation_seed < 0:
            raise ValueError("Invalid evaluation seed")
        model = TorchActionValueNetwork.from_json(self.text, self.spec)
        for p in model.parameters():
            p.requires_grad_(False)
        return model


def evaluate(policy: FrozenPolicy, chargers: int, role: str,
             seeds: tuple[int, ...]) -> list[dict]:
    """Score fresh stations using local RNGs. No replay or optimizer exists."""
    if role not in ("development", "validation") or not seeds:
        raise ValueError("Expected nonempty evaluation split")
    model = policy.restore()
    if type(chargers) is not int or chargers not in (1, 2, 3, 6):
        raise ValueError("Invalid station size")
    if model.spec.outputs != 3 ** chargers:
        raise ValueError("Wrong station size")
    identity = policy.spec, policy.text, policy.digest, policy.evaluation_seed
    results = []
    for seed in seeds:
        env = station(chargers, seed, role)
        encoder = StationFeatureEncoder(env.public_info)
        rng = Random(f"ev-eval-v1/{policy.evaluation_seed}/{role}/{seed}")
        near = ties = 0

        def choose(obs: StationObservation, info: PublicStationInfo) -> int:
            nonlocal near, ties
            if info != encoder.public_info:
                raise ValueError("Station changed during evaluation")
            decision = model.select(features_tensor(encoder.encode(obs)),
                                    torch.tensor(obs.action_mask), rng)
            near += bool(decision.near_ties)
            ties += len(decision.maximizers) > 1
            return decision.action

        with torch.no_grad():
            recording = run_episode(env, choose)
        day = episode_record(recording, 0.0, 0.0, {})
        if day.metrics["capacity_violations"]:
            raise ArithmeticError("Frozen capacity violation")
        results.append(dict(seed=seed, metrics=day.metrics,
                            actions=list(day.actions), near=near, ties=ties))
    if (model.to_json() != policy.text
            or any(p.requires_grad or p.grad is not None
                   for p in model.parameters())
            or identity != (policy.spec, policy.text, policy.digest,
                            policy.evaluation_seed)):
        raise RuntimeError("Frozen evaluation changed the policy")
    return results
