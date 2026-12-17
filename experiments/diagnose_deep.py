"""Bounded Step 5.7 diagnostics, restricted to development and synthetic data."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import resource
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic
from uuid import uuid4

from ev_charging import provenance
from ev_charging.agents.dqn import DQN, DQNConfig, features_tensor, torch
from ev_charging.agents.double_dqn import DoubleDQN
from ev_charging.agents.features import StationFeatureEncoder, vehicle_limits
from ev_charging.agents.replay import Transition, build
from ev_charging.config import SimulationConfig
from ev_charging.deep_episode import station, train_day
from ev_charging.deep_training import LEARNERS, canonical, means, save
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.evaluation.deep_frozen import FrozenPolicy, evaluate
from tests.check_replay_cost import deep_size
from tests.check_torch_environment import configure, verified_manifest

ROOT = Path("results/demonstrations/deep_57_diagnostics")
REVIEW = tuple(range(8500, 8508))
ENTRY = "experiments.diagnose_deep"


@dataclass(frozen=True)
class Job:
    """One deterministic, whole-fit restart unit."""

    name: str
    algorithm: str
    config: DQNConfig
    first: int
    days: int
    trace: bool = False


def jobs() -> list[Job]:
    """Return only the predeclared diagnostics, never the prospective study."""
    base = DQNConfig(chargers=2, master=5701)
    changes = dict(reference={}, exploration=dict(decay_decisions=9216),
                   threshold=dict(huber_delta=10.0), lag=dict(sync=64))
    runs = [Job(f"{algo}_{label}", algo, replace(base, **change), 8000,
                192, True) for label, change in changes.items()
            for algo in LEARNERS]
    large = replace(base, run=1, capacity=4096, batch=32, warmup=128)
    for n in (1, 2, 3, 6):
        runs.append(Job(f"size{n}", "dqn", replace(large, chargers=n), 8600, 48))
    small = replace(base, run=1, chargers=6, warmup=128)
    runs.append(Job("small6", "dqn", small, 8600, 48))
    return runs


def control(kind: str) -> dict:
    """Fit balanced terminal actions from three identical real final intervals."""
    cfg = SimulationConfig()
    car = Vehicle(vehicle_id="terminal", capacity_kwh=50, initial_soc=0.4,
                  target_soc=0.45225, arrival_step=95, departure_step=96,
                  max_power_kw=11, episode_intervals=96)
    examples = []
    for action in range(3):
        env = ChargingStationEnv(cfg, [car], generate_prices(cfg))
        encoder = StationFeatureEncoder(env.public_info)
        for _ in range(95):
            env.step_index(0)
        obs = env.observation
        nxt, reward, done, _ = env.step_index(action)
        examples.append(build(encoder.encode(obs), obs.action_mask, action,
                              reward, encoder.encode(nxt), nxt.action_mask, done))
    agent = LEARNERS[kind](DQNConfig(
        hidden=(), master=5701, optimizer="sgd", learning_rate=0.05,
        huber_delta=None, capacity=3, batch=3, warmup=3, frequency=1))
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
    agent._synchronize()
    for _ in range(60):
        for t in examples:
            agent.observe(t)
    q = agent.online.forward(features_tensor(examples[0].state)).tolist()
    rewards = [t.reward for t in examples]
    for got, y, exact in zip(q, rewards, (-13.0625, -6.94375, -0.825), strict=True):
        if not math.isclose(y, exact, abs_tol=1e-12) or not abs(got-y) < 0.01:
            raise ArithmeticError("Terminal control failed")
    return dict(q=q, rewards=rewards, updates=agent.updates)


def opportunity(env: ChargingStationEnv, action: int, counts: Counter) -> bool:
    """Count possible charging and joint grid conflict before a decision."""
    obs = env.observation
    active = len(obs.feasible_actions) > 1
    limits = vehicle_limits(obs, env.public_info)
    levels = env.config.power_levels_kw
    demand = sum(max(p for p in levels if p <= cap) for cap in limits)
    counts["opportunities"] += active
    counts["contention"] += demand > obs.grid_capacity_kw
    counts["active"] += action != 0
    counts[f"id_{action}"] += 1
    return active


class Trace:
    """Observe the real sample, without drawing or altering learner randomness."""

    def begin(self, n: int, seed: int) -> None:
        self.shadow = station(n, seed, "development")
        self.stats = Counter()
        if not self.decisions:
            self.indices = {}
            self.penalties = set()
            self.seen = set()
            self.mirror = Random(self.seeds["exploration"])

    def select(self, state: tuple, mask: tuple) -> int:
        explore = self.mirror.random() < self.epsilon
        action = super().select(state, mask)
        if explore:
            draw = self.mirror.choice([i for i, allowed in enumerate(mask)
                                       if allowed])
            if draw != action:
                raise AssertionError("Exploration stream disagreement")
        active = opportunity(self.shadow, action, self.stats)
        self.stats["explore"] += explore
        self.stats["explore_possible"] += explore and active
        self.stats["explore_active"] += explore and action != 0
        return action

    def observe(self, transition: Transition):
        # Assign insertion IDs, never use a reward-size proxy for penalties.
        _, r, _, info = self.shadow.step_index(transition.action)
        if r != transition.reward or self.mirror.getstate() != self.explore.getstate():
            raise AssertionError("Shadow path changed")
        self.indices[id(transition)] = self.decisions
        if info.departure_shortage_kwh > 1e-12:
            self.penalties.add(self.decisions)
            self.stats["penalties"] += 1
        return super().observe(transition)

    def targets(self, batch: tuple[Transition, ...]) -> torch.Tensor:
        y = super().targets(batch)
        with torch.no_grad():
            q = self.online.forward(features_tensor([t.state for t in batch]))
            actions = torch.tensor([t.action for t in batch])
            td = y - q.gather(1, actions[:, None]).flatten()
        hits = 0
        for t, error in zip(batch, td.tolist(), strict=True):
            key = self.indices[id(t)]
            clipped = abs(error) > self.config.huber_delta
            self.stats["samples"] += 1
            self.stats["saturated"] += clipped
            if key in self.penalties:
                hits += 1
                self.seen.add(key)
                self.stats["penalty_samples"] += 1
                self.stats["penalty_saturated"] += clipped
        self.stats["without_penalty"] += hits == 0
        return y


class TracedDQN(Trace, DQN):
    """DQN with an external shadow meter."""


class TracedDouble(Trace, DoubleDQN):
    """Double DQN with the same external meter."""


def describe(rows: list[dict], n: int) -> dict:
    """Measure frozen opportunity and ID counts by action replay."""
    counts = Counter()
    for row in rows:
        env = station(n, row["seed"], "development")
        for action in row["actions"]:
            opportunity(env, action, counts)
            env.step_index(action)
        if env.metrics.cumulative_reward != row["metrics"]["cumulative_reward"]:
            raise AssertionError("Frozen replay changed")
    return dict(counts)


def checked(root: Path, job: Job) -> dict | None:
    """Reuse only a fully published, matching, hash-verified fit."""
    for marker in sorted(root.glob("*/complete.json")):
        record = json.loads(marker.read_bytes())
        if canonical(record["job"]) != canonical(asdict(job)):
            raise ValueError("Changed job requires a new output root")
        provenance.verify(record["provenance"])
        for name, digest in record["hashes"].items():
            if Path(name).name != name or provenance.digest(marker.parent/name) != digest:
                raise ValueError("Damaged completed fit")
        return record
    return None


def run(job: Job, deadline: float) -> dict:
    """Isolate attempts and publish completion only after restored replay."""
    base = ROOT / job.name
    existing = checked(base, job)
    if existing:
        return existing
    path = base / uuid4().hex
    path.mkdir(parents=True)
    save(path/"started.json", canonical(asdict(job)))
    try:
        return execute(job, path, deadline)
    except Exception as exc:
        save(path/"failed.json", canonical({"reason": repr(exc)}))
        raise


def execute(job: Job, path: Path, deadline: float) -> dict:
    """Measure training, persistence, frozen scoring, reporting and checking."""
    start = monotonic()
    manifest = verified_manifest(ENTRY)
    cfg = job.config
    methods = {"dqn": TracedDQN, "double_dqn": TracedDouble}
    agent = (methods if job.trace else LEARNERS)[job.algorithm](cfg)
    times = Counter(setup=monotonic()-start)
    history, reviews, files = [], [], {}
    steps = (4, 32, 96, 192) if job.trace else (job.days,)
    for index in range(1, job.days+1):
        if monotonic() >= deadline:
            raise TimeoutError("Diagnostic budget")
        seed = job.first + index-1
        if job.trace:
            agent.begin(cfg.chargers, seed)
        day = train_day(agent, seed, "development")
        times["training"] += day.episode.runtime_seconds
        for u in day.updates:
            for x in (u.max_abs_q, u.max_abs_td, u.gradient_norm):
                if not math.isfinite(x) or x > 1e5:
                    raise ArithmeticError("Diagnostic divergence alarm")
        history.append(dict(day=index, seed=seed, metrics=day.episode.metrics,
                            seconds=day.episode.runtime_seconds,
                            counts=dict(agent.stats) if job.trace else {},
                            actions=day.episode.actions,
                            updates=[asdict(u) for u in day.updates]))
        if index not in steps:
            continue
        t = monotonic()
        text = agent.online.to_json()
        name = f"model_{index}.json"
        files[name] = save(path/name, text)
        policy = FrozenPolicy(agent.online.spec, text, files[name],
                              agent.seeds["evaluation"])
        times["checkpoint"] += monotonic()-t
        t = monotonic()
        rows = evaluate(policy, cfg.chargers, "development", REVIEW)
        times["evaluation"] += monotonic()-t
        t = monotonic()
        counts = describe(rows, cfg.chargers)
        reviews.append(dict(day=index, metrics=means(rows), counts=counts,
                            coverage=len(agent.seen) if job.trace else None,
                            rows=rows))
        times["report"] += monotonic()-t
        t = monotonic()
        restored = replace(policy, text=(path/name).read_text())
        if evaluate(restored, cfg.chargers, "development", REVIEW) != rows:
            raise AssertionError("Frozen restoration mismatch")
        times["verification"] += monotonic()-t
    t = monotonic()
    payload = dict(history=history, reviews=reviews)
    files["data.json"] = save(path/"data.json", canonical(payload))
    times["report"] += monotonic()-t
    t = monotonic()
    for name, digest in files.items():
        if provenance.digest(path/name) != digest:
            raise ArithmeticError("Artifact changed")
    times["verification"] += monotonic()-t
    for row in history:
        del row["seconds"]
    record = dict(job=asdict(job), provenance=manifest, hashes=files,
                  science=sha256(canonical(payload).encode()).hexdigest(),
                  seconds=times, replay_bytes=deep_size(tuple(agent.replay)),
                  replay_size=len(agent.replay), updates=agent.updates,
                  rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                  / (2**20 if sys.platform == "darwin" else 1024),
                  total=monotonic()-start)
    # Atomic publication on a single filesystem. Crashed attempts are inert.
    temporary = path/"verified.tmp"
    save(temporary, canonical(record))
    temporary.rename(path/"complete.json")
    print(job.name, round(record["total"], 2), flush=True)
    return record


def main() -> None:
    """Stop after bounded fits and a matched one-versus-two worker probe."""
    start = monotonic()
    deadline = start + 540
    configure()
    ROOT.mkdir(parents=True, exist_ok=True)
    controls = {method: control(method) for method in LEARNERS}
    print(controls, flush=True)
    for job in jobs():
        run(job, deadline)
    pair = [Job(f"serial{i}", "dqn", DQNConfig(
        chargers=3, master=5701, run=i, batch=32, capacity=4096, warmup=128),
        8700, 8) for i in (2, 3)]
    t = monotonic()
    serial = [run(j, deadline) for j in pair]
    serial_s = monotonic()-t
    t = monotonic()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"),
                             initializer=configure) as pool:
        futures = [pool.submit(run, replace(j, name=f"parallel{j.config.run}"),
                               deadline) for j in pair]
        parallel = [f.result() for f in futures]
    parallel_s = monotonic()-t
    if [r["science"] for r in serial] != [r["science"] for r in parallel]:
        raise AssertionError("Different worker results")
    save(ROOT/f"session_{uuid4().hex}.json", canonical(dict(
        controls=controls, serial_s=serial_s, parallel_s=parallel_s,
        elapsed_s=monotonic()-start)))


if __name__ == "__main__":
    main()
