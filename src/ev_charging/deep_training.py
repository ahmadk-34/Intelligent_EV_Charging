"""Bounded deep-control fits, deterministic learning records and verification."""

from __future__ import annotations

import json
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import fsum
from pathlib import Path
from time import perf_counter

from ev_charging import provenance
from ev_charging.agents.double_dqn import DoubleDQN
from ev_charging.agents.dqn import DQN, DQNConfig, torch
from ev_charging.agents.features import FEATURE_VERSION
from ev_charging.agents.network import NetworkSpec
from ev_charging.config import SimulationConfig
from ev_charging.deep_episode import POOLS, train_day
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.tariffs import generate_prices
from ev_charging.evaluation.deep_frozen import FrozenPolicy, evaluate
from ev_charging.training import Exploration

LEARNERS = {"dqn": DQN, "double_dqn": DoubleDQN}
LOCK = Path(
    "requirements-torch-linux-x86_64.txt"
    if platform.system() == "Linux" and platform.machine() == "x86_64"
    else "requirements-torch-macos-arm64.txt"
)
ENTRY = "experiments.run_deep_pilot"


@dataclass(frozen=True, slots=True)
class Pilot:
    """Explicit ordered scenario roles and fixed settings for one fit."""

    algorithm: str
    agent: DQNConfig = DQNConfig(chargers=2)
    training: tuple[int, ...] = (60000, 60001, 60002, 60003)
    validation: tuple[int, ...] = (70000, 70001)
    development: tuple[int, ...] = (42, 117)

    def __post_init__(self) -> None:
        if (self.algorithm not in LEARNERS
                or not isinstance(self.agent, DQNConfig)):
            raise ValueError("Unknown learner or settings")
        for role, allowed in POOLS.items():
            seeds = getattr(self, role)
            if (type(seeds) is not tuple or not seeds
                    or any(type(s) is not int or s not in allowed for s in seeds)
                    or len(set(seeds)) != len(seeds)):
                raise ValueError(f"Invalid {role} partition")

    @classmethod
    def parse(cls, raw: dict) -> Pilot:
        """Validate nested settings from a data-only configuration."""
        settings = dict(raw)
        agent = dict(settings.pop("agent"))
        agent["hidden"] = tuple(agent["hidden"])
        agent["exploration"] = Exploration(**agent["exploration"])
        for role in POOLS:
            settings[role] = tuple(settings[role])
        return cls(agent=DQNConfig(**agent), **settings)

    @property
    def spec(self) -> NetworkSpec:
        """Derive expected dimensions and initializer independently of JSON."""
        cfg = self.agent
        n = cfg.chargers
        seeds = provenance.phase5_seeds(cfg.master, cfg.run)
        return NetworkSpec(8 + 10*n, 3**n, cfg.hidden, cfg.activation,
                           seeds["initialization"])


def canonical(value: object) -> str:
    """Stable scientific JSON. Nonfinite values cannot enter the record."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def save(path: Path, text: str) -> str:
    """Write a new artifact once and return its exact UTF-8 digest."""
    with path.open("xb") as stream:
        stream.write(text.encode())
    return provenance.digest(path)


def contract(n: int) -> dict:
    """Bind the model to physical, feature, action and exogenous settings."""
    cfg = SimulationConfig.for_station(n)
    physical = asdict(cfg)
    del physical["random_seed"]
    return dict(physical=physical, prices=generate_prices(cfg),
                arrivals=asdict(ArrivalModel()), features=FEATURE_VERSION,
                layout="exact", actions="cartesian product in slot order")


def fingerprint() -> dict:
    """Record import closure, interpreter, environment locks and exact wheels."""
    versions = dict(line.split()[0].split("==")
                    for line in LOCK.read_text().splitlines()
                    if line and not line.startswith("#"))
    record = provenance.record((ENTRY,), configs=(LOCK, "pyproject.toml"),
                               packages=versions).to_dict()
    provenance.verify(record)
    return record


def means(records: list[dict]) -> dict:
    """Equal-weight day means with explicit defined and missing counts."""
    summary = {}
    for key in records[0]["metrics"]:
        values = [r["metrics"][key] for r in records
                  if r["metrics"][key] is not None]
        summary[key] = dict(mean=fsum(values)/len(values) if values else None,
                            defined=len(values), missing=len(records)-len(values))
    return summary


def frozen_check(agent: DQN, policy: FrozenPolicy, pilot: Pilot,
                 role: str) -> list[dict]:
    """Enforce that snapshot scoring leaves live parameters and streams alone."""
    def identity() -> tuple:
        return (agent.online.to_json(), agent.target.to_json(), agent.updates,
                agent.decisions, agent.replay.added, agent.ties.getstate(),
                agent.explore.getstate(), agent.epsilon,
                agent.bootstrap.getstate() if isinstance(agent, DoubleDQN)
                else None)

    before = identity()
    rows = evaluate(policy, pilot.agent.chargers, role, getattr(pilot, role))
    if identity() != before:
        raise RuntimeError("Learner changed during evaluation")
    return rows


def checkpoint_name(index: int) -> str:
    """Use one-based training day numbers and fixed local filenames."""
    return f"policy_{index:04d}.json"


def fit(
    pilot: Pilot, directory: Path, report: Callable[[Pilot, dict], str],
) -> str:
    """Fit once in a fresh directory, publishing the manifest last."""
    if torch is None:
        raise RuntimeError("Run with .venv-torch/bin/python")
    source = fingerprint()
    directory.mkdir(parents=True, exist_ok=False)
    agent = LEARNERS[pilot.algorithm](pilot.agent)
    initial = agent.online.to_json()
    files, history, timing = {}, [], []
    for index, seed in enumerate(pilot.training, 1):
        try:
            day = train_day(agent, seed)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            save(directory / "failure.json", canonical(dict(
                pilot=asdict(pilot), day=index, reason=str(exc),
                decision=agent.decisions, updates=agent.updates,
                provenance=source)))
            raise
        text = agent.online.to_json()
        name = checkpoint_name(index)
        files[name] = save(directory / name, text)
        policy = FrozenPolicy(pilot.spec, text, files[name],
                              agent.seeds["evaluation"])
        start = perf_counter()
        rows = frozen_check(agent, policy, pilot, "validation")
        timing.append(dict(training_s=day.episode.runtime_seconds,
                           stages=day.seconds, validation_s=perf_counter()-start))
        history.append(dict(
            day=index, seed=seed,
            epsilon=[day.initial_epsilon, day.final_epsilon],
            actions=day.episode.actions, training=day.episode.metrics,
            near=day.near_ties, updates=[asdict(u) for u in day.updates],
            replay_size=len(agent.replay), validation=rows,
            validation_mean=means(rows),
            bootstrap_ties=getattr(agent, "bootstrap_ties", 0),
            bootstrap_near=getattr(agent, "bootstrap_near", 0),
        ))
    if not agent.updates or initial == agent.online.to_json():
        save(directory / "failure.json", canonical(dict(
            pilot=asdict(pilot), reason="No parameter change",
            updates=agent.updates, provenance=source)))
        raise ArithmeticError("No parameter change during pilot")
    review = frozen_check(agent, policy, pilot, "development")
    results = dict(history=history, development=review,
                   development_mean=means(review))
    files["curves.json"] = save(directory / "curves.json", canonical(results))
    files["timing.json"] = save(directory / "timing.json", canonical(timing))
    files["report.html"] = save(directory / "report.html", report(pilot, results))
    record = dict(format="deep-pilot/1", pilot=asdict(pilot), seeds=agent.seeds,
                  station=contract(pilot.agent.chargers), provenance=source,
                  device="cpu", dtype="float64", threads=torch.get_num_threads(),
                  interop=torch.get_num_interop_threads(),
                  deterministic=torch.are_deterministic_algorithms_enabled(),
                  files=files)
    return save(directory / "manifest.json", canonical(record))


def verify(directory: Path, pin: str) -> dict:
    """Check a trusted manifest digest before reading its local artifacts."""
    raw = (directory / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Untrusted manifest digest")
    record = json.loads(raw)
    if record["format"] != "deep-pilot/1":
        raise ValueError("Unexpected format")
    provenance.verify(record["provenance"])
    deterministic = torch.are_deterministic_algorithms_enabled()
    if (record["threads"] != torch.get_num_threads()
            or record["interop"] != torch.get_num_interop_threads()
            or record["deterministic"] != deterministic):
        raise ValueError("Tensor settings changed")
    pilot = Pilot.parse(record["pilot"])
    n = pilot.agent.chargers
    if canonical(record["station"]) != canonical(contract(n)):
        raise ValueError("Station contract changed")
    names = [checkpoint_name(i+1) for i in range(len(pilot.training))]
    files = record["files"]
    if set(files) != {*names, "curves.json", "timing.json", "report.html"}:
        raise ValueError("Unexpected artifact set")
    for name, digest in files.items():
        path = directory / name
        if path.is_symlink() or provenance.digest(path) != digest:
            raise ValueError(f"Artifact mismatch: {name}")
    results = json.loads((directory / "curves.json").read_bytes())
    for row, name in zip(results["history"], names, strict=True):
        policy = FrozenPolicy(pilot.spec, (directory / name).read_text(),
                              files[name], record["seeds"]["evaluation"])
        rows = evaluate(policy, n, "validation", pilot.validation)
        if rows != row["validation"] or means(rows) != row["validation_mean"]:
            raise ValueError(f"Validation drift at {name}")
    review = evaluate(policy, n, "development", pilot.development)
    if (review != results["development"]
            or means(review) != results["development_mean"]):
        raise ValueError("Development evaluation drift")
    return results
