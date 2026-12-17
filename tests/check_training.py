"""Bounded development-only replay of episodic training and frozen probes."""

import argparse
import json
import platform
import subprocess
from dataclasses import asdict, replace
from hashlib import sha256
from math import fsum
from pathlib import Path
from statistics import mean

from ev_charging.agents.model import (
    Algorithm, TabularModel, load_model, save_model,
)
from ev_charging.evaluation.frozen import Episode, evaluate_frozen
from ev_charging.scenarios import Scenarios
from ev_charging.training import Exploration, TrainingConfig, train


DAYS = Scenarios(tuple(range(100, 108)) * 3)
PROBES = Scenarios(tuple(range(108, 112)))
BLOCK = 8


def write_json(path: Path, data: object) -> None:
    """Keep all days and represent undefined service rates as JSON null."""
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False, sort_keys=True)
        output.write("\n")


def verify_model(a: TabularModel, b: TabularModel) -> None:
    """Compare all metadata, explicit estimates and execution counts."""
    if (
        a.algorithm != b.algorithm or a.discount_factor != b.discount_factor
        or a.table.encoder != b.table.encoder
        or a.table.initial_value != b.table.initial_value
        or list(a.table.entries()) != list(b.table.entries())
        or a.visits != b.visits
    ):
        raise AssertionError("Policy mismatch")


def describe(days: tuple[Episode, ...]) -> dict:
    """Summarize all days, using pooled denominators for service."""
    def total(key: str) -> float:
        return fsum(day.metrics[key] for day in days)

    def ratio(top: str, bottom: str) -> float | None:
        return total(top) / total(bottom) if total(bottom) else None

    return {
        "days": len(days),
        "empty": sum(day.metrics["offered"] == 0 for day in days),
        "mean_reward": mean(day.metrics["cumulative_reward"] for day in days),
        "mean_cost": total("electricity_cost") / len(days),
        "mean_unmet": total("unmet_kwh") / len(days),
        "admitted": int(total("admitted")),
        "completed": int(total("completed")),
        "rejected": int(total("rejected")),
        "pooled_fulfillment": ratio(
            "battery_gain_kwh", "admitted_requested_kwh",
        ),
        "updates": int(total("updates")),
        "decisions": int(total("transitions")),
        "violations": int(total("capacity_violations")),
    }


def smoke(algorithm: Algorithm, directory: Path) -> dict:
    """Run one fixed configuration, a replay and an unprobed control."""
    config = TrainingConfig(
        algorithm=algorithm, days=DAYS, evaluation=PROBES,
        evaluate_every=BLOCK,
        exploration=Exploration("linear", 0.6, 0.1), learning_rate=0.2,
        discount_factor=DAYS.config.discount_factor, policy_seed=7,
        evaluation_seed=23,
    )
    directory.mkdir()
    run = train(config)
    repeat = train(config)
    plain = train(replace(config, evaluation=None, evaluate_every=None))
    for other in (repeat, plain):
        verify_model(run.model, other.model)
        if other.history != run.history:
            raise AssertionError("Different training trajectory")
    if run.evaluations != repeat.evaluations:
        raise AssertionError("Frozen batch mismatch")
    policy = directory / "policy.json"
    save_model(run.model, policy)
    restored = load_model(policy, encoder=run.model.table.encoder,
                          discount_factor=config.discount_factor)
    verify_model(run.model, restored)
    final = run.evaluations[len(run.history)]
    if evaluate_frozen(restored, PROBES, seed=config.evaluation_seed) != final:
        raise AssertionError("Reloaded policy changed evaluation behavior")
    write_json(directory / "config.json", asdict(config))
    write_json(directory / "training.json", [asdict(d) for d in run.history])
    write_json(directory / "frozen.json", {
        str(k): [asdict(d) for d in batch]
        for k, batch in run.evaluations.items()
    })
    curve = []
    for k, batch in run.evaluations.items():
        block = run.history[k - BLOCK:k]
        last = block[-1].metrics
        curve.append({
            "completed_episodes": k, "training_block": describe(block),
            "mean_abs_td": mean(d.metrics["mean_abs_td"] for d in block),
            "epsilon_last": last["epsilon"],
            "states": last["visited_states"], "pairs": last["visited_pairs"],
            "frozen": describe(batch),
            "unseen_states": sum(d.metrics["unseen_state_visits"]
                                 for d in batch),
            "unseen_pairs": sum(d.metrics["unseen_pair_visits"]
                                for d in batch),
        })
    return {
        "training": describe(run.history), "curve": curve,
        "training_seconds": run.training_seconds,
        "repeat_seconds": repeat.training_seconds,
        "without_probes_seconds": plain.training_seconds,
        "replay_matched": True, "unprobed_matched": True,
        "reload_matched": True,
        "policy_sha256": sha256(policy.read_bytes()).hexdigest(),
    }


def main() -> None:
    """Write a new ignored diagnostic directory without replacing any files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tabular_step45")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Supply one directory name using letters, digits and _")
    root = Path("results/demonstrations") / args.name
    root.mkdir(parents=True, exist_ok=False)
    sources = sorted(Path("src/ev_charging").rglob("*.py"))
    sources.append(Path("tests/check_training.py"))
    record = {
        "format": "ev_charging.development.v1",
        "command": ("PYTHONPATH=src .venv/bin/python -B "
                    f"tests/check_training.py --name {args.name}"),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(), "release": platform.release(),
        "architecture": platform.machine(),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "source_sha256": {str(p): sha256(p.read_bytes()).hexdigest()
                          for p in sources},
        "runs": {name: smoke(name, root / name)
                 for name in ("q_learning", "sarsa")},
    }
    write_json(root / "manifest.json", record)
    print(root)
    print(json.dumps(record["runs"], allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
