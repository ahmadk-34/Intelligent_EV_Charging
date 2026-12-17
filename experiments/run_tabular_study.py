"""Execute the frozen Step 4.6 protocol locally with no external services."""

import argparse
import gzip
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import perf_counter

from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.model import TabularModel, load_model, save_model
from ev_charging.agents.q_learning import QLearning
from ev_charging.agents.sarsa import SARSA
from ev_charging.training import TrainingConfig, _learn_day
from experiments.tabular_design import (
    ALGORITHMS, BUDGETS, LOADS, SCHEDULES, SPLIT_SEED, TIE_SEED,
    Trial, candidates, partitions, rank,
)
from experiments.tabular_measure import aggregate, probe, visits


OUTPUT = Path("results/demonstrations")
PROTOCOL = Path("docs/TABULAR_STUDY.md")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write(path: Path, data: object) -> None:
    """Exclusive, strict JSON output."""
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, allow_nan=False, indent=2)


def raw_days(path: Path, rows: list[dict]) -> None:
    """One JSON object per complete day, preserving interval action order."""
    with gzip.open(path, "xt", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":")))
            out.write("\n")


def check_replay(
    trial: Trial, history: list, frozen: dict, path: Path,
) -> None:
    """Require exact agreement with preserved Step 4.5 scientific records."""
    old = OUTPUT / "tabular_step45" / trial.algorithm

    def scientific(rows: list) -> list:
        return [(r["seed"], list(r["actions"]), r["metrics"]) for r in rows]

    if scientific(history) != scientific(json.loads(
        (old / "training.json").read_text()
    )):
        raise AssertionError("Development training changed")
    original = json.loads((old / "frozen.json").read_text())
    for k, values in original.items():
        for actual, expected in zip(frozen[int(k)], values, strict=True):
            counts = actual["counts"]
            for field, suffix in (("state", "_state"), ("pair", "_pair")):
                actual["metrics"][f"unseen_{field}_visits"] = sum(
                    counts.get(group + suffix, 0)
                    for group in ("single", "multi")
                )
            if scientific([actual]) != scientific([expected]):
                raise AssertionError("Development frozen results changed")
    if digest(old / "policy.json") != digest(path):
        raise AssertionError("Development final policy changed")


def run_trial(root: Path, trial: Trial) -> dict:
    """Train one trajectory and save a model and raw probes at each cut."""
    directory = root / f"fit_{trial.index:03}"
    directory.mkdir()
    split = partitions()
    days, val = trial.days(split)
    candidate = trial.candidate
    seed = 23 if trial.stage == "replay" else TIE_SEED
    config = TrainingConfig(
        days=days, evaluation=val, algorithm=trial.algorithm,
        learning_rate=candidate.alpha,
        discount_factor=days.config.discount_factor,
        exploration=SCHEDULES[candidate.schedule],
        policy_seed=trial.policy_seed,
        evaluation_seed=seed, initial_value=candidate.initial,
    )
    if days.config.shortage_penalty != 5 or days.config.discount_factor != 1:
        raise AssertionError("Objective changed")
    encoder = candidate.encoder(days)
    table = SparseQTable(encoder, initial_value=candidate.initial)
    model = TabularModel(trial.algorithm, config.discount_factor, table)
    cls = SARSA if trial.algorithm == "sarsa" else QLearning
    learner = cls(table, learning_rate=config.learning_rate,
                  discount_factor=config.discount_factor)
    policy = EpsilonGreedyPolicy(table, epsilon=config.exploration.start,
                                 seed=trial.policy_seed)
    states = set()
    budget = len(days.seeds)
    history = []
    cuts = []
    frozen = {}
    elapsed = 0.0
    begin = perf_counter()
    sequence = iter(days)
    epsilon = config.exploration.start
    for k in range(budget + 1):
        if k:
            epsilon = config.exploration.at(k - 1, budget)
            policy.set_epsilon(epsilon)
            episode = _learn_day(next(sequence), learner, policy, model,
                                 states, epsilon)
            if episode.metrics["updates"] != 96:
                raise AssertionError("Expected 96 updates")
            history.append(asdict(episode))
        if k not in trial.checkpoints:
            continue
        elapsed += perf_counter() - begin
        path = directory / f"policy_{k}.json"
        save_model(model, path)
        restored = load_model(path, encoder=encoder, discount_factor=1)
        if (restored.visits != model.visits or model.visits.total() != k * 96
                or list(restored.table.entries()) != list(table.entries())):
            raise AssertionError("Round-trip mismatch")
        loads = LOADS if trial.stage == "confirm" else (1,)
        for load in loads:
            scenarios = replace(val, arrivals=replace(
                val.arrivals, demand_multiplier=load,
            ))
            for eps in ([0, epsilon] if trial.stage == "replay" else [0]):
                measured, rows = probe(restored, scenarios, seed, eps)
                kind = "behavior" if eps else "greedy"
                file = f"{kind}_{k}_{load}.jsonl.gz"
                raw_days(directory / file, rows)
                if trial.stage == "replay" and not eps:
                    frozen[k] = rows
                cuts.append(dict(k=k, load=load, kind=kind, file=file,
                                 seconds=elapsed, visit=visits(model),
                                 model=path.name, sha256=digest(path),
                                 **measured))
        begin = perf_counter()

    if trial.stage == "replay" and candidate.initial == 0:
        check_replay(trial, history, frozen, path)
    raw_days(directory / "training.jsonl.gz", history)
    curve = []
    width = 8 if trial.stage == "replay" else 100
    for start in range(0, budget, width):
        block = history[start:start + width]
        curve.append(dict(
            k=start + len(block), **aggregate(block),
            epsilon=block[-1]["metrics"]["epsilon"],
            td=fmean(r["metrics"]["mean_abs_td"] for r in block),
            pairs=block[-1]["metrics"]["visited_pairs"],
            states=block[-1]["metrics"]["visited_states"],
        ))
    result = dict(**asdict(trial), name=candidate.name, budget=budget,
                  policy_seed=trial.policy_seed, tie_seed=seed,
                  seconds=elapsed, training=curve, probes=cuts)
    write(directory / "summary.json", result)
    return result


def nominal(result: dict) -> float:
    """Score only the final greedy probe at the nominal intensity."""
    values = [p["reward"] for p in result["probes"]
              if p["k"] == result["budget"] and p["load"] == 1
              and p["kind"] == "greedy"]
    if len(values) != 1:
        raise ValueError("Missing or duplicate primary score")
    return values[0]


def execute(root: Path, workers: int) -> None:
    """Freeze splits and each stage's assignments before submitting fits."""
    if not 1 <= workers <= 4:
        raise ValueError("Choose one to four workers")
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    split = partitions()
    write(root / "partitions.json", asdict(split))
    sources = sorted(Path("src/ev_charging").rglob("*.py")) + [
        Path(__file__).relative_to(Path.cwd()),
        Path("experiments/tabular_measure.py"),
        Path("experiments/tabular_design.py"), PROTOCOL,
    ]
    sample = Trial(0, "budget", "sarsa", candidates("budget", [])[0], 0)
    base, _ = sample.days(split)
    write(root / "manifest.json", dict(
        version=1, workers=workers, split_seed=SPLIT_SEED, tie_seed=TIE_SEED,
        platform=platform.system(), machine=platform.machine(),
        python=platform.python_version(),
        schedules={k: asdict(v) for k, v in SCHEDULES.items()},
        config=asdict(base.config), arrivals=asdict(base.arrivals),
        tariff=[asdict(x) for x in base.tariff],
        hashes={str(p): digest(p) for p in sources},
        split_hash=digest(root / "partitions.json"),
        command=("PYTHONPATH=src .venv/bin/python -B -m experiments."
                 f"run_tabular_study --name {root.name} --workers {workers}"),
    ))
    index = 0
    ranked = {a: [] for a in ALGORITHMS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage in BUDGETS:
            stage_start = perf_counter()
            n = {"confirm": 5, "replay": 1}.get(stage, 3)
            trials = []
            for algo in ALGORITHMS:
                for cell in candidates(stage, ranked[algo]):
                    for rep in range(n):
                        trials.append(Trial(index, stage, algo, cell, rep))
                        index += 1
            write(root / f"{stage}_plan.json", [asdict(t) for t in trials])
            jobs = [pool.submit(run_trial, root, t) for t in trials]
            scores = {a: {} for a in ALGORITHMS}
            for trial, job in zip(trials, jobs, strict=True):
                remaining = 1800 - (perf_counter() - start)
                result = job.result(timeout=max(1, remaining))
                scores[trial.algorithm].setdefault(trial.candidate, []).append(
                    nominal(result)
                )
            ranked = {a: rank(scores[a], n) for a in ALGORITHMS}
            seconds = perf_counter() - stage_start
            write(root / f"{stage}_scores.json", dict(
                seconds=seconds, scores={
                    a: {c.name: scores[a][c] for c in ranked[a]}
                    for a in ALGORITHMS
                },
            ))
            print(stage, len(trials), round(seconds, 2),
                  [ranked[a][0].name for a in ALGORITHMS], flush=True)
    duration = perf_counter() - start
    write(root / "complete.json", dict(fits=index, seconds=duration))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="tabular_step46")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use an identifier for the new output name")
    execute(OUTPUT / args.name, args.workers)
