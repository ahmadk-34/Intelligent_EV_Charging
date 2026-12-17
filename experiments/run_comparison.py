"""Locked one-charger evaluation using existing Phase 3 certificates."""

import argparse
import gzip
import json
import platform
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from ev_charging.agents.action_values import EpsilonGreedyPolicy
from ev_charging.agents.model import TabularModel, load_model
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.tariffs import generate_prices
from ev_charging.evaluation.benchmark import (
    POLICIES, RANDOM, Design, TimedStation, execute, references, regret,
)
from ev_charging.optimization.problem import build_problem
from ev_charging.optimization.schedule import evaluate
from ev_charging.policies import RandomPolicy, SchedulingPolicy
from ev_charging.recording import Recording, summarize
from ev_charging.scenarios import Scenarios
from experiments.run_tabular_study import OUTPUT, digest, write
from experiments.tabular_analysis import audit, read
from experiments.tabular_design import Candidate, partitions

LOCK = Path("configs/comparison_models.json")
PROTOCOL = Path("docs/COMPARISON_PROTOCOL.md")
LOADS = (0.5, 1, 3)
DAYS = 96
REPS = 5
FIRST = 40000
SAMPLES = 5000
MARGIN = 0.02
SEED = 470095
SELECTED = {
    "Q-learning": ("q_learning", 105, Candidate(0.5, "linear", "coarse")),
    "SARSA": ("sarsa", 110, Candidate(0.5, "constant", "coarse", -25)),
}
METHODS = ("Random", "Immediate", "FCFS", "EDF", "LST", "Price-Aware",
           *SELECTED)
BASELINES = {
    "Immediate": POLICIES["ImmediateChargingPolicy"],
    "FCFS": POLICIES["FCFSPolicy"],
    "EDF": POLICIES["EDFPolicy"],
    "LST": POLICIES["LSTPolicy"],
    "Price-Aware": POLICIES["PriceAwarePolicy"],
}
MODELS = dict[int, TabularModel]


def assignments() -> list[dict]:
    """Separate scenario IDs from all earlier pools and policy streams."""
    split = partitions()
    used = set(split.training + split.validation + split.test)
    rows = []
    for i in range(len(LOADS) * DAYS):
        seed = FIRST + i
        if seed < 10000 or seed in used:
            raise ValueError("Scenario overlap")
        rows.append(dict(seed=seed, load=LOADS[i // DAYS],
                         random=[4700000 + REPS*i + j for j in range(REPS)],
                         ties=[4800000 + REPS*i + j for j in range(REPS)]))
    return rows


def design() -> Design:
    """Reuse Phase 3 proof limits, allowing search on every locked day."""
    ids = tuple(row["seed"] for row in assignments())
    return Design("step47", (1,), LOADS, ids, (RANDOM, *POLICIES), REPS,
                  4700000, SEED, SAMPLES, (1,), ids, 20000, 200000, ())


def fit_file(study: Path, index: int) -> Path:
    """Reproduce the zero-padded fit directories the study writes."""
    return study / f"fit_{index:03}" / "policy_2000.json"


def frozen(study: Path) -> MODELS:
    """Check every prior snapshot digest, then load only selected fits."""
    fits = audit(study)
    hashes = read(LOCK)
    models = {}
    for algorithm, first, candidate in SELECTED.values():
        encoder = candidate.encoder(Scenarios((0,)))
        for j in range(REPS):
            i = first + j
            path = fit_file(study, i)
            fit = fits[i]
            if (fit["index"] != i
                    or fit["algorithm"] != algorithm
                    or fit["stage"] != "confirm"
                    or fit["candidate"] != asdict(candidate)
                    or fit["rep"] != j or fit["budget"] != 2000
                    or digest(path) != hashes[str(i)]):
                raise ValueError(f"Incorrect fit {i}")
            model = load_model(path, encoder=encoder, discount_factor=1)
            if (model.algorithm != algorithm
                    or model.table.initial_value != candidate.initial
                    or model.visits.total() != 2000 * 96
                    or model.table.pair_count != len(model.visits)):
                raise ValueError(f"Incorrect policy metadata {i}")
            models[i] = model
    if set(hashes) != set(map(str, models)):
        raise ValueError("Unexpected model set")
    return models


def snapshot(model: TabularModel) -> tuple:
    """Capture all training-dependent state outside the selection timer."""
    return (model.table.encoder, model.table.initial_value,
            tuple(model.table.entries()), dict(model.visits))


def selectors(
    case: dict, models: MODELS,
) -> Iterator[tuple[str, int | None, int | None, SchedulingPolicy]]:
    """Give every stochastic trace an isolated generator."""
    for seed in case["random"]:
        yield "Random", None, seed, RandomPolicy(seed)
    for name, cls in BASELINES.items():
        yield name, None, None, cls()
    for name, (_, first, _) in SELECTED.items():
        for j, seed in enumerate(case["ties"]):
            fit = first + j
            yield name, fit, seed, EpsilonGreedyPolicy(
                models[fit].table, epsilon=0, seed=seed,
            )


def coverage(day: Recording, model: TabularModel, seen: set) -> dict:
    """Count decisions missing positive training visits by opportunity."""
    counts = {k: 0 for k in ("active", "active_state", "active_pair",
                              "idle", "idle_state", "idle_pair")}
    for row in day.intervals:
        state = model.table.encoder.encode(row.before)
        group = "active" if sum(row.before.action_mask) > 1 else "idle"
        counts[group] += 1
        counts[group + "_state"] += state not in seen
        pair = state, row.action_index
        counts[group + "_pair"] += pair not in model.visits
    return counts


def simulate(
    plan: Design, case: dict, models: MODELS, seen: dict[int, set],
) -> tuple[dict, dict]:
    """Match one realized day, then certify both hindsight objectives."""
    cfg = replace(SimulationConfig(), random_seed=case["seed"])
    arrivals = ArrivalModel(demand_multiplier=case["load"])
    offers = arrivals.generate(cfg)
    prices = generate_prices(cfg)
    problem = build_problem(cfg, offers, prices)
    runs, online, timing = {}, {}, {}
    for name, fit, seed, policy in selectors(case, models):
        key = f"{name}-{fit or seed or 0}"
        env = TimedStation(cfg, offers, prices)
        day, timing[key] = execute(env, policy)
        problem.verify(day)
        if len(day.intervals) != 96:
            raise ValueError("Incomplete day")
        row = dict(method=name, fit=fit, policy_seed=seed, updates=0)
        if fit is not None:
            row["coverage"] = coverage(day, models[fit], seen[fit])
        runs[key] = day
        online[key] = row
    if len(online) != 20:
        raise ValueError("Incomplete matched set")

    offline = []
    spec = dict(chargers=1, multiplier=case["load"],
                scenario_seed=case["seed"])
    ref, bounds = references(plan, spec, problem, runs, offline)
    traces = {}
    for key, day in runs.items():
        cost, energy = evaluate(problem, day)
        m = summarize(day)
        m.update(objective_cu=float(cost), all_offer_unmet_kwh=(
            m["unmet_kwh"] + m["rejected_requested_kwh"]
        ))
        if key in online:
            m.update(regret(ref, bounds, cost, energy))
        traces[key] = dict(
            **online.get(key, {}), metrics=m, cost_exact=str(cost),
            battery_exact=str(energy),
            actions=[x.action_index for x in day.intervals],
            power=[x.info.average_kw for x in day.intervals],
            sessions=[asdict(v) for v in day.sessions],
        )
    data = dict(case=case, offers=[asdict(v) for v in problem.offers],
                traces=traces, bounds=bounds)
    return data, dict(seed=case["seed"], online=timing, offline=offline)


def manifest(study: Path) -> dict:
    """Record allocation, source provenance and simulator settings."""
    sources = sorted(Path("src/ev_charging").rglob("*.py")) + [
        Path("experiments/run_comparison.py"), PROTOCOL, LOCK,
        Path("experiments/tabular_analysis.py"),
        Path("experiments/tabular_design.py"),
        Path("experiments/run_tabular_study.py"),
        Path("experiments/tabular_measure.py"),
    ]
    cfg = SimulationConfig()
    return dict(
        cases=assignments(), models=read(LOCK),
        training={name: asdict(c) for name, (_, _, c) in SELECTED.items()},
        episode=2000, evaluation_epsilon=0, bootstrap_seed=SEED,
        bootstrap_samples=SAMPLES, service_margin=MARGIN,
        config=asdict(cfg), prices=generate_prices(cfg),
        arrivals=asdict(ArrivalModel()), python=platform.python_version(),
        platform=platform.system(), machine=platform.machine(),
        study_split=digest(study / "partitions.json"),
        sources={str(p): digest(p) for p in sources},
    )


def encode(day: dict) -> str:
    """Keep rational quantities exact and reject nonfinite output."""
    return json.dumps(day, default=str, allow_nan=False, separators=(",", ":"))


def run(root: Path, study: Path, verify: bool = False) -> None:
    """Publish exclusively or recompute scientific rows without writing."""
    start = perf_counter()
    models = frozen(study)
    original = {k: snapshot(v) for k, v in models.items()}
    seen = {k: {s for s, _ in v.visits} for k, v in models.items()}
    meta = manifest(study)
    plan = design()
    path = root / "days.jsonl.gz"
    if verify:
        if read(root / "manifest.json") != json.loads(encode(meta)):
            raise ValueError("Comparison inputs changed")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "manifest.json", meta)
    timing = []
    with gzip.open(path, "rt" if verify else "xt", encoding="utf-8") as out:
        for i, case in enumerate(meta["cases"], 1):
            day, times = simulate(plan, case, models, seen)
            for k, model in models.items():
                if snapshot(model) != original[k]:
                    raise AssertionError(f"Changed policy {k} on {case}")
            line = encode(day) + "\n"
            if verify:
                if out.readline() != line:
                    raise ValueError(f"Replay mismatch {case}")
            else:
                out.write(line)
            timing.append(times)
            if i % DAYS == 0:
                print(i, "days checked", flush=True)
        if verify and out.readline():
            raise ValueError("Unexpected extra records")
    for k, expected in meta["models"].items():
        if digest(fit_file(study, int(k))) != expected:
            raise ValueError("Saved policy changed")
    if not verify:
        write(root / "timing.json", timing)
    files = ("days.jsonl.gz", "manifest.json", "timing.json")
    hashes = {k: digest(root / k) for k in files}
    elapsed = perf_counter() - start
    if verify:
        if read(root / "complete.json")["hashes"] != hashes:
            raise ValueError("Artifact checksum mismatch")
    else:
        write(root / "complete.json", dict(seconds=elapsed, hashes=hashes))
    print("Verified" if verify else "Completed", root, elapsed, "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tabular_step47")
    parser.add_argument("--study", default="tabular_step46")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.name.isidentifier() or not args.study.isidentifier():
        parser.error("Use directory names without separators")
    run(OUTPUT / args.name, OUTPUT / args.study, args.verify)
