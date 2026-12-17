"""Audit matched comparison files, then create descriptive estimates."""

import argparse
import gzip
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

from ev_charging.evaluation.benchmark import CERTIFIED
from ev_charging.optimization.problem import reconcile
from experiments.comparison_stats import analyze_load
from experiments.run_comparison import (
    DAYS, LOADS, LOCK, METHODS, OUTPUT, REPS, SELECTED, assignments, digest,
    read,
)


def check_day(day: dict, times: dict, case: dict) -> None:
    """Verify assignments, denominators, bounds and timing joins in place."""
    bounds = day["bounds"]
    if (case != day["case"] or case["seed"] != times["seed"]
            or case["seed"] != bounds["scenario_seed"]
            or case["load"] != bounds["multiplier"]):
        raise ValueError("Unexpected day")
    for obj, unit in (("economic", "cu"), ("energy", "kwh")):
        known = bounds[obj + "_status"] in CERTIFIED
        opt = bounds[f"{obj}_optimum_{unit}"]
        if known != (opt is not None) or bounds[f"{obj}_gap_{unit}"] < 0:
            raise ValueError("Invalid certificate")
        if known:
            reconcile(opt, bounds[f"{obj}_incumbent_{unit}"])
    runs = {k: v for k, v in day["traces"].items() if "method" in v}
    if set(runs) != set(times["online"]) or len(runs) != 20:
        raise ValueError("Trace count mismatch")
    for method in METHODS:
        subset = [r for r in runs.values() if r["method"] == method]
        expected = [(None, None)]
        if method in SELECTED:
            first = SELECTED[method][1]
            expected = [(first + j, case["ties"][j]) for j in range(REPS)]
        elif method == "Random":
            expected = [(None, seed) for seed in case["random"]]
        if [(r["fit"], r["policy_seed"]) for r in subset] != expected:
            raise ValueError("Unexpected policy sequence")
    for label, run in runs.items():
        m = run["metrics"]
        if (run["updates"] or len(run["actions"]) != 96
                or m["capacity_violations"] or m["max_excess_kw"] > 1e-12
                or m["offered"] != len(day["offers"])
                or m["offered"] != m["admitted"] + m["rejected"]
                or m["admitted"] != m["departed"]):
            raise ValueError("Inconsistent episode")
        reconcile(m["battery_gain_kwh"], 0.95 * m["grid_energy_kwh"])
        reconcile(m["admitted_requested_kwh"], bounds["admitted_kwh"])
        reconcile(m["battery_gain_kwh"] + m["unmet_kwh"],
                  m["admitted_requested_kwh"])
        reconcile(m["objective_cu"], -m["cumulative_reward"])
        reconcile(m["objective_cu"],
                  m["electricity_cost"] + 5 * m["unmet_kwh"])
        elapsed = times["online"][label]["selection_us_step"]
        if not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid timer")
        m["selection_us_step"] = elapsed
        if run["method"] in SELECTED:
            counts = run["coverage"]
            if counts["active"] + counts["idle"] != 96:
                raise ValueError("Missing coverage")
        for obj, unit in (("economic", "cu"), ("energy", "kwh")):
            low = m[f"{obj}_regret_lower_{unit}"]
            high = m[f"{obj}_regret_upper_{unit}"]
            exact = m[f"{obj}_regret_{unit}"]
            if (not 0 <= low <= high or (exact is not None)
                    != (bounds[obj + "_status"] in CERTIFIED)
                    or (exact is not None and not low == high == exact)):
                raise ValueError("Invalid loss interval")


def analyze(root: Path) -> dict:
    """Read only completed runs with intact input and output hashes."""
    complete = read(root / "complete.json")
    for name in ("manifest.json", "timing.json", "days.jsonl.gz"):
        if digest(root / name) != complete["hashes"][name]:
            raise ValueError(f"Damaged artifact {name}")
    meta = read(root / "manifest.json")
    if meta["cases"] != assignments() or meta["models"] != read(LOCK):
        raise ValueError("Unlocked comparison")
    for path, expected in meta["sources"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Input changed {path}")
    timing = read(root / "timing.json")
    with gzip.open(root / "days.jsonl.gz", "rt", encoding="utf-8") as data:
        days = [json.loads(line) for line in data]
    for day, t, case in zip(days, timing, meta["cases"], strict=True):
        check_day(day, t, case)
    loads = [analyze_load(days[i*DAYS:(i+1)*DAYS], i)
             for i in range(len(LOADS))]
    return dict(loads=loads, prices=meta["prices"],
                seconds=complete["seconds"], samples=meta["bootstrap_samples"],
                margin=meta["service_margin"],
                python=meta["python"], machine=meta["machine"],
                hashes=complete["hashes"], analysis={
                    str(p): digest(p) for p in (
                        Path("experiments/comparison_stats.py"),
                        Path("experiments/analyze_comparison.py"),
                    )
                })


def publish(path: Path, text: str) -> None:
    """Allow identical reruns without overwriting different evidence."""
    if path.exists():
        if path.read_bytes() != text.encode():
            raise FileExistsError(path)
    else:
        with path.open("x", encoding="utf-8") as out:
            out.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="tabular_step47")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use a directory name")
    root = OUTPUT / args.name
    start = perf_counter()
    result = analyze(root)
    publish(root / "analysis.json", json.dumps(result, allow_nan=False))
    print("Analysis verified in", perf_counter() - start, "seconds")
