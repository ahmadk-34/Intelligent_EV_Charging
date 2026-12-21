"""Run the frozen development benchmark in a new directory."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.tariffs import generate_prices
from ev_charging.evaluation.aggregation import PAIRED, aggregate
from ev_charging.evaluation.benchmark import (
    CERTIFIED, OBJECTIVES, RANDOM, Design, Row, Tables, manifest, scenario,
)
from ev_charging.evaluation.dashboard import render


def save(path: Path, obj: object) -> None:
    """Create a UTF-8 JSON file without permissive NaN conversion."""
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def csv_file(path: Path, rows: list[Row]) -> None:
    """Keep the union of stage columns, JSON arrays and explicit nulls."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, restval="null")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: ("null" if v is None else
                    json.dumps(v, default=str, allow_nan=False)
                    if isinstance(v, (list, tuple)) else v)
                for k, v in row.items()
            })


def validate(design: Design, tables: Tables) -> Row:
    """Reject missing days, incorrect repetitions, broken bounds or counts."""
    matrix = manifest(design)
    raw = tables["episode_results"]
    expected = {
        (c["scenario"], name, i, seed)
        for c in matrix for name in design.policies
        for i, seed in enumerate(
            c["random_seeds"] if name == RANDOM else [None], 1,
        )
    }
    actual = {(r["scenario"], r["policy"], r["repetition"], r["policy_seed"])
              for r in raw}
    if actual != expected or len(raw) != len(expected):
        raise ValueError("Unmatched or duplicated online trace")
    ids = [c["scenario"] for c in matrix]
    for name in ("offline_bounds", "scenario_manifest"):
        if [r["scenario"] for r in tables[name]] != ids:
            raise ValueError(f"Missing or reordered {name}")
    offline = tables["offline_schedules"]
    projections = Counter((r["scenario"], r["trace"]) for r in offline
                          if r["trace"] in OBJECTIVES)
    flow_count = sum(r["stage"] in OBJECTIVES for r in tables["runtime"])
    if (projections != Counter((s, k) for s in ids for k in OBJECTIVES)
            or flow_count != 2 * len(ids)):
        raise ValueError("Missing reference")
    steps = SimulationConfig().intervals_per_episode
    for row in raw + offline:
        if (row["capacity_violations"] or row["invalid_actions"]
                or len(row["actions"]) != steps
                or row["offered"] != row["admitted"] + row["rejected"]):
            raise ValueError(f"Invalid trace {row['scenario']}")
    status = {}
    bounds = tables["offline_bounds"]
    for obj in OBJECTIVES:
        counts = Counter(row[obj + "_status"] for row in bounds)
        status[obj] = {
            "statuses": dict(counts),
            "unresolved": len(ids) - sum(counts[k] for k in CERTIFIED),
        }
    for r in tables["offline_bounds"]:
        low = Fraction(r["lower_fraction"])
        high = Fraction(r["upper_fraction"])
        c = Fraction(r["economic_incumbent_fraction"])
        e = Fraction(r["energy_incumbent_fraction"])
        if (not low <= c or not e <= high
                or (r["economic_status"] == "equality" and c != low)
                or (r["energy_status"] == "equality" and e != high)):
            raise ValueError("Incorrect certificate")
    days = tables["scenario_policy_summary"]
    pairs = tables["paired_comparisons"]
    families = len(design.chargers) * len(design.multipliers)
    n = len(design.policies)
    if (len(days) != n * len(ids)
            or len(pairs) != families * n * (n - 1) // 2 * len(PAIRED)
            or len(tables["tariff_utilization"]) != 3 * len(raw)):
        raise ValueError("Incomplete summary tables")
    for r in tables["family_summary"] + pairs:
        if r["valid"] + r["undefined"] != len(design.scenario_seeds):
            raise ValueError("Missing statistical units")
    for r in tables["optimality_frequency"]:
        if r["matches"] + r["strict"] + r["unresolved"] != r["units"]:
            raise ValueError("Missing optimality outcomes")
    return {
        "families": families, "scenarios": len(ids), "episodes": len(raw),
        "online_transitions": sum(len(r["actions"]) for r in raw),
        "random_episodes": sum(r["policy"] == RANDOM for r in raw),
        "flows_certified": flow_count, "projected_episodes": len(projections),
        "exact_trajectories": len(offline) - len(projections),
        "invalid_actions": sum(r["invalid_actions"] for r in raw + offline),
        "grid_violations": sum(
            r["capacity_violations"] for r in raw + offline),
        "empty_days": sum(
            r["empty_demand"] for r in tables["scenario_manifest"]),
        "certification": status, "scenario_policy_rows": len(days),
        "paired_rows": len(pairs),
        "tariff_rows": len(tables["tariff_utilization"]),
        "reports": sum(
            r["stage"] == "daily_report" for r in tables["runtime"]),
        "search_failures": [r["scenario"] for r in tables["offline_bounds"]
                            if r["search_status"] == "failure"],
        "checks": ["matched offers and admissions", "feasible commands",
                   "meter and reward reconciliation", "tariff accounting",
                   "rational flow certificates", "summary denominators"],
    }


def provenance(design: Design) -> Row:
    """Record version, machine, defaults and source fingerprints."""
    root = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root,
                                       text=True, stderr=subprocess.PIPE).strip()

    try:
        revision = git("rev-parse", "HEAD")
    except subprocess.CalledProcessError as exc:
        # Handover archives intentionally omit .git. Record the absence;
        # never invent a revision or treat an archive as a clean checkout.
        if "not a git repository" not in (exc.stderr or "").lower():
            raise
        revision, dirty = None, None
    else:
        dirty = bool(git("status", "--porcelain"))

    code = sorted((root / "src" / "ev_charging").rglob("*.py"))
    return {
        "revision": revision,
        "dirty": dirty,
        "source_origin": ("archive_without_git" if revision is None else "git"),
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(
            p.read_bytes()).hexdigest()
            for p in code + [Path(__file__).resolve()]},
        "python": platform.python_version(), "os": platform.platform(),
        "machine": platform.machine(), "units": "CU, kWh, kW, ms",
        "station_defaults": [asdict(SimulationConfig.for_station(n))
                             for n in design.chargers],
        "arrival_defaults": asdict(ArrivalModel()),
        "prices_cu_grid_kwh": generate_prices(SimulationConfig()),
        "scope": "Exploratory development only. See manifest for overrides.",
    }


def run(design: Design, output: Path) -> Row:
    """Fail visibly in a fresh directory. Never replace a scenario."""
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    context = "configuration"
    try:
        settings = asdict(design)
        save(output / "benchmark_config.json", settings)
        metadata = provenance(design)
        tables = defaultdict(list)
        for i, spec in enumerate(manifest(design), 1):
            context = spec["scenario"]
            scenario(design, spec, tables, output)
            if i % len(design.scenario_seeds) == 0:
                print(i, context, "completed", flush=True)
        context = "aggregation"
        then = perf_counter()
        aggregate(design, tables)
        aggregated = perf_counter()
        verified = validate(design, tables)
        context = "dashboard"
        before = perf_counter()
        html = render(design, tables, verified)
        rendered = perf_counter()
        context = "export"
        save(output / "validation.json", verified)
        for name, rows in tables.items():
            if name != "runtime":
                csv_file(output / (name + ".csv"), rows)
        with (output / "report.html").open("x", encoding="utf-8") as f:
            f.write(html)
        tables["runtime"].append({
            "stage": "global", "aggregation_ms": (aggregated - then) * 1000,
            "validation_ms": (before - aggregated) * 1000,
            "dashboard_ms": (rendered - before) * 1000,
            "disk_export_ms": (perf_counter() - rendered) * 1000,
        })
        csv_file(output / "runtime.csv", tables["runtime"])
        metadata["elapsed_s"] = perf_counter() - start
        save(output / "metadata.json", metadata)
        return verified
    except Exception as error:
        save(output / "failure.json",
             {"context": context, "error": repr(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/baseline_benchmark_v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(Design.load(args.config), args.output))
