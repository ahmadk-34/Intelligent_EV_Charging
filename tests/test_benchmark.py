"""Small, deterministic tests for the matched-day evaluation protocol."""

import csv
import json
import re
import unittest
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    PublicStationInfo, StationObservation,
)
from ev_charging.evaluation.aggregation import (
    Bootstrap, daily, describe, frequency, paired, pooled, quantile,
)
from ev_charging.evaluation.benchmark import (
    POLICIES, RANDOM, Design, manifest, regret, scenario,
)
from ev_charging.evaluation.dashboard import plot
from ev_charging.optimization.bounds import Incumbents
from experiments.run_baseline_benchmark import run


ROOT = Path(__file__).resolve().parents[1]


def design() -> Design:
    """Use known development inputs without running the full matrix."""
    config = Design.load(ROOT / "configs/baseline_benchmark_v1.json")
    return replace(config, chargers=(1,), multipliers=(1,),
                   scenario_seeds=(42,), representatives=(),
                   exact_seeds=(), resamples=30)


def rows(path: Path) -> list[dict[str, str]]:
    """Read exported cells without coercing nulls to zero."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class StatisticsTests(unittest.TestCase):
    """Use hand calculations and independently generated resamples."""

    def test_quartiles_sample_sd_and_missing(self) -> None:
        result = describe([4, 1, None, 3, 2])
        self.assertEqual(result["valid"], 4)
        self.assertEqual(result["undefined"], 1)
        self.assertEqual(result["median"], 2.5)
        self.assertEqual(result["q1"], 1.75)
        self.assertEqual(result["q3"], 3.25)
        self.assertAlmostEqual(result["sd"], (5 / 3) ** 0.5)
        self.assertEqual(quantile([2, 10], 0.25), 4)
        self.assertIsNone(describe([None])["mean"])
        self.assertIsNone(describe([7])["sd"])

    def test_repeated_policy_unit(self) -> None:
        t = defaultdict(list)
        for i, x in enumerate((1, 3, 5)):
            t["episode_results"].append({
                "family": "1x1", "scenario": "1x1-42", "policy": RANDOM,
                "scenario_seed": 42, "chargers": 1, "multiplier": 1,
                "completed": i, "bill_fraction": str(x),
                "battery_fraction": "1", "metric": x,
            })
        self.assertEqual([d["metric"] for d in daily(t, ["metric"])], [3])
        self.assertEqual(t["within_random"][0]["sd"], 2)

    def test_pooled_ratio(self) -> None:
        days = [{"completed": c, "admitted": a}
                for c, a in [(1, 1), (0, 9), (0, 0)]]
        self.assertEqual(pooled(days, "admitted_completion_rate"), 0.1)
        self.assertEqual(describe([1, 0, None])["mean"], 0.5)
        self.assertIsNone(pooled(days[-1:], "admitted_completion_rate"))

    def test_missing_pairs_and_order(self) -> None:
        a = [{"scenario": i, "x": v} for i, v in enumerate((1, 4, None))]
        b = [{"scenario": i, "x": v} for i, v in enumerate((3, 0, 0))]
        result = paired(a, b[::-1], "x", Bootstrap(20, 100))
        self.assertEqual(result["mean"], 1)
        self.assertEqual(result["undefined"], 1)
        with self.assertRaises(ValueError):
            paired(a, b[1:], "x", Bootstrap(20, 10))

    def test_bootstrap(self) -> None:
        a = Bootstrap(9, 500)
        self.assertEqual(a.interval([0, 2]), {"ci_low": 0, "ci_high": 2})
        self.assertEqual(a.interval([1, 2, 5, 9]),
                         Bootstrap(9, 500).interval([1, 2, 5, 9]))
        self.assertIsNone(a.interval([])["ci_low"])
        self.assertEqual(a.interval([7])["ci_high"], 7)

    def test_frequency_units(self) -> None:
        records = [{
            "scenario": i, "economic_outcome": outcome,
            "economic_regret_cu": None if i else int(outcome == "strict"),
        } for i, tags in enumerate((("match", "strict", "match"),
                                    ("unresolved", "strict", "unresolved")))
            for outcome in tags]
        mean = frequency(records, "economic", "mean")
        best = frequency(records, "economic", "best")
        trials = frequency(records, "economic", "trials")
        self.assertEqual((mean["units"], mean["strict"]), (2, 2))
        self.assertEqual((best["matches"], best["unresolved"]), (1, 1))
        self.assertEqual(trials["certified_units"], 3)
        self.assertEqual(trials["certified_days"], 1)
        self.assertAlmostEqual(trials["match_rate_certified"], 2 / 3)

    def test_certified_and_unresolved_gaps(self) -> None:
        ref = Incumbents(Fraction(3), Fraction(10), Fraction(5),
                         Fraction(8), "RandomPolicy-2", "LSTPolicy-1")
        bounds = {"economic_status": "unresolved",
                  "energy_status": "exact_search"}
        row = regret(ref, bounds, Fraction(6), Fraction(7))
        self.assertEqual(row["economic_regret_lower_cu"], 1)
        self.assertEqual(row["economic_regret_upper_cu"], 3)
        self.assertIsNone(row["economic_regret_cu"])
        self.assertEqual(row["energy_regret_kwh"], 1)
        self.assertEqual(row["energy_regret_upper_kwh"], 1)
        tied = regret(ref, bounds, Fraction(5), Fraction(8))
        self.assertEqual(tied["economic_outcome"], "unresolved")
        self.assertEqual(tied["energy_outcome"], "match")
        tiny = regret(ref, bounds, Fraction(5) + Fraction(1, 10**20),
                      Fraction(8))
        self.assertEqual(tiny["economic_outcome"], "strict")

    def test_chart_source(self) -> None:
        record = {"policy": RANDOM, **describe([0.1, 0.6, 1])}
        html = plot([record], "admitted_fulfillment", "Delivery")
        svg = ElementTree.fromstring(re.search(r"<svg.*</svg>", html)[0])
        self.assertEqual(float(svg.find("g").attrib["data-value"]), 0.6)
        x = float(svg.find("g/circle").attrib["cx"])
        self.assertAlmostEqual((x - 111) / 288, 0.6)


class ProtocolTests(unittest.TestCase):
    """Exercise the production runner on temporary, small matrices."""

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_design_validation(self) -> None:
        for change in ({"chargers": (1, 1)}, {"multipliers": (-1,)},
                       {"policies": ("unknown", RANDOM)}, {"resamples": 0},
                       {"representatives": ("absent",)},
                       {"scenario_seeds": ()}, {"random_repetitions": 0}):
            with self.assertRaises(ValueError):
                replace(design(), **change)

    def test_manifest_and_seed_streams(self) -> None:
        cfg = Design.load(ROOT / "configs/baseline_benchmark_v1.json")
        cases = manifest(cfg)
        self.assertEqual(len(cases), 240)
        self.assertEqual(len({c["scenario"] for c in cases}), 240)
        seeds = {s for c in cases for s in c["random_seeds"]}
        self.assertEqual(len(seeds), 720)
        self.assertTrue(seeds.isdisjoint(cfg.scenario_seeds))
        self.assertEqual(cases, manifest(replace(cfg, bootstrap_seed=9)))
        self.assertEqual(cases[0]["scenario"], "1x0.5-100")

    def test_lifecycle_isolation_and_shared_offers(self) -> None:
        events = []
        generated = []
        original = ArrivalModel.generate

        def spy(model, cfg):
            generated.append(cfg.random_seed)
            return original(model, cfg)

        class Observer:
            def reset(self):
                events.append("reset")

            def select_action(self, state, public):
                events.append((type(state), type(public)))
                return 0

        with patch.dict(POLICIES, {"Observer": Observer}), patch.object(
            ArrivalModel, "generate", spy,
        ):
            cfg = replace(design(), policies=(RANDOM, "Observer"))
            tables = defaultdict(list)
            scenario(cfg, manifest(cfg)[0], tables, self.root)
        self.assertEqual(generated, [42])
        self.assertEqual(events, ["reset"] + [
            (StationObservation, PublicStationInfo)
        ] * 96)
        outcomes = tables["episode_results"]
        self.assertEqual(len(outcomes), 4)
        for k in ("admitted", "rejected", "offered_requested_kwh"):
            self.assertEqual(len({r[k] for r in outcomes}), 1)

    def test_tariff_accounting_and_provenance(self) -> None:
        t = defaultdict(list)
        scenario(design(), manifest(design())[0], t, self.root)
        for r in t["episode_results"]:
            bands = [b for b in t["tariff_utilization"]
                     if b["trace"] == r["trace"]]
            self.assertEqual(sum(b["steps"] for b in bands), 96)
            self.assertAlmostEqual(sum(b["grid_kwh"] for b in bands),
                                   r["grid_energy_kwh"])
            self.assertAlmostEqual(sum(b["bill_cu"] for b in bands),
                                   r["electricity_cost"])
        traces = t["episode_results"] + t["offline_schedules"]
        bounds = t["offline_bounds"][0]
        self.assertEqual(bounds["energy_status"], "equality")
        self.assertEqual(bounds["economic_status"], "unresolved")
        for objective in ("energy", "economic"):
            self.assertIn(bounds[objective + "_source"],
                          {r["trace"] for r in traces})

    def test_budget_and_independent_status(self) -> None:
        cfg = replace(design(), max_states=1, exact_seeds=(42,))
        t = defaultdict(list)
        scenario(cfg, manifest(cfg)[0], t, self.root)
        row = t["offline_bounds"][0]
        self.assertEqual(row["energy_status"], "equality")
        self.assertEqual(row["economic_status"], "resource limit reached")
        self.assertIsNone(row["economic_optimum_cu"])

    def test_empty_serialization_and_reproduction(self) -> None:
        cfg = replace(design(), multipliers=(0,), representatives=("1x0-42",))
        a, b = self.root / "a", self.root / "b"
        self.assertEqual(run(cfg, a), run(cfg, b))
        self.assertEqual(json.loads((a / "validation.json").read_text())[
            "empty_days"], 1)
        for file in a.rglob("*"):
            if file.is_file() and file.name not in (
                "runtime.csv", "metadata.json", "report.html",
            ):
                self.assertEqual(file.read_bytes(),
                                 (b / file.relative_to(a)).read_bytes())
        episodes = rows(a / "episode_results.csv")
        self.assertEqual(len(episodes), 8)
        self.assertEqual(episodes[0]["admitted_fulfillment"], "null")
        self.assertEqual(json.loads(episodes[0]["actions"]), [0] * 96)
        self.assertEqual(len(list(a.rglob("report.html"))), 9)
        with self.assertRaises(FileExistsError):
            run(cfg, a)

    def test_failed_run_is_visible(self) -> None:
        out = self.root / "failed"
        with patch.object(ArrivalModel, "generate", side_effect=ValueError):
            with self.assertRaises(ValueError):
                run(design(), out)
        error = json.loads((out / "failure.json").read_text())
        self.assertEqual(error["context"], "1x1-42")
        self.assertFalse((out / "validation.json").exists())
