"""Step 4.7 tests using synthetic observations and development days only."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ev_charging.agents.action_values import SparseQTable
from ev_charging.agents.model import TabularModel
from ev_charging.scenarios import Scenarios
from experiments.analyze_comparison import check_day, publish
from experiments.comparison_report import render
from experiments.comparison_stats import (
    BILL, GAIN, REWARD, SERVICE, certificates, contrast, daily, distribution,
    interval, resample, service_rule,
)
from experiments.run_comparison import (
    LOCK, METHODS, SELECTED, assignments, design, encode, fit_file, frozen,
    partitions, read, simulate, snapshot,
)


def fixture(gain: int, demand: int) -> dict:
    """Give both populations the same single request or an empty day."""
    return {
        REWARD: -5 * (demand - gain) - gain, BILL: gain, GAIN: gain,
        "unmet_kwh": demand - gain, "completed": int(gain == demand > 0),
        "admitted": int(demand > 0), "offered": int(demand > 0),
        "admitted_requested_kwh": demand, "offered_requested_kwh": demand,
        SERVICE[0]: gain / demand if demand else None,
    }


class EstimationTests(unittest.TestCase):
    """Keep the day and shared training block as the sampling units."""

    def test_empty_and_pooled_service(self) -> None:
        rows = [daily([fixture(g, n)]) for g, n in [(0, 0), (1, 1), (0, 9)]]
        result = distribution(rows)
        self.assertEqual(result[SERVICE[0]]["mean"], 0.5)
        self.assertEqual(result[SERVICE[0]]["pooled"], 0.1)
        self.assertEqual(result[SERVICE[0]]["undefined"], 1)
        self.assertEqual(result[BILL]["mean"], 1 / 3)
        self.assertEqual(result[BILL]["median"], 0)
        with self.assertRaises(ValueError):
            daily([fixture(0, 0), fixture(0, 2)])

    def test_reference_sign_undefined_and_percentiles(self) -> None:
        x = contrast({"mean": -2}, {"mean": -4}, [-2, -1], [-4, -3])
        self.assertEqual((x["delta"], x["relative_pct"]), (2, 50))
        self.assertEqual(x["low"], 2)
        self.assertIsNone(contrast({"mean": 0}, {"mean": 0},
                                   [0], [0])["relative_pct"])
        self.assertAlmostEqual(interval([0, None, 100])["high"], 97.5)
        self.assertEqual(interval([None]), dict(n=0, low=None, high=None))

    def test_crossed_resampling(self) -> None:
        fits = [[fixture(j, n) for j in range(5)] for n in (5, 10)]
        matrix = {name: fits for name in SELECTED}
        draws = resample(matrix, 100, 7)
        self.assertEqual(draws, resample(matrix, 100, 7))
        left, right = draws.values()
        self.assertEqual(left, right)
        self.assertGreater(len(set(left[BILL])), 1)
        self.assertGreater(len(set(left["unmet_kwh"])), 1)
        # A single block draw is reused on both days. Every sampled mean
        # therefore lies on a 1/5 grid even when different days are drawn.
        for bill in left[BILL]:
            self.assertAlmostEqual(bill * 5, round(bill * 5))

    def test_bad_matrix_and_zero_denominator(self) -> None:
        empty = [[fixture(0, 0)]]
        self.assertEqual(resample({"Random": empty}, 2, 8)["Random"][
            SERVICE[0]], [None, None])
        with self.assertRaises(ValueError):
            resample({"SARSA": empty}, 10, 3)
        with self.assertRaises(ValueError):
            resample({"Random": empty, "EDF": [[fixture(1, 1)]]}, 10, 3)

    def test_both_intervals_required(self) -> None:
        pair = {k: interval([0]) for k in SERVICE}
        pair[BILL] = interval([-2])
        self.assertTrue(service_rule(pair)["lower_bill"])
        pair[SERVICE[1]] = interval([-0.03])
        self.assertEqual(service_rule(pair)["service"], "Deficit")
        self.assertFalse(service_rule(pair)["lower_bill"])
        pair[SERVICE[1]] = interval([-0.03, 0.01])
        self.assertEqual(service_rule(pair)["service"], "Unresolved")
        pair[SERVICE[1]] = interval([-0.02])
        pair[BILL] = interval([0])
        self.assertEqual(service_rule(pair)["service"], "Comparable")
        self.assertFalse(service_rule(pair)["lower_bill"])


class ComparisonTests(unittest.TestCase):
    """Exercise the locked allocation and matched execution contract."""

    def test_locked_partition_and_streams(self) -> None:
        rows = assignments()
        split = partitions()
        old = set(split.training + split.validation + split.test)
        seeds = {r["seed"] for r in rows}
        self.assertEqual(seeds, set(range(40000, 40288)))
        self.assertTrue(old.isdisjoint(seeds))
        self.assertEqual([r["load"] for r in rows], [0.5]*96+[1]*96+[3]*96)
        streams = [s for r in rows for s in r["random"] + r["ties"]]
        self.assertEqual(len(set(streams)), 2880)
        self.assertTrue(seeds.isdisjoint(streams))
        self.assertEqual(rows, assignments())

    def test_model_lock_and_change_rejection(self) -> None:
        hashes = read(LOCK)
        self.assertEqual(set(hashes), set(map(str, range(105, 115))))
        self.assertEqual(len(set(hashes.values())), 10)
        entry = dict(index=105, algorithm="q_learning", stage="confirm",
                     rep=0, candidate=vars(SELECTED["Q-learning"][2]),
                     budget=2000)
        with patch("experiments.run_comparison.audit", return_value={
            105: entry,
        }), patch("experiments.run_comparison.digest", return_value="bad"):
            with self.assertRaisesRegex(ValueError, "Incorrect fit 105"):
                frozen(Path("unused"))

    def test_fit_directory_name_is_zero_padded(self) -> None:
        """The study writes fit_000 names. A bare index would miss them."""
        study = Path("study")
        self.assertEqual(fit_file(study, 7).parent.name, "fit_007")
        self.assertEqual(fit_file(study, 105).parent.name, "fit_105")
        self.assertEqual(fit_file(study, 7).name, "policy_2000.json")
        for index in (0, 7, 99, 105, 119):
            self.assertEqual(fit_file(study, index),
                             study / f"fit_{index:03}" / "policy_2000.json")

    def test_audited_record_must_be_the_requested_trial(self) -> None:
        """Reject a summary whose own trial ID is not the one requested."""
        entry = dict(index=106, algorithm="q_learning", stage="confirm",
                     rep=0, candidate=vars(SELECTED["Q-learning"][2]),
                     budget=2000)
        # The identity check precedes any digest, so no file is needed.
        with patch("experiments.run_comparison.audit",
                   return_value={105: entry}):
            with self.assertRaisesRegex(ValueError, "Incorrect fit 105"):
                frozen(Path("unused"))

    def test_development_day_replay_and_corrupt_inputs(self) -> None:
        models = {}
        for algorithm, first, setting in SELECTED.values():
            for i in range(first, first + 5):
                encoder = setting.encoder(Scenarios((100,)))
                table = SparseQTable(encoder, initial_value=setting.initial)
                models[i] = TabularModel(algorithm, 1, table)
        original = {k: snapshot(v) for k, v in models.items()}
        seen = {k: set() for k in models}
        plan = replace(design(), exact_seeds=(100, 102))
        for seed in (100, 102):
            case = dict(seed=seed, load=1, random=list(range(11, 16)),
                        ties=list(range(21, 26)))
            result, times = simulate(plan, case, models, seen)
            again, _ = simulate(plan, case, models, seen)
            self.assertEqual(encode(result), encode(again))
            day = json.loads(encode(result))
            check_day(day, times, case)
            runs = [r for r in day["traces"].values() if "method" in r]
            self.assertEqual({r["method"] for r in runs}, set(METHODS))
            for r in runs:
                if r["fit"]:
                    c = r["coverage"]
                    self.assertEqual(c["active_pair"] + c["idle_pair"], 96)
            self.assertEqual(certificates([day])["energy"]["proven"], 1)
            with self.assertRaises(ValueError):
                check_day(day, times, dict(case, seed=0))
            runs[0]["policy_seed"] = 99
            with self.assertRaises(ValueError):
                check_day(day, times, case)
        self.assertEqual({k: snapshot(v) for k, v in models.items()}, original)

    def test_unresolved_bound_is_not_an_optimum(self) -> None:
        b = dict(economic_status="resource limit reached",
                 energy_status="equality", economic_optimum_cu=None,
                 energy_optimum_kwh=5, economic_lower_cu=10,
                 energy_upper_kwh=5, economic_gap_cu=1, energy_gap_kwh=0,
                 individual_min_shortage_kwh=0)
        result = certificates([{"bounds": b}])
        self.assertEqual(result["economic"]["unresolved"], 1)
        self.assertIsNone(result["economic"]["optimum"]["mean"])
        self.assertEqual(result["energy"]["optimum"]["mean"], 5)

    def test_safe_report_and_exclusive_files(self) -> None:
        html = render({"title": "</script><script>unexpected"})
        self.assertNotIn("</script><script>unexpected", html)
        self.assertNotIn("__DATA__", html)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.html"
            publish(path, html)
            publish(path, html)
            with self.assertRaises(FileExistsError):
                publish(path, "changed")
