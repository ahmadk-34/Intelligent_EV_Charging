"""Step 4.6 controls, block inference and study artifact checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from experiments.run_tabular_study import nominal, raw_days, run_trial, write
from experiments.tabular_analysis import (
    combine, paired, replay_probes, summarize_cell, verify_rows,
)
from experiments.tabular_design import (
    Candidate, Trial, candidates, interval, partitions, rank,
)
from experiments.tabular_measure import aggregate
from experiments.tabular_report import publish, render


class DesignTests(unittest.TestCase):
    """Check allocation without simulating experimental days."""

    def test_sealed_partition_and_blocks(self) -> None:
        split = partitions()
        self.assertEqual(split, partitions())
        self.assertEqual(len(split.test), 256)
        self.assertEqual(set(split.training + split.validation + split.test),
                         set(range(10000, 35400)))
        c = Candidate(0.2, "constant")
        train, val = [], set()
        for stage, n in (("budget", 3), ("confirm", 5)):
            for i in range(n):
                t = Trial(i, stage, "sarsa", c, i)
                days, batch = t.days(split)
                train.extend(days.seeds)
                val.update(batch.seeds)
                self.assertEqual(len(batch.seeds),
                                 48 if stage == "budget" else 96)
        self.assertEqual(tuple(train), split.training)
        self.assertEqual(val, set(split.validation))

    def test_matched_prefix_distinct_streams_and_encoders(self) -> None:
        split = partitions()
        c = Candidate(0.2, "constant")
        left = Trial(4, "budget", "q_learning", c, 0)
        right = Trial(41, "rates", "sarsa", c, 0)
        train, val = left.days(split)
        short, check = right.days(split)
        self.assertEqual(train.seeds[:500], short.seeds)
        self.assertEqual(val, check)
        self.assertNotEqual(left.policy_seed, right.policy_seed)
        self.assertEqual(left.checkpoints, (0, 100, 500, 2000, 5000))
        coarse = Candidate(0.2, "constant", "coarse").encoder(short)
        fine = Candidate(0.2, "constant", "fine").encoder(short)
        self.assertEqual(coarse.time_bin_steps, 4)
        self.assertEqual(coarse.remaining_edges, (1, 4, 16))
        self.assertEqual(fine.remaining_edges, tuple(range(1, 96)))

    def test_advancement_and_tie_order(self) -> None:
        rates = candidates("rates", [])
        self.assertEqual(len(set(rates)), 9)
        order = rank({c: [-1.0] * 3 for c in reversed(rates)}, 3)
        self.assertEqual(order, sorted(rates, key=lambda c: c.name))
        bins = candidates("bins", order)
        self.assertEqual(len(set(bins)), 6)
        self.assertTrue(all(c.alpha == order[0].alpha and
                            c.schedule == order[0].schedule for c in bins))
        self.assertEqual(candidates("confirm", bins), bins[:2])
        self.assertEqual(rank({bins[0]: [-1.001] * 3,
                               bins[1]: [-1.0] * 3}, 3)[0], bins[1])

    def test_bad_design_or_incomplete_stage(self) -> None:
        c = Candidate(0.5, "linear")
        for args in ((1, "linear"), (0.5, "other"), (0.5, "linear", "x"),
                     (0.5, "linear", "fine", False)):
            with self.assertRaises(ValueError):
                Candidate(*args)
        with self.assertRaises(ValueError):
            Trial(4, "budget", "sarsa", c, 3)
        with self.assertRaises(ValueError):
            candidates("confirm", [c])
        for scores in ([1], [0, float("nan"), 0]):
            with self.assertRaises(ValueError):
                rank({c: scores}, 3)

    def test_only_nominal_last_greedy_score(self) -> None:
        p = dict(k=2000, load=1, kind="greedy", reward=-100)
        r = dict(budget=2000, probes=[p, dict(p, load=3, reward=5),
                                      dict(p, k=0, reward=10),
                                      dict(p, kind="behavior", reward=20)])
        self.assertEqual(nominal(r), -100)
        r["probes"].append(p)
        with self.assertRaises(ValueError):
            nominal(r)


class AnalysisTests(unittest.TestCase):
    """Use hand-checkable observations and a temporary development replay."""

    def test_paired_block_inference(self) -> None:
        d = paired({"ci": interval([10, 15, 22])},
                   {"ci": interval([10, 14, 20])})
        self.assertEqual(d["values"], [0, 1, 2])
        self.assertEqual(d["sd"], 1)
        self.assertAlmostEqual(d["low"], 1 - 4.303 / 3**0.5)
        self.assertIsNone(interval([1])["sd"])
        with self.assertRaises(ValueError):
            interval([1, 2])

    def test_pooled_denominators_and_empty_days(self) -> None:
        empty = dict(days=1, reward=0, cost=0, unmet=0, empty=1, delivered=0,
                     requested=0, rejected_kwh=0, admitted=0, offered=0,
                     rejected=0, completed=0, peak=0, violations=0)
        self.assertIsNone(combine([empty])["completion"])
        full = dict(empty, requested=4, delivered=4, completed=1, admitted=1,
                    offered=1, empty=0, reward=-2, cost=2)
        low = dict(full, requested=12, rejected_kwh=4, completed=0, offered=2,
                   rejected=1, unmet=8, reward=-42)
        row = combine([empty, full, low])
        self.assertEqual(row["fulfillment"], 0.5)
        self.assertEqual(row["all_fulfillment"], 0.4)
        self.assertEqual(row["all_completion"], 1 / 3)
        self.assertEqual(row["reward"], -44 / 3)
        with self.assertRaises(ValueError):
            aggregate([])

    def test_replay_coverage_and_corrupt_records(self) -> None:
        t = Trial(1, "replay", "q_learning", Candidate(0.2, "linear",
                                                      initial=-25), 0)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trial = run_trial(root, t)
            cell = summarize_cell([trial])
            self.assertEqual(len(cell["training"]), 3)
            self.assertEqual(len(cell["probes"]), 8)
            self.assertEqual(replay_probes(root, [trial]), 32)
            start, finish = cell["probes"][0], cell["probes"][-2]
            x = start["counts"]
            self.assertGreater(x["multi"], 0)
            self.assertEqual(x["multi"], x["multi_pair"])
            self.assertEqual(x["single"], x["single_state"])
            self.assertEqual(x["strict"], 0)
            self.assertEqual(x["feasible"], x["unseen_legal"])
            y = finish["counts"]
            self.assertGreater(y["strict"], 0)
            self.assertEqual(y["strict"], y["strict_chosen"])
            self.assertEqual(y["single"] + y["multi"], 384)
            self.assertEqual(sum(u["n"] for u in finish["urgency"].values()),
                             384)
            path = root / "fit_001" / "training.jsonl.gz"
            days = tuple(range(100, 108)) * 3
            rows = verify_rows(path, days, 96)
            with self.assertRaises(ValueError):
                verify_rows(path, days[::-1], 96)
            rows[0]["metrics"]["cumulative_reward"] += 1
            broken = root / "broken.gz"
            raw_days(broken, rows)
            with self.assertRaises(ValueError):
                verify_rows(broken, days, 96)

    @patch("builtins.print")
    def test_safe_embedding_and_exclusive_publication(
        self, output: Mock,
    ) -> None:
        value = json.dumps({"x": "</script><script>bad"})
        self.assertNotIn("</script><script>bad", render(value))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("experiments.tabular_report.analyze", return_value={}):
                publish(root)
                publish(root)
                self.assertEqual(output.call_count, 2)
                with self.assertRaises(FileExistsError):
                    write(root / "analysis.json", {})
            with patch("experiments.tabular_report.analyze",
                       return_value={"different": True}):
                with self.assertRaises(FileExistsError):
                    publish(root)
            self.assertEqual((root / "analysis.json").read_text(), "{}")
