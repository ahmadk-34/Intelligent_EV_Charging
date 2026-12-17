"""Independent synthetic checks of crossed resampling and service decisions."""

from random import Random
from statistics import fmean
from unittest import TestCase, skipIf

from experiments.balanced_stats import (
    BILL, METRICS, NUM, RATE, RAW, REWARD, contrast, estimates, interval,
    summary, torch, weights,
)


def fixture(day: int, rep: int) -> dict:
    """Two demand denominators give different pooled and daily means."""
    denominator = 1 + 2*day
    row = dict.fromkeys(RAW, 1)
    row.update(cumulative_reward=-day-10*rep, seed=day, actions=[0]*96,
               offered=denominator, admitted=denominator, utilization=1,
               admitted_requested_kwh=denominator,
               offered_requested_kwh=denominator)
    return dict(**row, **{key: 1/denominator for key in RATE})


class SummaryTests(TestCase):
    def test_pooled_and_defined_mean(self):
        rows = [fixture(0, 0), fixture(1, 0)]
        item = summary([rows], 1)["metrics"]["admitted_fulfillment"]
        self.assertAlmostEqual(item["mean"], 2/3)
        self.assertEqual(item["pooled"], .5)
        rows[0].update(admitted_fulfillment=None, admitted_requested_kwh=0,
                       battery_gain_kwh=0)
        item = summary([rows], 1)["metrics"]["admitted_fulfillment"]
        self.assertEqual(item["missing_rows"], 1)
        self.assertEqual(item["mean"], 1/3)


@skipIf(torch is None, "optional PyTorch")
class CrossedTests(TestCase):
    def test_explicit_block_then_day_resampling(self):
        rows = [[fixture(i, j) for i in range(2)] for j in range(5)]
        matrix = weights(Random(873), 2, 20)
        values = estimates(rows, matrix)
        rng = Random(873)
        for i in range(20):
            reps = [rng.randrange(5) for _ in range(5)]
            days = [rng.randrange(2) for _ in range(2)]
            panel = [rows[r][d] for r in reps for d in days]
            self.assertAlmostEqual(values[REWARD][i].item(), fmean(r[REWARD] for r in panel))
            self.assertAlmostEqual(values["admitted_completion_rate"][i].item(),
                                   10/sum(r["admitted"] for r in panel))
        self.assertEqual(values[REWARD][-1].item(), -20.5)

    def test_ranks_and_missing(self):
        series = torch.arange(NUM+1, dtype=torch.float64)
        self.assertEqual(interval(series), dict(point=10000, low=249, high=9749, missing=0))
        series[2] = float("nan")
        self.assertIsNone(interval(series)["low"])
        self.assertEqual(interval(series)["missing"], 1)

    def test_service_and_lower_cost(self):
        right = {key: torch.zeros(NUM+1, dtype=torch.float64) for key in METRICS}
        left = dict(right, electricity_cost=right[BILL]-1)
        self.assertTrue(contrast(left, right)["saving"])
        left["admitted_fulfillment"] = right["admitted_fulfillment"]-.03
        result = contrast(left, right)
        self.assertFalse(result["saving"])
        self.assertEqual(result["service"], "Deficit")
