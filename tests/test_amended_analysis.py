"""Synthetic checks of survivor summaries and review data isolation."""

import json
from unittest import TestCase

from experiments.amended_analysis import cell_stats
from experiments.amended_report import render
from experiments.balanced_stats import METRICS, REWARD


class ConfirmationTest(TestCase):
    def test_missing_blocks(self):
        stats, vectors = cell_stats({"Double C00": {}}, None, 2)
        self.assertEqual(stats["Double C00"], {"complete": False, "ids": []})
        self.assertFalse(vectors)

    def test_survivors_only(self):
        a = dict.fromkeys(METRICS, 1.0)
        a.update(seed=123, actions=[10, 2], cumulative_reward=-5.0)
        b = dict(a, seed=124, cumulative_reward=-10.0)
        stats, vectors = cell_stats({"DQN C01": {1: [a, b], 3: [b, a]}}, None, 3)
        self.assertFalse(vectors)
        item = stats["DQN C01"]
        self.assertFalse(item["complete"])
        self.assertEqual(item["ids"], [1, 3])
        self.assertEqual(item["metrics"][REWARD]["ci"],
                         dict(point=-7.5, low=None, high=None, missing=None))
        self.assertEqual(item["actions"], {"10": 4, "2": 4})

    def test_offline_report(self):
        payload = {"failures": ["</script><script>alert(0)</script>"]}
        page = render(payload, "abc123")
        self.assertNotIn(payload["failures"][0], page)
        self.assertNotIn("<script src=", page)
        self.assertIn('id="failureRates"', page)
        raw = page.split('id="records" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(json.loads(raw), payload)
