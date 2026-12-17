"""Double DQN target selection, scoring and random stream boundaries."""

import unittest
from dataclasses import replace
from random import Random
from unittest.mock import patch

from ev_charging.agents.double_dqn import DoubleDQN
from ev_charging.agents.dqn import DQN, torch
from tests.test_dqn import CFG, biases, sample


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class DoubleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = DoubleDQN(CFG)
        biases(self.agent.online, [-1, -4, 1000])
        biases(self.agent.target, [-6, -2, 999])

    def test_distinct_targets(self) -> None:
        standard = DQN(CFG)
        biases(standard.online, [-1, -4, 1000])
        biases(standard.target, [-6, -2, 999])
        batch = (sample(False, -1),)
        self.assertEqual(standard.targets(batch).item(), -3)
        self.assertEqual(self.agent.targets(batch).item(), -7)

    def test_no_terminal_evaluation(self) -> None:
        with patch.object(self.agent.online, "forward") as online, \
                patch.object(self.agent.target, "forward") as target:
            self.assertEqual(self.agent.targets((sample(True),)).item(), -1.65)
            online.assert_not_called()
            target.assert_not_called()

    def test_mixed_rows_no_gradients_or_unique_draws(self) -> None:
        before = self.agent.bootstrap.getstate()
        y = self.agent.targets((sample(), sample(True, -2), sample()))
        self.assertFalse(y.requires_grad)
        self.assertEqual(y.tolist(), [-7.65, -2, -7.65])
        self.assertEqual(before, self.agent.bootstrap.getstate())
        self.assertTrue(all(p.grad is None for p in self.agent.online.parameters()))

    def test_ties_advance_only_bootstrap_stream(self) -> None:
        agent = self.agent
        self.assertEqual(len(set(agent.seeds.values())), 6)
        biases(agent.online, [1, 1, 10])
        expected = Random(agent.seeds["bootstrap"])
        saved = agent.ties.getstate(), agent.explore.getstate()
        batch = (sample(False, -1), sample(True, -1)) * 32
        y = agent.targets(batch).tolist()
        self.assertEqual(y[::2], [expected.choice((-7, -3)) for _ in range(32)])
        self.assertEqual(y[1::2], [-1] * 32)
        self.assertEqual(agent.bootstrap_ties, 32)
        self.assertEqual(expected.getstate(), agent.bootstrap.getstate())
        self.assertEqual(saved, (agent.ties.getstate(), agent.explore.getstate()))

    def test_close_alternatives_excluded(self) -> None:
        biases(self.agent.online, [1.0, 1.0 + 1e-14, 10])
        self.assertEqual(self.agent.targets((sample(False, -1),)).item(), -3)
        self.assertEqual(self.agent.bootstrap_near, 1)
        self.assertEqual(self.agent.bootstrap_ties, 0)

    def test_step_and_sync(self) -> None:
        a = self.agent
        result = a.observe(sample(False, -1))
        self.assertEqual(result.mean_td, -6)
        self.assertAlmostEqual(list(a.online.parameters())[1][0].item(), -2.2)
        self.assertTrue(all(p.grad is None for p in a.target.parameters()))
        self.assertTrue(a.observe(sample()).synced)
        self.assertEqual(a.target.to_json(), a.online.to_json())
        for p, q in zip(a.target.parameters(), a.online.parameters(), strict=True):
            self.assertNotEqual(p.data_ptr(), q.data_ptr())

    def test_reproducible_batch_updates(self) -> None:
        config = replace(CFG, batch=4, warmup=4)
        agents = [DoubleDQN(config) for _ in range(2)]
        for i in range(10):
            updates = [a.observe(sample(i % 3 == 0)) for a in agents]
            self.assertEqual(*updates)
        self.assertEqual(*(a.online.to_json() for a in agents))
