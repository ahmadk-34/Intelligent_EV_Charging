"""Analytical fixtures for masked online learning without a simulator."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from ev_charging.agents.dqn import DQN, DQNConfig, torch
from ev_charging.agents.replay import build
from ev_charging.training import Exploration

ZERO = (0.0,) * 18
LIVE = (True, True, False)
DONE = (False,) * 3
CFG = DQNConfig(hidden=(), batch=1, warmup=1, frequency=1, sync=2,
                optimizer="sgd", learning_rate=0.2, huber_delta=None)


def sample(terminal=False, reward=-1.65):
    """A legal fixed-action fixture with a huge masked alternative."""
    return build(ZERO, LIVE, 0, reward, ZERO, DONE if terminal else LIVE,
                 terminal)


def biases(net, values):
    """Set a linear output for deterministic zero-feature checks."""
    with torch.no_grad():
        list(net.parameters())[-1].copy_(torch.tensor(values,
                                                     dtype=torch.float64))


class SettingsTests(unittest.TestCase):
    def test_invalid_settings(self):
        for key, bad in (("capacity", 0), ("warmup", -1), ("warmup", True),
                         ("frequency", 0), ("batch", 513), ("sync", 0),
                         ("optimizer", "bad"), ("learning_rate", float("nan")),
                         ("huber_delta", False), ("decay_decisions", 0),
                         ("chargers", 4), ("hidden", (0,)), ("master", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(CFG, **{key: bad})


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class DQNTests(unittest.TestCase):
    def setUp(self):
        self.agent = DQN(CFG)
        biases(self.agent.online, [-4, 0, 999])
        biases(self.agent.target, [-3, -1.5, 999])

    def test_hand_calculation(self):
        result = self.agent.observe(sample())
        self.assertAlmostEqual(result.mean_td, 0.85)
        self.assertAlmostEqual(result.loss, 0.36125)
        self.assertAlmostEqual(result.gradient_norm, 0.85)
        self.assertAlmostEqual(list(self.agent.online.parameters())[1][0].item(),
                               -3.83)
        self.assertFalse(result.synced)

    def test_terminal_has_no_network_call(self):
        with patch.object(self.agent.target, "forward",
                          side_effect=AssertionError("bootstrap")):
            y = self.agent.targets((sample(True, -0.3),))
            self.assertEqual(y.item(), -0.3)

    def test_only_live_rows_and_detached(self):
        net = self.agent.target
        with patch.object(net, "forward", wraps=net.forward) as called:
            y = self.agent.targets((sample(True, -0.3), sample(), sample(True)))
        self.assertEqual(called.call_args.args[0].shape[0], 1)
        self.assertEqual(y.tolist(), [-0.3, -3.15, -1.65])
        self.assertFalse(y.requires_grad)
        self.agent.observe(sample())
        self.assertTrue(all(p.grad is None and not p.requires_grad
                            for p in net.parameters()))

    def test_storage_and_update_clock(self):
        a = DQN(replace(CFG, frequency=2, warmup=3, batch=2))
        for p, q in zip(a.online.parameters(), a.target.parameters(), strict=True):
            self.assertNotEqual(p.data_ptr(), q.data_ptr())
        initial = a.target.to_json()
        for i in range(1, 7):
            update = a.observe(sample(True))
            if i not in (4, 6):
                self.assertIsNone(update)
            if i < 6:
                self.assertEqual(initial, a.target.to_json())
        self.assertTrue(update.synced)
        self.assertEqual((a.decisions, a.updates), (6, 2))
        self.assertEqual(a.online.to_json(), a.target.to_json())
        self.assertNotEqual(initial, a.target.to_json())

    def test_behavior_masks_and_separate_streams(self):
        for eps in (0.0, 1.0):
            cfg = replace(CFG, exploration=Exploration("constant", eps))
            a, b = DQN(cfg), DQN(cfg)
            for agent in (a, b):
                biases(agent.online, [0, 0, 999])
            replay_state = a.replay.added
            actions = [a.select(ZERO, LIVE) for _ in range(64)]
            self.assertEqual(set(actions), {0, 1})
            self.assertEqual(actions, [b.select(ZERO, LIVE) for _ in actions])
            self.assertEqual(a.replay.added, replay_state)
            with self.assertRaises(ValueError):
                a.select(ZERO, DONE)
            with self.assertRaises(ValueError):
                a.select((float("nan"),) * 18, LIVE)

    def test_schedule_and_warmup(self):
        a = DQN(replace(CFG, decay_decisions=3, warmup=8))
        for expected in (0.8, 0.45, 0.1, 0.1):
            self.assertAlmostEqual(a.epsilon, expected)
            self.assertIsNone(a.observe(sample()))

    def test_adam_huber_repeated_updates(self):
        a = DQN(replace(CFG, optimizer="adam", huber_delta=1.0))
        before = a.online.to_json()
        for _ in range(4):
            update = a.observe(sample(True, -100))
            self.assertEqual(update.gradient_norm, 1.0)
        self.assertNotEqual(a.online.to_json(), before)

    def test_wrong_shape_before_insertion(self):
        with self.assertRaises(ValueError):
            self.agent.observe(build((0,), LIVE, 0, 0, (0,), DONE, True))
        self.assertEqual(self.agent.decisions, 0)
        self.assertEqual(self.agent.replay.added, 0)

    def test_nonfinite_failure_latches(self):
        biases(self.agent.target, [0, float("nan"), 0])
        with self.assertRaises(ArithmeticError):
            self.agent.observe(sample())
        self.assertIn("Decision 1", self.agent.failure)
        self.assertEqual(self.agent.updates, 0)
        with self.assertRaises(RuntimeError):
            self.agent.observe(sample())
