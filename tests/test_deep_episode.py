"""Station integration checks independent of relative policy quality."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from ev_charging.agents.dqn import DQN, DQNConfig, torch
from ev_charging.deep_episode import reconcile, station, train_day
from ev_charging.environment.arrivals import ArrivalModel


class MeterTests(unittest.TestCase):
    def test_reject_unassigned_before_generation(self) -> None:
        with patch.object(ArrivalModel, "generate") as generate:
            for seed, role in ((True, "development"), (42, "validation"),
                               (60001, "test"), (80001, "training")):
                with self.assertRaises(ValueError):
                    station(1, seed, role)
            generate.assert_not_called()

    def test_bad_meter_and_duplicate_penalty(self) -> None:
        env = station(1, 42, "development")
        _, reward, _, info = env.step_index(0)
        for bad in (replace(info, loss_kwh=1), replace(info, shortage_penalty=5)):
            with self.assertRaises(ArithmeticError):
                reconcile(bad, reward, env.config)
        with self.assertRaises(ArithmeticError):
            reconcile(info, reward - 1, env.config)


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class EpisodeTests(unittest.TestCase):
    def test_full_days_and_public_replay(self) -> None:
        for n in (1, 2, 3, 6):
            agent = DQN(DQNConfig(chargers=n, hidden=(5,)))
            before = agent.online.to_json()
            day = train_day(agent, 42, "development")
            metrics = day.episode.metrics
            self.assertEqual(metrics["capacity_violations"], 0)
            self.assertEqual(metrics["transitions"], 96)
            self.assertAlmostEqual(metrics["cumulative_reward"],
                                   -metrics["electricity_cost"]
                                   - 5 * metrics["unmet_kwh"])
            self.assertNotEqual(agent.online.to_json(), before)
            self.assertEqual(len(day.updates), 17)
            self.assertEqual(sum(u.synced for u in day.updates), 2)
            replay = list(agent.replay)
            self.assertTrue(replay[-1].terminal)
            self.assertTrue(replay[-1].next_mask.empty)
            for i, t in enumerate(replay):
                self.assertEqual(t.features, 8 + 10*n)
                self.assertEqual(t.action, day.episode.actions[i])
                self.assertTrue(t.mask.allows(t.action))
                if i:
                    self.assertEqual(replay[i-1].next_state, t.state)
                    self.assertEqual(replay[i-1].next_mask, t.mask)

    def test_no_scenario_or_info_in_selection(self) -> None:
        a = DQN(DQNConfig(hidden=()))
        with patch.object(a, "select", wraps=a.select) as select:
            train_day(a, 42, "development")
        for call in select.call_args_list:
            features, mask = call.args
            self.assertFalse(call.kwargs)
            self.assertTrue(all(type(x) is float for x in features))
            self.assertTrue(all(type(x) is bool for x in mask))

    def test_frozen_pool_cannot_be_used_to_update(self) -> None:
        a = DQN(DQNConfig(hidden=()))
        with self.assertRaises(ValueError):
            train_day(a, 70000, "validation")
        self.assertEqual(a.decisions, 0)

    def test_independent_replay_of_two_days(self) -> None:
        agents = [DQN(DQNConfig(hidden=(5,), capacity=40)) for _ in range(2)]
        for seed in (42, 117):
            a, b = [train_day(x, seed, "development") for x in agents]
            self.assertEqual(a.episode, b.episode)
            self.assertEqual(a.updates, b.updates)
        self.assertEqual(agents[0].online.to_json(), agents[1].online.to_json())
        self.assertEqual(len(agents[0].replay), 40)
        self.assertEqual(agents[0].replay.added, 192)
