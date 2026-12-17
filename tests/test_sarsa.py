"""Numerical and sequencing checks for one-point masked SARSA."""

import random
import unittest
from dataclasses import FrozenInstanceError, replace
from math import inf, nan, nextafter
from unittest.mock import call, patch

from check_sarsa import run_day
from test_q_learning import station
from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.q_learning import QLearning, QUpdate
from ev_charging.agents.sarsa import SARSA
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.recording import checks, run_episode


class SarsaTests(unittest.TestCase):
    """Use the same successive drivers and rewards as the Q-learning cases."""

    def setUp(self) -> None:
        env = station()
        self.encoder = TabularEncoder(env.public_info)
        self.table = SparseQTable(self.encoder)
        self.learner = SARSA(
            self.table, learning_rate=0.2,
            discount_factor=env.config.discount_factor,
        )
        self.before = env.observation
        self.after, self.reward, _, _ = env.step_index(2)
        self.end, self.final_reward, _, _ = env.step_index(1)
        self.first = self.encoder.encode(self.before)
        self.second = self.encoder.encode(self.after)
        assert self.first is not None and self.second is not None
        self.live = self.before, 2, self.reward, self.after, False
        self.final = self.after, 1, self.final_reward, self.end, True

    def compare_targets(self, pending: int, expected: QUpdate) -> None:
        """Compare the two formulae on separately initialized tables."""
        other = SparseQTable(self.encoder)
        for table in (self.table, other):
            table.set(self.first, 2, -4)
            table.set(self.second, 0, -3)
            table.set(self.second, 1, -1.5)
            table.set(self.second, 2, 1e100)
        with patch.object(self.table, "max_value") as maximum:
            result = self.learner.update(*self.live, pending)
            maximum.assert_not_called()
        self.assertIsInstance(result, QUpdate)
        self.assertEqual(result.previous_value, expected.previous_value)
        self.assertAlmostEqual(result.target, expected.target)
        self.assertAlmostEqual(result.td_error, expected.td_error)
        self.assertAlmostEqual(result.new_value, expected.new_value)
        self.assertEqual(self.table.get(self.first, 2), result.new_value)
        self.assertEqual(self.table.get(self.second, 2), 1e100)
        control = QLearning(other, learning_rate=0.2, discount_factor=1)
        self.assertAlmostEqual(control.update(*self.live).new_value, -3.83)
        with self.assertRaises(FrozenInstanceError):
            result.target = 0

    def test_case_a_exploratory_negative_error(self) -> None:
        self.compare_targets(0, QUpdate(-4, -4.65, -0.65, -4.13))

    def test_case_b_greedy_positive_error(self) -> None:
        self.compare_targets(1, QUpdate(-4, -3.15, 0.85, -3.83))

    def test_case_c_terminal_only_reads_executed_pair(self) -> None:
        self.table.set(self.second, 1, -1)
        with patch.object(self.table, "get", wraps=self.table.get) as read:
            result = self.learner.update(*self.final)
            read.assert_called_once_with(self.second, 1)
        self.assertAlmostEqual(result.target, -0.30)
        self.assertAlmostEqual(result.td_error, 0.70)
        self.assertAlmostEqual(result.new_value, -0.86)
        self.assertEqual(self.table.pair_count, 1)

    def test_case_d_infeasible_successor_preserves_table(self) -> None:
        self.table.set(self.first, 2, -4)
        self.table.set(self.second, 2, 1e100)
        with self.assertRaises(ValueError):
            self.learner.update(*self.live, 2)
        self.assertEqual(self.table.get(self.first, 2), -4)
        self.assertEqual(self.table.get(self.second, 2), 1e100)
        self.assertEqual(self.table.pair_count, 2)

    def test_current_id_must_be_legal(self) -> None:
        for action in (2, 3, -1, True, 1.0, None, "1"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.learner.update(self.after, action, -1, self.end, True)
        self.assertEqual(self.table.pair_count, 0)

    def test_missing_invalid_and_unexpected_successors(self) -> None:
        with self.assertRaises(ValueError):
            self.learner.update(*self.live)
        for pending in (None, True, False, 1.0, -1, 3, "1", nan):
            with self.subTest(pending=pending), self.assertRaises(ValueError):
                self.learner.update(*self.live, pending)
        for pending in (0, 1, False, -1, "0"):
            with self.assertRaises(ValueError):
                self.learner.update(*self.final, pending)
        self.assertEqual(self.table.state_count, 0)

    def test_unseen_successor_does_not_allocate(self) -> None:
        self.table.set(self.second, 0, 8)
        result = self.learner.update(*self.live, 1)
        self.assertEqual(result.target, self.reward)
        self.assertAlmostEqual(result.new_value, -0.33)
        self.assertEqual(self.table.pair_count, 2)
        self.assertEqual(self.table.get(self.second, 1), 0)

    def test_rate_one_and_discount_boundaries(self) -> None:
        self.table.set(self.second, 1, -3)
        for gamma in (0, 0.5, 1):
            learner = replace(self.learner, learning_rate=1,
                              discount_factor=gamma)
            self.table.set(self.first, 2, -1e100)
            result = learner.update(*self.live, 1)
            self.assertEqual(result.target, self.reward - gamma * 3)
            self.assertEqual(result.new_value, result.target)
            with self.assertRaises(ValueError):
                learner.update(*self.live, 2)

    def test_invalid_parameters(self) -> None:
        for value in (True, None, -1, nextafter(1, inf), nan, inf, -inf,
                      10**400, "0.5"):
            with self.assertRaises(ValueError):
                replace(self.learner, learning_rate=value)
            with self.assertRaises(ValueError):
                replace(self.learner, discount_factor=value)
        with self.assertRaises(ValueError):
            replace(self.learner, learning_rate=0)
        with self.assertRaises(ValueError):
            replace(self.learner, table=None)

    def test_invalid_boundaries_cannot_write(self) -> None:
        bad = replace(self.after, action_mask=(True, True, True))
        for before, after, done, pending in (
            (self.before, self.after, 0, 1),
            (self.before, self.after, True, None),
            (self.after, self.end, False, 0),
            (self.before, self.before, False, 0),
            (self.after, self.before, False, 1),
            (self.before, self.end, True, None),
            (self.end, self.end, True, None),
            (self.before, bad, False, 1),
            (bad, self.end, True, None),
            (self.after, replace(self.end, price_per_kwh=1), True, None),
            (replace(self.before, price_per_kwh=inf), self.after, False, 1),
            (None, self.after, False, 1),
            (self.before, None, False, 1),
        ):
            with self.subTest(before=before, after=after, done=done):
                with self.assertRaises(ValueError):
                    self.learner.update(before, 0, -1, after, done, pending)
        self.assertEqual(self.table.state_count, 0)

    def test_nonfinite_reward_and_overflow_before_write(self) -> None:
        for value in (nan, inf, -inf, True, None, 10**400, "1"):
            with self.assertRaises(ValueError):
                self.learner.update(
                    self.before, 2, value, self.after, False, 0,
                )
        self.assertEqual(self.table.state_count, 0)
        self.table.set(self.second, 1, 1e308)
        with self.assertRaises(ValueError):
            self.learner.update(self.before, 2, 1e308, self.after, False, 1)
        self.assertEqual(self.table.state_count, 1)
        self.table.set(self.first, 2, -1e308)
        with self.assertRaises(ValueError):
            self.learner.update(*self.live, 1)
        self.assertEqual(self.table.get(self.first, 2), -1e308)

    def test_single_departure_penalty_per_driver(self) -> None:
        env = station(demand=3)
        before = env.observation
        after, reward, done, _ = env.step_index(0)
        live = self.learner.update(before, 0, reward, after, done, 0)
        self.assertEqual(live.target, -15)
        end, reward, done, _ = env.step_index(0)
        final = self.learner.update(after, 0, reward, end, done)
        self.assertAlmostEqual(final.target, -4.75)
        self.assertAlmostEqual(env.metrics.cumulative_reward, -19.75)


class SequenceTests(unittest.TestCase):
    """Check actual simulator calls, stream isolation and frozen execution."""

    def test_shared_key_carries_pre_update_choice(self) -> None:
        config = SimulationConfig(duration_hours=0.5)
        offers = [
            Vehicle(
                vehicle_id=str(t), capacity_kwh=64, initial_soc=0,
                target_soc=2.6125 / 64, max_power_kw=11, arrival_step=t,
                departure_step=t + 1, episode_intervals=2,
            )
            for t in (0, 1)
        ]
        env = ChargingStationEnv(config, offers, (0.60, 0.60))
        encoder = TabularEncoder(env.public_info, time_bin_steps=2)
        table = SparseQTable(encoder)
        learner = SARSA(table, learning_rate=0.2, discount_factor=1)
        behavior = EpsilonGreedyPolicy(table, epsilon=0, seed=7)
        key = encoder.encode(env.observation)
        assert key is not None
        for j, value in enumerate((-2, -1.1, -1)):
            table.set(key, j, value)
        with (
            patch.object(behavior, "select_action",
                         wraps=behavior.select_action) as select,
            patch.object(env, "step_index", wraps=env.step_index) as execute,
        ):
            day, samples = run_day(env, learner, behavior)
            self.assertEqual(select.call_count, 2)
            self.assertEqual(execute.call_args_list, [call(2), call(2)])
        second = day.intervals[1].before
        self.assertEqual(encoder.encode(second), key)
        self.assertEqual(samples[0][0], 2)
        self.assertAlmostEqual(samples[0][1].target, -2.65)
        self.assertAlmostEqual(samples[0][1].new_value, -1.33)
        self.assertAlmostEqual(samples[1][1].previous_value, -1.33)
        self.assertIsNone(samples[1][0])
        self.assertEqual(table.maximizers(second), (1,))
        self.assertEqual(table.pair_count, 3)

    def test_continuous_policy_stream_and_isolated_scenarios(self) -> None:
        global_state = random.getstate()
        cfg = SimulationConfig(random_seed=100)
        offers = ArrivalModel().generate(cfg)
        first = ChargingStationEnv(cfg, offers, generate_prices(cfg))
        other = replace(cfg, random_seed=101)
        second = ChargingStationEnv(
            other, ArrivalModel().generate(other), generate_prices(other),
        )
        table = SparseQTable(TabularEncoder(first.public_info))
        learner = SARSA(table, learning_rate=0.2,
                        discount_factor=cfg.discount_factor)
        behavior = EpsilonGreedyPolicy(table, epsilon=1, seed=7)
        rng = random.Random(7)
        for env in (first, second):
            day, samples = run_day(env, learner, behavior)
            for row in day.intervals:
                legal = table.encoder.feasible_ids(row.before)
                if len(legal) > 1:
                    rng.random()
                    self.assertEqual(row.action_index, rng.choice(legal))
                else:
                    self.assertEqual(row.action_index, legal[0])
            self.assertEqual(samples[0][0], day.intervals[1].action_index)
            self.assertIsNone(samples[-1][0])
        self.assertEqual(ArrivalModel().generate(cfg), offers)
        self.assertEqual(global_state, random.getstate())

    def test_frozen_day_replay_and_physical_accounting(self) -> None:
        cfg = SimulationConfig(random_seed=101)
        env = ChargingStationEnv(
            cfg, ArrivalModel().generate(cfg), generate_prices(cfg),
        )
        table = SparseQTable(TabularEncoder(env.public_info))
        learner = SARSA(table, learning_rate=0.2,
                        discount_factor=cfg.discount_factor)
        behavior = EpsilonGreedyPolicy(table, epsilon=0.3, seed=7)
        day, samples = run_day(env, learner, behavior)
        self.assertEqual(len(samples), 96)
        self.assertTrue(any(u.previous_value != u.new_value
                            for _, u in samples))
        self.assertTrue(all(checks(day).values()))
        counts = table.state_count, table.pair_count
        frozen = EpsilonGreedyPolicy(table, epsilon=0, seed=23)
        with patch.object(table, "set", wraps=table.set) as write:
            evaluation = run_episode(env, frozen.select_action)
            frozen.reset()
            replay = run_episode(env, frozen.select_action)
            self.assertEqual(evaluation, replay)
            write.assert_not_called()
        self.assertEqual((table.state_count, table.pair_count), counts)
        self.assertTrue(all(checks(evaluation).values()))
