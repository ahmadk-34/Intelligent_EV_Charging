"""Numerical, atomicity and public station checks for masked Q-learning."""

import unittest
from dataclasses import replace
from math import inf, nan, nextafter
from unittest.mock import patch

from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.q_learning import QLearning, QUpdate
from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.config import SimulationConfig
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.vehicle import Vehicle
from ev_charging.recording import checks, run_episode


def station(
    *, discount: float = 1, demand: float = 2.6125, power: float = 7,
) -> ChargingStationEnv:
    """Two successive drivers with different limits and one interval each."""
    config = SimulationConfig(duration_hours=0.5, discount_factor=discount)
    offers = [
        Vehicle(
            vehicle_id=name, capacity_kwh=64, initial_soc=0,
            target_soc=energy / 64, max_power_kw=limit,
            arrival_step=t, departure_step=t + 1, episode_intervals=2,
        )
        for t, name, energy, limit in (
            (0, "A", demand, 11), (1, "B", 0.95, power),
        )
    ]
    return ChargingStationEnv(config, offers, (0.60, 0.30))


class UpdateTests(unittest.TestCase):
    """Use real station steps for cases A through D and boundary checks."""

    def setUp(self) -> None:
        env = station()
        self.encoder = TabularEncoder(env.public_info)
        self.table = SparseQTable(self.encoder)
        self.learner = QLearning(
            self.table, learning_rate=0.2,
            discount_factor=env.config.discount_factor,
        )
        self.before = env.observation
        self.after, self.reward, _, _ = env.step_index(2)
        self.end, self.final_reward, _, _ = env.step_index(1)
        self.first = self.encoder.encode(self.before)
        self.second = self.encoder.encode(self.after)
        assert self.first is not None and self.second is not None

    def assert_update(self, actual: QUpdate, expected: QUpdate) -> None:
        """Check each component against independently calculated CU values."""
        self.assertAlmostEqual(actual.previous_value, expected.previous_value)
        self.assertAlmostEqual(actual.target, expected.target)
        self.assertAlmostEqual(actual.td_error, expected.td_error)
        self.assertAlmostEqual(actual.new_value, expected.new_value)

    def test_case_a_nonterminal(self) -> None:
        self.table.set(self.first, 2, -4)
        self.table.set(self.second, 0, -3)
        self.table.set(self.second, 1, -1.5)
        result = self.learner.update(
            self.before, 2, self.reward, self.after, False,
        )
        self.assert_update(result, QUpdate(-4, -3.15, 0.85, -3.83))
        self.assertEqual(self.table.get(self.first, 2), result.new_value)
        self.assertEqual(self.table.get(self.second, 1), -1.5)

    def test_case_b_terminal_never_calls_maximum(self) -> None:
        self.table.set(self.second, 1, -1)
        with patch.object(self.table, "max_value") as maximum:
            result = self.learner.update(
                self.after, 1, self.final_reward, self.end, True,
            )
            maximum.assert_not_called()
        self.assert_update(result, QUpdate(-1, -0.30, 0.70, -0.86))
        self.assertAlmostEqual(self.table.get(self.second, 1), -0.86)
        self.assertEqual(self.table.state_count, 1)
        self.assertEqual(self.table.pair_count, 1)

    def test_case_c_mask_changes_on_new_admission(self) -> None:
        self.assertTrue(self.before.action_mask[2])
        self.assertFalse(self.after.action_mask[2])
        self.table.set(self.first, 2, -4)
        for index, value in enumerate((-3, -1.5, 1e100)):
            self.table.set(self.second, index, value)
        result = self.learner.update(
            self.before, 2, self.reward, self.after, False,
        )
        self.assert_update(result, QUpdate(-4, -3.15, 0.85, -3.83))
        self.assertEqual(self.table.get(self.second, 2), 1e100)

    def test_case_d_unseen_legal_zero_without_allocation(self) -> None:
        self.table.set(self.first, 2, -4)
        self.table.set(self.second, 0, -3)
        result = self.learner.update(
            self.before, 2, self.reward, self.after, False,
        )
        self.assert_update(result, QUpdate(-4, -1.65, 2.35, -3.53))
        self.assertEqual(self.table.pair_count, 2)

    def test_unseen_successor_and_repeated_negative_errors(self) -> None:
        transition = self.before, 2, self.reward, self.after, False
        first = self.learner.update(*transition)
        second = self.learner.update(*transition)
        self.assert_update(first, QUpdate(0, -1.65, -1.65, -0.33))
        self.assert_update(second, QUpdate(-0.33, -1.65, -1.32, -0.594))
        self.assertEqual(self.table.state_count, 1)
        self.assertEqual(self.table.pair_count, 1)

    def test_zero_discount_and_unit_rate(self) -> None:
        env = station(discount=0)
        learner = QLearning(self.table, learning_rate=1,
                            discount_factor=env.config.discount_factor)
        self.table.set(self.first, 2, -1e100)
        self.table.set(self.second, 1, 50)
        before = env.observation
        after, reward, done, _ = env.step_index(2)
        result = learner.update(before, 2, reward, after, done)
        self.assertEqual(result.target, reward)
        self.assertEqual(result.new_value, reward)
        self.assertEqual(self.table.get(self.first, 2), reward)

    def test_intermediate_discount(self) -> None:
        self.table.set(self.second, 0, -2)
        self.table.set(self.second, 1, -4)
        learner = replace(self.learner, discount_factor=0.5)
        result = learner.update(self.before, 2, self.reward, self.after, False)
        self.assert_update(result, QUpdate(0, -2.65, -2.65, -0.53))

    def test_departure_penalties_counted_once(self) -> None:
        env = station(demand=3)
        before = env.observation
        after, reward, done, _ = env.step_index(0)
        live = self.learner.update(before, 0, reward, after, done)
        self.assert_update(live, QUpdate(0, -15, -15, -3))
        end, reward, done, _ = env.step_index(0)
        final = self.learner.update(after, 0, reward, end, done)
        self.assert_update(final, QUpdate(0, -4.75, -4.75, -0.95))

    def test_coincident_keys_read_old_value_before_write(self) -> None:
        cfg = SimulationConfig(duration_hours=0.5, discount_factor=0.5)
        env = ChargingStationEnv(cfg, [], (0.3, 0.3))
        encoder = TabularEncoder(env.public_info, time_bin_steps=2)
        table = SparseQTable(encoder)
        learner = QLearning(table, learning_rate=0.2,
                            discount_factor=cfg.discount_factor)
        before = env.observation
        after, reward, done, _ = env.step_index(0)
        state = encoder.encode(before)
        self.assertIsInstance(state, TabularState)
        self.assertEqual(state, encoder.encode(after))
        table.set(state, 0, -4)
        result = learner.update(before, 0, reward, after, done)
        self.assert_update(result, QUpdate(-4, -2, 2, -3.6))
        self.assertEqual(table.pair_count, 1)

    def test_reject_invalid_configuration(self) -> None:
        invalid = (True, None, "1", -1, nan, inf, -inf, nextafter(1, inf),
                   10**400)
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    replace(self.learner, learning_rate=value)
                with self.assertRaises(ValueError):
                    replace(self.learner, discount_factor=value)
        with self.assertRaises(ValueError):
            replace(self.learner, learning_rate=0)
        with self.assertRaises(ValueError):
            replace(self.learner, table=None)

    def test_illegal_current_actions_cannot_allocate(self) -> None:
        for index in (2, -1, 3, True, False, 1.0, None, "1"):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.learner.update(self.after, index, -1, self.end, True)
        self.assertEqual(self.table.pair_count, 0)
        self.assertEqual(self.table.state_count, 0)

    def test_malformed_boundaries_cannot_overwrite(self) -> None:
        self.table.set(self.first, 0, -8)
        bad_mask = replace(self.after, action_mask=(True, True, True))
        bad_end = replace(self.end, price_per_kwh=0)
        bad_price = replace(self.before, price_per_kwh=nan)
        for before, after, flag in (
            (self.before, self.before, False),
            (self.after, self.before, False),
            (self.before, self.end, True),
            (self.before, self.after, True),
            (self.after, self.end, False),
            (self.end, self.end, True),
            (self.before, self.after, 0),
            (self.after, self.end, 1),
            (None, self.after, False),
            (self.before, None, False),
            (self.before, bad_mask, False),
            (bad_mask, self.end, True),
            (bad_price, self.after, False),
            (self.after, bad_end, True),
        ):
            with self.subTest(before=before, after=after, flag=flag):
                with self.assertRaises(ValueError):
                    self.learner.update(before, 0, -2, after, flag)
                self.assertEqual(self.table.get(self.first, 0), -8)
                self.assertEqual(self.table.pair_count, 1)

    def test_nonfinite_rewards_and_arithmetic_overflow(self) -> None:
        for reward in (True, None, "1", nan, inf, -inf, 10**400):
            with self.subTest(reward=reward), self.assertRaises(ValueError):
                self.learner.update(self.before, 2, reward, self.after, False)
        self.assertEqual(self.table.state_count, 0)
        self.table.set(self.second, 1, 1e308)
        with self.assertRaises(ValueError):
            self.learner.update(self.before, 2, 1e308, self.after, False)
        self.assertEqual(self.table.state_count, 1)
        self.table.set(self.first, 2, -1e308)
        with self.assertRaises(ValueError):
            self.learner.update(self.before, 2, 0, self.after, False)
        self.assertEqual(self.table.get(self.first, 2), -1e308)

    def test_frozen_greedy_evaluation_and_replay(self) -> None:
        self.learner.update(self.before, 2, self.reward, self.after, False)
        frozen = self.table.feasible_values(self.before)
        first = EpsilonGreedyPolicy(self.table, epsilon=0, seed=23)
        other = EpsilonGreedyPolicy(self.table, epsilon=0, seed=23)
        with patch.object(self.table, "set") as write:
            day = run_episode(station(), first.select_action)
            self.assertEqual(day, run_episode(station(), other.select_action))
            write.assert_not_called()
        self.assertTrue(all(checks(day).values()))
        self.assertNotEqual(day.intervals[0].action_index, 2)
        self.assertEqual(self.table.feasible_values(self.before), frozen)
        self.assertEqual(self.table.pair_count, 1)
