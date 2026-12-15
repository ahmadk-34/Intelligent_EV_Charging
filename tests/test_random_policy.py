"""Deterministic scheduling contract, sampling and replay checks."""

import random
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from ev_charging.config import SimulationConfig
from ev_charging.demonstrate import VerificationInputs
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.policies import RandomPolicy, SchedulingPolicy
from ev_charging.recording import checks, run_episode
from test_station import offer, station
from test_station_days import CASES


class RandomPolicyTests(unittest.TestCase):
    """Use controlled masks and exact streams instead of sample thresholds."""

    def setUp(self) -> None:
        """Start with both 11 kW points eligible behind an 11 kW cap."""
        self.env = station(2, offer("a"), offer("b"))
        self.state = self.env.observation
        self.public = self.env.public_info

    def sequence(self, policy: SchedulingPolicy) -> list[int]:
        """Query the same live boundary repeatedly through the contract."""
        return [policy.select_action(self.state, self.public)
                for _ in range(8)]

    def test_seeded_contract_and_reset(self) -> None:
        policy: SchedulingPolicy = RandomPolicy(seed=7)
        expected = [2, 1, 3, 6, 0, 0, 4, 0]
        self.assertEqual(self.sequence(policy), expected)
        policy.reset()
        self.assertEqual(self.sequence(policy), expected)
        self.assertEqual(self.sequence(RandomPolicy(8)),
                         [1, 2, 3, 1, 1, 6, 0, 0])

    def test_instances_do_not_share_random_state(self) -> None:
        first = RandomPolicy(7)
        second = RandomPolicy(7)
        initial = self.sequence(first)
        self.assertEqual(self.sequence(second), initial)
        first.reset()
        control = RandomPolicy(7)
        self.sequence(control)
        self.assertEqual(self.sequence(second), self.sequence(control))

    def test_no_global_random_or_input_mutation(self) -> None:
        before = deepcopy((self.state, self.public))
        global_state = random.getstate()
        policy = RandomPolicy(7)
        self.sequence(policy)
        policy.reset()
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual((self.state, self.public), before)

    def test_requires_integer_seed(self) -> None:
        for seed in (None, True, 7.0, "7"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                RandomPolicy(seed)

    def test_reference_support_and_permanent_ids(self) -> None:
        for n, count in ((1, 3), (2, 6), (3, 17), (6, 435)):
            with self.subTest(chargers=n):
                env = station(n, *(offer(str(i)) for i in range(n)))
                ids = [i for i, a in enumerate(env.action_space)
                       if sum(a) <= env.config.grid_capacity_kw]
                self.assertEqual(len(env.action_space), 3 ** n)
                self.assertEqual(len(ids), count)
                if n == 2:
                    self.assertEqual(ids, [0, 1, 2, 3, 4, 6])
                with patch.object(random.Random, "choice",
                                  return_value=ids[-1]) as choice:
                    index = RandomPolicy(7).select_action(
                        env.observation, env.public_info
                    )
                choice.assert_called_once_with(ids)
                self.assertEqual(index, ids[-1])
                self.assertTrue(env.action_mask[index])

    def test_empty_and_satisfied_stations_draw_idle(self) -> None:
        for env in (station(2), station(2, offer("full", demand=0))):
            self.assertEqual(env.action_mask, (True,) + (False,) * 8)
            with patch.object(random.Random, "choice", return_value=0) as draw:
                index = RandomPolicy(7).select_action(
                    env.observation, env.public_info
                )
            draw.assert_called_once_with([0])
            self.assertEqual(index, 0)

    def test_terminal_rejected_without_a_draw(self) -> None:
        self.env.step_index(0)
        terminal, _, done, _ = self.env.step_index(0)
        self.assertTrue(done)
        self.assertFalse(any(terminal.action_mask))
        policy = RandomPolicy(7)
        with self.assertRaises(RuntimeError):
            policy.select_action(terminal, self.public)
        with self.assertRaises(ValueError):
            policy.select_action(replace(terminal, price_per_kwh=0),
                                 self.public)
        self.assertEqual(self.sequence(policy), self.sequence(RandomPolicy(7)))

    def test_bad_snapshots_rejected_before_sampling(self) -> None:
        mask = self.state.action_mask
        policy = RandomPolicy(7)
        for state in (
            replace(self.state, step=-1),
            replace(self.state, step=3),
            replace(self.state, price_per_kwh=None),
            replace(self.state, grid_capacity_kw=0),
            replace(self.state, action_mask=mask[:-1]),
            replace(self.state, action_mask=(1,) + mask[1:]),
            replace(self.state, action_mask=(False,) * 9, feasible_actions=()),
            replace(self.state, action_mask=(False,) + mask[1:]),
            replace(self.state,
                    feasible_actions=self.state.feasible_actions[::-1]),
        ):
            with self.subTest(state=state), self.assertRaises(ValueError):
                policy.select_action(state, self.public)
        self.assertEqual(self.sequence(policy), self.sequence(RandomPolicy(7)))

    def test_no_price_or_vehicle_preference(self) -> None:
        env = ChargingStationEnv(
            self.env.config, [offer("x", 1, end=2), offer("y", 20)],
            (0.01, 9.0),
        )
        policy = RandomPolicy(7)
        self.assertEqual(self.sequence(RandomPolicy(7)), [
            policy.select_action(env.observation, env.public_info)
            for _ in range(8)
        ])

    def test_unseen_future_does_not_change_first_decision(self) -> None:
        other = ChargingStationEnv(
            replace(self.env.config, random_seed=99),
            (offer("a"), offer("b"), offer("future", start=1, end=2)),
            self.public.prices_per_kwh,
        )
        first, second = [
            run_episode(env, RandomPolicy(7).select_action)
            for env in (self.env, other)
        ]
        self.assertEqual(self.public, other.public_info)
        self.assertEqual(first.intervals[0].before, second.intervals[0].before)
        self.assertEqual(first.intervals[0].action_index,
                         second.intervals[0].action_index)
        self.assertNotEqual(first.intervals[1].before,
                            second.intervals[1].before)

    def test_recorder_and_phase_two_selection_order(self) -> None:
        for size, multiplier in CASES:
            with self.subTest(size=size, multiplier=multiplier):
                config = SimulationConfig.for_station(size)
                model = ArrivalModel(demand_multiplier=multiplier)
                env = ChargingStationEnv(config, model.generate(config),
                                         generate_prices(config))
                policy = RandomPolicy(7)
                day = run_episode(env, policy.select_action)
                self.assertTrue(all(checks(day).values()))
                self.assertEqual(len(day.intervals), 96)
                reference = random.Random(7)
                for row in day.intervals:
                    ids = [i for i, ok in enumerate(row.before.action_mask)
                           if ok]
                    self.assertTrue(row.before.action_mask[row.action_index])
                    self.assertEqual(row.action_index, reference.choice(ids))
                    self.assertEqual(row.action_kw,
                                     env.action_space[row.action_index])
                policy.reset()
                self.assertEqual(day, run_episode(env, policy.select_action))
                self.assertEqual(day, run_episode(env, VerificationInputs(7)))
