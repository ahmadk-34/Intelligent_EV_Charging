"""Deterministic checks for sparse storage and masked policy decisions."""

import random
import unittest
from dataclasses import replace
from math import inf, nan, nextafter
from unittest.mock import patch

from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.recording import checks, run_episode


INVALID_NUMBERS = (True, False, None, "1", 1j, nan, inf, -inf, 10**400)


def station(
    power: float = 11, *, config: SimulationConfig = SimulationConfig(),
) -> ChargingStationEnv:
    """Supply a 0.95 kWh request that can finish in one legal charge."""
    horizon = config.intervals_per_episode
    offer = Vehicle(
        vehicle_id="A", capacity_kwh=64, initial_soc=0,
        target_soc=0.95 / 64, max_power_kw=power, arrival_step=0,
        departure_step=min(2, horizon), episode_intervals=horizon,
    )
    return ChargingStationEnv(config, [offer], [0.30] * horizon)


class SparseTableTests(unittest.TestCase):
    """Check raw columns, sparse counts and masked views separately."""

    def setUp(self) -> None:
        self.env = station()
        self.obs = self.env.observation
        self.encoder = TabularEncoder(self.env.public_info)
        self.state = self.encoder.encode(self.obs)
        assert self.state is not None
        self.table = SparseQTable(self.encoder)

    def test_unseen_reads_never_insert(self) -> None:
        self.assertEqual(self.table.get(self.state, 1), 0.0)
        self.assertEqual(self.table.feasible_values(self.obs),
                         {0: 0.0, 1: 0.0, 2: 0.0})
        self.assertEqual(self.table.max_value(self.obs), 0.0)
        self.assertEqual(self.table.maximizers(self.obs), (0, 1, 2))
        self.assertEqual(self.table.state_count, 0)
        self.assertEqual(self.table.pair_count, 0)

    def test_overwrite_and_separate_rows(self) -> None:
        table = SparseQTable(self.encoder, initial_value=-7)
        table.set(self.state, 1, -4)
        table.set(replace(self.state), 1, -2.5)
        self.assertEqual(table.get(self.state, 1), -2.5)
        self.assertEqual(table.get(self.state, 0), -7)
        self.assertEqual((table.state_count, table.pair_count), (1, 1))
        table.set(self.state, 0, -7)
        following, *_ = self.env.step_index(0)
        second = self.encoder.encode(following)
        assert second is not None
        self.assertEqual(table.get(second, 1), -7)
        table.set(second, 1, 9)
        self.assertEqual(table.get(self.state, 1), -2.5)
        self.assertEqual((table.state_count, table.pair_count), (2, 3))

    def test_detached_values_and_unseen_optimism(self) -> None:
        self.table.set(self.state, 0, -2)
        view = self.table.feasible_values(self.obs)
        view[0] = 123
        view.clear()
        self.assertEqual(self.table.get(self.state, 0), -2)
        self.assertEqual(self.table.maximizers(self.obs), (1, 2))
        self.assertEqual(self.table.pair_count, 1)

    def test_negative_maxima_and_one_ulp_difference(self) -> None:
        for index, value in enumerate((-4, -1, -1)):
            self.table.set(self.state, index, value)
        self.assertEqual(self.table.max_value(self.obs), -1)
        self.assertEqual(self.table.maximizers(self.obs), (1, 2))
        self.table.set(self.state, 2, nextafter(-1, -inf))
        self.assertEqual(self.table.maximizers(self.obs), (1,))

    def test_custom_catalogue_and_bins(self) -> None:
        cfg = SimulationConfig(power_levels_kw=(0, 2, 4, 6, 8, 10))
        env = station(7, config=cfg)
        encoder = TabularEncoder(env.public_info, energy_edges_kwh=())
        table = SparseQTable(encoder, initial_value=-3)
        state = encoder.encode(env.observation)
        assert state is not None
        table.set(state, 3, 5)
        table.set(state, 5, 100)
        self.assertEqual(table.maximizers(env.observation), (3,))
        self.assertEqual(encoder.action(env.observation, 3), (6,))
        with self.assertRaises(ValueError):
            table.get(state, 6)

    def test_invalid_ids_and_terminal_keys(self) -> None:
        for index in (True, False, 1.0, -1, 3, "1", None):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.table.get(self.state, index)
                with self.assertRaises(ValueError):
                    self.table.set(self.state, index, 1)
        for state in (None, self.obs, ()):
            with self.assertRaises(ValueError):
                self.table.get(state, 0)
            with self.assertRaises(ValueError):
                self.table.set(state, 0, 1)
        self.assertEqual(self.table.state_count, 0)

    def test_invalid_values_are_atomic(self) -> None:
        with self.assertRaises(ValueError):
            SparseQTable(None)
        for number in INVALID_NUMBERS:
            with self.subTest(value=number):
                with self.assertRaises(ValueError):
                    SparseQTable(self.encoder, initial_value=number)
                with self.assertRaises(ValueError):
                    self.table.set(self.state, 1, number)
        self.assertEqual(self.table.state_count, 0)
        self.table.set(self.state, 1, 6)
        with self.assertRaises(ValueError):
            self.table.set(self.state, 1, nan)
        self.assertEqual(self.table.get(self.state, 1), 6)


class PolicyTests(unittest.TestCase):
    """Check exact candidate sets, branch boundaries and replay."""

    def setUp(self) -> None:
        env = station()
        self.obs = env.observation
        self.info = env.public_info
        self.table = SparseQTable(TabularEncoder(self.info))
        state = self.table.encoder.encode(self.obs)
        assert state is not None
        for index, value in enumerate((-4, -1, -1)):
            self.table.set(state, index, value)

    def test_invalid_policy_inputs(self) -> None:
        for epsilon in (*INVALID_NUMBERS, -1e-12, nextafter(1, inf)):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                EpsilonGreedyPolicy(self.table, epsilon=epsilon, seed=7)
        for seed in (True, 1.0, "7", None):
            with self.assertRaises(ValueError):
                EpsilonGreedyPolicy(self.table, epsilon=0, seed=seed)
        with self.assertRaises(ValueError):
            EpsilonGreedyPolicy(None, epsilon=0, seed=7)

    def test_exact_uniform_choice_domains(self) -> None:
        # Probe the branch threshold and the sequence given to Random.choice.
        for epsilon, draw, candidates in (
            (0, 0, (1, 2)),
            (1, nextafter(1, 0), (0, 1, 2)),
            (0.3, nextafter(0.3, 0), (0, 1, 2)),
            (0.3, 0.3, (1, 2)),
            (0.3, 0.9, (1, 2)),
        ):
            with self.subTest(epsilon=epsilon, draw=draw), patch(
                "ev_charging.agents.action_values.Random", autospec=True,
            ) as generator:
                rng = generator.return_value
                rng.random.return_value = draw
                rng.choice.return_value = candidates[-1]
                policy = EpsilonGreedyPolicy(
                    self.table, epsilon=epsilon, seed=7,
                )
                generator.assert_called_once_with(7)
                selected = policy.select_action(self.obs, self.info)
                rng.choice.assert_called_once_with(candidates)
                self.assertEqual(selected, candidates[-1])

    def test_seeded_replay_and_global_stream_isolation(self) -> None:
        original = random.getstate()
        for epsilon in (0, 0.3, 1):
            policy = EpsilonGreedyPolicy(self.table, epsilon=epsilon, seed=7)
            other = EpsilonGreedyPolicy(self.table, epsilon=epsilon, seed=7)
            first = [policy.select_action(self.obs, self.info)
                     for _ in range(48)]
            self.assertEqual(first, [other.select_action(self.obs, self.info)
                                     for _ in first])
            self.assertEqual(set(first), {1, 2} if epsilon == 0 else {0, 1, 2})
            policy.reset()
            self.assertEqual(first, [policy.select_action(self.obs, self.info)
                                     for _ in first])
        self.assertEqual(random.getstate(), original)
        self.assertEqual(self.table.feasible_values(self.obs),
                         {0: -4, 1: -1, 2: -1})
        self.assertEqual(self.table.pair_count, 3)

    def test_masked_high_value_never_competes(self) -> None:
        obs = station(7).observation
        state = self.table.encoder.encode(obs)
        assert state is not None
        for index, value in enumerate((-4, -1, 1e100)):
            self.table.set(state, index, value)
        self.assertEqual(self.table.get(state, 2), 1e100)
        self.assertEqual(self.table.feasible_values(obs), {0: -4, 1: -1})
        self.assertEqual(self.table.max_value(obs), -1)
        self.assertEqual(self.table.maximizers(obs), (1,))
        for epsilon in (0, 0.2, 1):
            policy = EpsilonGreedyPolicy(self.table, epsilon=epsilon, seed=7)
            choices = {policy.select_action(obs, self.info) for _ in range(64)}
            self.assertEqual(choices, {1} if epsilon == 0 else {0, 1})

    def test_idle_only_does_not_advance_stream(self) -> None:
        blocked = station(4).observation
        for epsilon in (0, 0.3, 1):
            policy = EpsilonGreedyPolicy(self.table, epsilon=epsilon, seed=7)
            fresh = EpsilonGreedyPolicy(self.table, epsilon=epsilon, seed=7)
            self.assertEqual(policy.select_action(blocked, self.info), 0)
            for _ in range(12):
                self.assertEqual(policy.select_action(self.obs, self.info),
                                 fresh.select_action(self.obs, self.info))
        self.assertEqual(self.table.state_count, 1)

    def test_public_settings_and_bad_masks(self) -> None:
        policy = EpsilonGreedyPolicy(self.table, epsilon=1, seed=7)
        incompatible = replace(self.info, shortage_penalty=1)
        with self.assertRaises(ValueError):
            policy.select_action(self.obs, incompatible)
        for obs in (
            replace(self.obs, action_mask=(True, False, False)),
            replace(self.obs, action_mask=(False,) * 3, feasible_actions=()),
            replace(self.obs, action_mask=(True, True, False),
                    feasible_actions=self.info.action_space[:2]),
        ):
            for read in (self.table.feasible_values, self.table.max_value,
                         self.table.maximizers):
                with self.assertRaises(ValueError):
                    read(obs)
            with self.assertRaises(ValueError):
                policy.select_action(obs, self.info)


class IntegrationTests(unittest.TestCase):
    """Exercise real station boundaries with the public policy protocol."""

    def test_policy_stream_is_independent_of_scenario_seed(self) -> None:
        first = station()
        second = station(config=SimulationConfig(random_seed=101))
        table = SparseQTable(TabularEncoder(first.public_info))
        for seed in (7, 23):
            policy = EpsilonGreedyPolicy(table, epsilon=0.3, seed=seed)
            reference = random.Random(seed)
            for env in (first, second) * 10:
                # A new row ties on every ID in both branches.
                reference.random()
                expected = reference.choice((0, 1, 2))
                selected = policy.select_action(env.observation,
                                                env.public_info)
                self.assertEqual(selected, expected)
        self.assertEqual(table.pair_count, 0)

    def test_final_interval_values_and_terminal_rejection(self) -> None:
        cfg = SimulationConfig(duration_hours=0.25)
        env = station(7, config=cfg)
        table = SparseQTable(TabularEncoder(env.public_info))
        state = table.encoder.encode(env.observation)
        assert state is not None
        self.assertEqual((state.urgency, state.max_id), ("must_charge", 1))
        for index, expected in enumerate((-4.75, -0.30)):
            env.reset()
            terminal, reward, done, _ = env.step_index(index)
            self.assertTrue(done)
            self.assertAlmostEqual(reward, expected)
            table.set(state, index, expected)
        self.assertIsNone(table.encoder.encode(terminal))
        for read in (table.feasible_values, table.max_value, table.maximizers):
            with self.assertRaises(ValueError):
                read(terminal)
        for epsilon in (0, 0.2, 1):
            policy = EpsilonGreedyPolicy(table, epsilon=epsilon, seed=7)
            with self.assertRaises(ValueError):
                policy.select_action(terminal, env.public_info)
        self.assertEqual((table.state_count, table.pair_count), (1, 2))

    def test_refresh_after_completion_and_departure(self) -> None:
        env = station()
        table = SparseQTable(TabularEncoder(env.public_info))
        policy = EpsilonGreedyPolicy(table, epsilon=0, seed=7)
        for label, expected in (("can_wait", 2), ("satisfied", 0),
                                ("empty", 0)):
            obs = env.observation
            state = table.encoder.encode(obs)
            assert state is not None
            self.assertEqual(state.urgency, label)
            table.set(state, 2, 10)
            selected = policy.select_action(obs, env.public_info)
            self.assertEqual(selected, expected)
            env.step_index(selected)

    def test_record_and_replay_development_day(self) -> None:
        config = SimulationConfig.for_station(1)
        offers = ArrivalModel().generate(config)
        env = ChargingStationEnv(config, offers, generate_prices(config))
        table = SparseQTable(TabularEncoder(env.public_info))
        policy = EpsilonGreedyPolicy(table, epsilon=0.3, seed=7)
        day = run_episode(env, policy.select_action)
        self.assertEqual(len(day.intervals), 96)
        self.assertTrue(any(i.action_index > 0 for i in day.intervals))
        for interval in day.intervals:
            self.assertTrue(interval.before.action_mask[interval.action_index])
        for name, passed in checks(day).items():
            self.assertTrue(passed, name)
        policy.reset()
        self.assertEqual(day, run_episode(env, policy.select_action))
        self.assertEqual(offers, ArrivalModel().generate(config))
        self.assertEqual((table.state_count, table.pair_count), (0, 0))
