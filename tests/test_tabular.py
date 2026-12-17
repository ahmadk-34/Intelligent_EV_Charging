"""Hand calculations and public-interface checks for the one-point encoder."""

import unittest
from dataclasses import FrozenInstanceError, fields, replace
from math import inf, nan, nextafter

from ev_charging.agents.tabular import TabularEncoder, TabularState
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle


def station(
    demand: float | None = 5, steps: int = 2, power: float = 11,
    *, config: SimulationConfig = SimulationConfig(), price: float = 0.30,
) -> ChargingStationEnv:
    """Use a power-of-two capacity to preserve exact floating-point edges."""
    horizon = config.intervals_per_episode
    offers = [] if demand is None else [Vehicle(
        vehicle_id="A", capacity_kwh=128, initial_soc=0,
        target_soc=demand / 128, max_power_kw=power, arrival_step=0,
        departure_step=steps, episode_intervals=horizon,
    )]
    return ChargingStationEnv(config, offers, [price] * horizon)


def key(env: ChargingStationEnv) -> TabularState:
    """Read a live key with the proposed defaults."""
    result = TabularEncoder(env.public_info).encode(env.observation)
    assert result is not None
    return result


class PartitionTests(unittest.TestCase):
    """Verify edges, custom partitions and physical distinctions."""

    def test_all_energy_edges_and_overflow(self) -> None:
        for i, edge in enumerate((1.30625, 2.6125, 5.225, 10.45, 20.9, 41.8)):
            for value, expected in ((nextafter(edge, 0), i), (edge, i),
                                    (nextafter(edge, inf), i + 1)):
                with self.subTest(kwh=value):
                    self.assertEqual(key(station(value)).energy_bin, expected)
        self.assertEqual(key(station(100)).energy_bin, 6)
        self.assertEqual(key(station(1e-14)).energy_bin, 0)

    def test_deadline_edges(self) -> None:
        for steps in range(1, 97):
            expected = sum(steps > n for n in (1, 2, 4, 8, 16))
            self.assertEqual(key(station(1, steps)).remaining_bin, expected)

    def test_price_edges_and_time_blocks(self) -> None:
        prices = (0, 0.45, nextafter(0.45, inf), 0.9, nextafter(0.9, inf))
        cfg = SimulationConfig(duration_hours=1.25)
        env = ChargingStationEnv(cfg, [], prices)
        encoder = TabularEncoder(env.public_info, time_bin_steps=2)
        for t, band in enumerate((0, 0, 1, 1, 2)):
            expected = TabularState(t // 2, band, "empty", None, None, 0)
            self.assertEqual(encoder.encode(env.observation), expected)
            env.step_index(0)

    def test_custom_and_single_bin_partitions(self) -> None:
        env = station(5, 5, price=0.60)
        encoder = TabularEncoder(
            env.public_info, energy_edges_kwh=(2, 5), remaining_edges=(4,),
            price_edges=(0.8,),
        )
        self.assertEqual(encoder.encode(env.observation),
                         TabularState(0, 0, "can_wait", 1, 1, 2))
        coarse = replace(encoder, price_edges=(), energy_edges_kwh=(),
                         remaining_edges=())
        self.assertEqual(coarse.encode(env.observation),
                         TabularState(0, 0, "can_wait", 0, 0, 2))

    def test_worked_peak_tariff_examples(self) -> None:
        cfg = SimulationConfig()
        for steps, power, label, max_id in (
            (2, 11, "must_charge", 2), (2, 7, "infeasible", 1),
            (2, 4, "blocked", 0), (3, 11, "can_wait", 2),
        ):
            vehicle = Vehicle(
                vehicle_id="peak", capacity_kwh=40, initial_soc=0.375,
                target_soc=0.5, max_power_kw=power, arrival_step=68,
                departure_step=68 + steps, episode_intervals=96,
            )
            env = ChargingStationEnv(cfg, [vehicle], generate_prices(cfg))
            for _ in range(68):
                env.step_index(0)
            with self.subTest(steps=steps, power=power):
                self.assertEqual(key(env), TabularState(
                    68, 2, label, steps - 1, 2, max_id,
                ))

    def test_slack_boundaries_before_binning(self) -> None:
        for demand, expected in (
            (2.6125, "can_wait"), (nextafter(2.6125, inf), "must_charge"),
            (5.225, "must_charge"), (nextafter(5.225, inf), "infeasible"),
        ):
            env = station(demand)
            encoder = TabularEncoder(env.public_info, energy_edges_kwh=())
            self.assertEqual(encoder.encode(env.observation).urgency, expected)
            self.assertEqual(encoder.feasible_ids(env.observation), (0, 1, 2))

    def test_custom_efficiency_grid_and_interval(self) -> None:
        cfg = SimulationConfig(
            step_minutes=30, charging_efficiency=0.8, grid_capacity_kw=3,
            power_levels_kw=(0, 2, 4, 8),
        )
        # 2 kW * 0.5 h * 0.8 = 0.8 battery kWh per step.
        env = station(1.6, config=cfg)
        self.assertEqual(key(env).max_id, 1)
        self.assertEqual(key(env).urgency, "must_charge")
        self.assertEqual(key(station(1.61, config=cfg)).urgency, "infeasible")
        self.assertEqual(key(station(0.8, config=cfg)).urgency, "can_wait")

    def test_vacancy_and_completed_occupancy(self) -> None:
        env = station(1, 3)
        env.step_index(2)
        self.assertEqual(key(env), TabularState(1, 0, "satisfied", 1, None, 0))
        self.assertEqual(env.feasible_actions, ((0.0,),))
        env.step_index(0)
        self.assertEqual(key(env).remaining_bin, 0)
        env.step_index(0)
        self.assertEqual(key(env), TabularState(3, 0, "empty", None, None, 0))
        self.assertEqual(key(station(0)).urgency, "satisfied")

    def test_reward_alias_at_departure(self) -> None:
        a, b = station(0.5, 96), station(1, 96)
        for env in (a, b):
            for _ in range(95):
                env.step_index(0)
        self.assertEqual(key(a), TabularState(95, 0, "must_charge", 0, 0, 2))
        self.assertEqual(key(a), key(b))
        self.assertEqual(a.step_index(0)[1], -2.5)
        self.assertEqual(b.step_index(0)[1], -5)
        self.assertTrue(a.terminated and b.terminated)

    def test_parked_across_tariff_boundary(self) -> None:
        cfg = SimulationConfig()
        parked = Vehicle(
            vehicle_id="parked", capacity_kwh=40, initial_soc=0.9,
            target_soc=0.8, max_power_kw=11, arrival_step=23,
            departure_step=27, episode_intervals=96,
        )
        env = ChargingStationEnv(cfg, [parked], generate_prices(cfg))
        self.assertEqual(key(env), TabularState(0, 0, "empty", None, None, 0))
        for _ in range(24):
            env.step_index(0)
        expected = TabularState(24, 1, "satisfied", 2, None, 0)
        self.assertEqual(key(env), expected)
        self.assertEqual(env.feasible_actions, ((0,),))

    def test_transition_alias_with_same_idle_action(self) -> None:
        a, b = station(1, 3), station(1, 4)
        self.assertEqual(key(a), key(b))
        for env in (a, b):
            env.step_index(0)
        self.assertEqual((key(a).remaining_bin, key(b).remaining_bin), (1, 2))

    def test_hashable_deterministic_and_read_only(self) -> None:
        env = station()
        encoder = TabularEncoder(env.public_info)
        original = env.observation
        row = encoder.encode(original)
        self.assertEqual({row: "matched"}[key(env)], "matched")
        self.assertIs(env.observation, original)
        with self.assertRaises(FrozenInstanceError):
            row.max_id = 0
        env.step_index(1)
        self.assertEqual(encoder.encode(env.reset()), row)

    def test_hidden_inputs_do_not_enter_key_or_action_set(self) -> None:
        cfg = SimulationConfig()
        later = Vehicle(
            vehicle_id="hidden", capacity_kwh=40, initial_soc=0.1,
            target_soc=0.8, max_power_kw=11, arrival_step=4,
            departure_step=6, episode_intervals=96,
        )
        prices = generate_prices(cfg)
        a = ChargingStationEnv(cfg, [], prices)
        b = ChargingStationEnv(replace(cfg, random_seed=7), [later], prices)
        self.assertEqual(a.public_info, b.public_info)
        for _ in range(4):
            self.assertEqual(key(a), key(b))
            self.assertEqual(a.action_mask, b.action_mask)
            a.step_index(0)
            b.step_index(0)
        self.assertNotEqual(key(a), key(b))
        self.assertEqual({f.name for f in fields(TabularState)}, {
            "time_bin", "price_bin", "urgency", "remaining_bin",
            "energy_bin", "max_id",
        })


class ActionTests(unittest.TestCase):
    """Check permanent columns against actual station masks."""

    def test_permanent_ids_and_vehicle_limits(self) -> None:
        for rating, expected in (
            (0, (0,)), (5.49, (0,)), (5.5, (0, 1)), (7, (0, 1)),
            (11, (0, 1, 2)), (22, (0, 1, 2)),
        ):
            env = station(power=rating)
            encoder = TabularEncoder(env.public_info)
            self.assertEqual(encoder.feasible_ids(env.observation), expected)
            for i in expected:
                command = encoder.action(env.observation, i)
                self.assertEqual(command, env.action_from_index(i))
                column = encoder.action_id(env.observation, command)
                self.assertEqual(column, i)

    def test_custom_catalogue_and_zero_grid(self) -> None:
        cfg = SimulationConfig(power_levels_kw=(0, 1, 2, 3, 7))
        env = station(power=4, config=cfg)
        enc = TabularEncoder(env.public_info)
        self.assertEqual(enc.action_id(env.observation, (3,)), 3)
        for cfg in (replace(cfg, grid_capacity_kw=0),
                    replace(cfg, power_levels_kw=(0,))):
            env = station(config=cfg)
            self.assertEqual(key(env).urgency, "blocked")
            enc = TabularEncoder(env.public_info)
            self.assertEqual(enc.feasible_ids(env.observation), (0,))

    def test_mask_refresh_and_terminal(self) -> None:
        env = station(1, config=SimulationConfig(duration_hours=0.5))
        enc = TabularEncoder(env.public_info)
        self.assertEqual(enc.action(env.observation, 2), (11,))
        env.step_index(2)
        self.assertEqual(enc.feasible_ids(env.observation), (0,))
        with self.assertRaises(ValueError):
            enc.action(env.observation, 2)
        final, _, done, _ = env.step_index(0)
        self.assertTrue(done)
        self.assertIsNone(enc.encode(final))
        self.assertEqual(enc.feasible_ids(final), ())
        with self.assertRaises(ValueError):
            enc.action(final, 0)
        with self.assertRaises(ValueError):
            enc.action_id(final, (0,))
        for bad in (replace(final, price_per_kwh=0), replace(
            final, action_mask=(True, False, False), feasible_actions=((0,),),
        )):
            with self.assertRaises(ValueError):
                enc.encode(bad)

    def test_reject_masked_or_malformed_actions(self) -> None:
        env = station(power=7)
        obs = env.observation
        encoder = TabularEncoder(env.public_info)
        for index in (-1, 2, 3, True, False, 1.0, "1", None):
            with self.subTest(index=index), self.assertRaises(ValueError):
                encoder.action(obs, index)
        for cmd in ((11,), (4,), (), (0, 0), (False,), (nan,), [0], 0):
            with self.subTest(cmd=cmd), self.assertRaises(ValueError):
                encoder.action_id(obs, cmd)

    def test_entire_seed_42_day(self) -> None:
        cfg = SimulationConfig()
        offers = ArrivalModel().generate(cfg)
        env = ChargingStationEnv(cfg, offers, generate_prices(cfg))
        encoder = TabularEncoder(env.public_info)
        for step in range(96):
            obs = env.observation
            self.assertEqual(encoder.encode(obs).time_bin, step)
            ids = encoder.feasible_ids(obs)
            self.assertEqual(tuple(encoder.action(obs, j) for j in ids),
                             env.feasible_actions)
            for j, allowed in enumerate(env.action_mask):
                self.assertEqual(j in ids, allowed)
            env.step_index(ids[-1])
        self.assertIsNone(encoder.encode(env.observation))


class ValidationTests(unittest.TestCase):
    """Fail closed on inconsistent public records or invalid partitions."""

    def test_invalid_bin_settings(self) -> None:
        encoder = TabularEncoder(station().public_info)
        for settings in (
            {"time_bin_steps": 0}, {"time_bin_steps": True},
            {"time_bin_steps": 1.5}, {"price_edges": (0, 1)},
            {"energy_edges_kwh": (1, 1)}, {"energy_edges_kwh": (2, 1)},
            {"energy_edges_kwh": [1]}, {"price_edges": (inf,)},
            {"remaining_edges": (1.5,)}, {"remaining_edges": (False,)},
            {"energy_edges_kwh": (nan,)}, {"price_edges": (-1,)},
        ):
            with self.subTest(case=settings), self.assertRaises(ValueError):
                replace(encoder, **settings)

    def test_invalid_settings_and_multiple_points(self) -> None:
        info = station().public_info
        for change in (
            {"action_space": ()}, {"action_space": ((1,),)},
            {"action_space": ((0,), (5,), (5,))},
            {"action_space": ((0,), (12,))},
            {"prices_per_kwh": ()}, {"prices_per_kwh": (nan,)},
            {"step_hours": 0}, {"grid_capacity_kw": -1},
            {"charging_efficiency": 1.1}, {"shortage_penalty": -1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                TabularEncoder(replace(info, **change))
        two_points = station(config=SimulationConfig.for_station(2))
        with self.assertRaises(ValueError):
            TabularEncoder(two_points.public_info)

    def test_bad_clock_price_capacity_or_mask(self) -> None:
        env = station()
        encoder = TabularEncoder(env.public_info)
        for change in (
            {"step": True}, {"step": -1}, {"step": 97}, {"slots": ()},
            {"price_per_kwh": None}, {"price_per_kwh": 1.2},
            {"grid_capacity_kw": 0}, {"action_mask": (True,)},
            {"action_mask": (1, 1, 1)}, {"feasible_actions": ()},
            {"action_mask": (False,) * 3, "feasible_actions": ()},
            {"action_mask": (True, False, False),
             "feasible_actions": ((0,),)},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                encoder.encode(replace(env.observation, **change))
        vacant = station(None).observation
        with self.assertRaises(ValueError):
            encoder.action(replace(env.observation, slots=vacant.slots), 1)

    def test_invalid_vehicle_state(self) -> None:
        obs = station().observation
        encoder = TabularEncoder(station().public_info)
        for change in (
            {"remaining_steps": 0}, {"remaining_steps": 97},
            {"remaining_steps": True}, {"remaining_demand_kwh": -1},
            {"remaining_demand_kwh": nan}, {"remaining_demand_kwh": 129},
            {"power_limit_kw": -1}, {"power_limit_kw": 12},
            {"current_soc": 2}, {"target_soc": nan}, {"capacity_kwh": 0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                vehicle = replace(obs.slots[0], **change)
                encoder.encode(replace(obs, slots=(vehicle,)))
