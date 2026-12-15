"""Tests for policy inputs, stable IDs and station lifecycle edge cases."""

import unittest
from dataclasses import FrozenInstanceError, fields, replace
from itertools import product

from ev_charging.config import SimulationConfig
from ev_charging.environment.station import ChargingStationEnv, StationMetrics
from ev_charging.environment.vehicle import Vehicle


def session(
    name: str, start: int = 0, end: int = 2, soc: float = 0.25,
) -> Vehicle:
    """Make a two-interval test offer with an adjustable initial SoC."""
    return Vehicle(
        vehicle_id=name, capacity_kwh=40, initial_soc=soc, target_soc=0.5,
        arrival_step=start, departure_step=end, max_power_kw=11,
        episode_intervals=2,
    )


TWO = replace(SimulationConfig.for_station(2), duration_hours=0.5)
PRICES = (0.3, 1.2)


class ActionIndexTests(unittest.TestCase):
    """Permanent IDs include actions that cannot be executed right now."""

    def test_all_index_round_trips(self) -> None:
        configs = [SimulationConfig.for_station(n) for n in (1, 2, 3, 6)]
        configs.append(replace(TWO, power_levels_kw=(0, 2, 4, 8)))
        for cfg in configs:
            prices = (0.3,) * cfg.intervals_per_episode
            env = ChargingStationEnv(cfg, (), prices)
            vectors = product(cfg.power_levels_kw, repeat=cfg.num_chargers)
            for i, action in enumerate(vectors):
                self.assertEqual(env.action_from_index(i), action)
                self.assertEqual(env.action_index(action), i)
                self.assertEqual(env.action_mask[i], i == 0)

    def test_index_tracks_slot_after_first_occupant_leaves(self) -> None:
        offers = (session("A", end=1), session("B"))
        env = ChargingStationEnv(TWO, offers, PRICES)
        self.assertEqual(env.action_index((11, 0)), 6)
        self.assertEqual(env.action_index((0, 11)), 2)
        env.step_index(6)
        self.assertEqual(env.action_from_index(6), (11, 0))
        self.assertFalse(env.action_mask[6])
        self.assertTrue(env.action_mask[2])
        with self.assertRaises(ValueError):
            env.step_index(6)
        self.assertEqual(env.step_index(2)[3].slots[1].vehicle_id, "B")

    def test_invalid_indices_and_masked_ids_are_atomic(self) -> None:
        offers = (session("A"), session("B", start=1), session("C", start=1))
        env = ChargingStationEnv(TWO, offers, PRICES)
        control = ChargingStationEnv(TWO, offers, PRICES)
        for bad in (-1, 9, 100, True, False, 0.0, 1.5, "0", None):
            with self.subTest(index=bad):
                with self.assertRaises(ValueError):
                    env.action_from_index(bad)
                with self.assertRaises(ValueError):
                    env.step_index(bad)
        with self.assertRaises(ValueError):
            env.step_index(2)
        self.assertEqual(env.step_index(3), control.step((5.5, 0)))
        before = env.observation, env.metrics, env.session_results
        with self.assertRaises(ValueError):
            env.step_index(8)
        self.assertEqual(before, (env.observation, env.metrics,
                                  env.session_results))
        self.assertEqual(env.step_index(4), control.step((5.5, 5.5)))
        self.assertEqual(env.metrics, control.metrics)
        self.assertEqual(env.session_results, control.session_results)

    def test_invalid_tuple_cannot_alias_valid_index(self) -> None:
        env = ChargingStationEnv(TWO, (), PRICES)
        for bad in ((False, 0), (0,), [0, 0], (-1, 0), (0, float("nan"))):
            with self.subTest(action=bad), self.assertRaises(ValueError):
                env.action_index(bad)

    def test_every_mask_entry_matches_execution(self) -> None:
        offers = (session("A"), session("B"))
        indexed = ChargingStationEnv(TWO, offers, PRICES)
        joint = ChargingStationEnv(TWO, offers, PRICES)
        for i, action in enumerate(indexed.action_space):
            indexed.reset()
            joint.reset()
            if indexed.action_mask[i]:
                self.assertEqual(indexed.step_index(i), joint.step(action))
                self.assertEqual(indexed.metrics, joint.metrics)
            else:
                with self.assertRaises(ValueError):
                    indexed.step_index(i)
                self.assertEqual(indexed.observation, joint.observation)
                self.assertEqual(indexed.metrics, joint.metrics)


class LifecycleTests(unittest.TestCase):
    """Exercise isolation, terminal semantics and boundary inputs."""

    def test_policy_inputs_hide_seeds_and_future_offers(self) -> None:
        prices = list(PRICES)
        a = ChargingStationEnv(TWO, [session("private", start=1)], prices)
        b = ChargingStationEnv(replace(TWO, random_seed=7), (), PRICES)
        prices[1] = 99
        self.assertEqual(a.public_info, b.public_info)
        self.assertEqual(a.observation, b.observation)
        self.assertEqual(a.public_info.prices_per_kwh, PRICES)
        self.assertEqual(a.public_info.action_space, a.action_space)
        self.assertEqual({f.name for f in fields(a.public_info)}, {
            "prices_per_kwh", "action_space", "step_hours",
            "charging_efficiency", "charger_power_limit_kw",
            "grid_capacity_kw", "shortage_penalty",
        })
        with self.assertRaises(FrozenInstanceError):
            a.public_info.step_hours = 99
        self.assertNotEqual(a.step_index(0)[0], b.step_index(0)[0])

    def test_independent_engines_inputs_and_successive_resets(self) -> None:
        vehicle = session("A")
        offers = [vehicle]
        first = ChargingStationEnv(TWO, offers, PRICES)
        second = ChargingStationEnv(TWO, offers, PRICES)
        vehicle.initial_soc = 0.5
        offers.clear()
        initial = second.observation
        totals = second.metrics
        reference = (first.step_index(6), first.step_index(3))
        final = first.metrics
        results = first.session_results
        self.assertEqual(initial, second.observation)
        self.assertEqual(totals, second.metrics)
        self.assertEqual(initial.slots[0].remaining_demand_kwh, 10)
        for _ in range(3):
            self.assertEqual(first.reset(), initial)
            self.assertEqual(first.session_results, ())
            self.assertEqual(first.metrics, totals)
            self.assertEqual((first.step_index(6), first.step_index(3)),
                             reference)
            self.assertEqual(first.metrics, final)
            self.assertEqual(first.session_results, results)
        self.assertEqual(second.step((11, 0)), reference[0])
        self.assertEqual(totals.battery_gain_kwh, 0)
        self.assertGreater(final.battery_gain_kwh, 0)

    def test_empty_day_idle_then_terminal(self) -> None:
        env = ChargingStationEnv(TWO, (), PRICES)
        for t in range(2):
            self.assertEqual(env.action_mask, (True,) + (False,) * 8)
            self.assertEqual(env.feasible_actions, ((0, 0),))
            obs, reward, done, _ = env.step_index(0)
            self.assertEqual(done, t == 1)
            self.assertEqual(reward, 0)
        self.assertEqual(obs.action_mask, (False,) * 9)
        self.assertEqual(obs.feasible_actions, ())
        self.assertIsNone(obs.price_per_kwh)
        with self.assertRaises(RuntimeError):
            env.step_index(0)
        self.assertEqual(env.metrics, StationMetrics())
        self.assertEqual(env.session_results, ())

    def test_at_and_above_target_do_not_discharge(self) -> None:
        offers = (session("A", soc=0.5), session("B", soc=0.75))
        env = ChargingStationEnv(TWO, offers, PRICES)
        obs, _, _, _ = env.step_index(0)
        self.assertEqual(tuple(v.current_soc for v in obs.slots), (0.5, 0.75))
        self.assertEqual(obs.feasible_actions, ((0, 0),))
        self.assertEqual(env.metrics.completed, 0)
        env.step_index(0)
        self.assertEqual(env.metrics.completed, 2)
        self.assertEqual(env.metrics.grid_energy_kwh, 0)
        self.assertEqual(env.metrics.admitted_requested_kwh, 0)

    def test_zero_prices_and_penalty_are_independent(self) -> None:
        for price, weight in ((0, 5), (1, 0), (0, 0)):
            cfg = replace(TWO, shortage_penalty=weight)
            env = ChargingStationEnv(cfg, [session("A")], [price] * 2)
            self.assertEqual(env.public_info.shortage_penalty, weight)
            env.step_index(6)
            _, reward, done, info = env.step_index(0)
            self.assertTrue(done)
            self.assertAlmostEqual(info.departure_shortage_kwh, 7.3875)
            self.assertAlmostEqual(reward, -weight * 7.3875)
            self.assertAlmostEqual(env.metrics.cumulative_reward,
                                   -price * 2.75 - weight * 7.3875)
