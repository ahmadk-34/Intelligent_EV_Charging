"""Deterministic station checks in kW, kWh, hours and cost units (CU)."""

import math
import unittest
from dataclasses import FrozenInstanceError, replace

from ev_charging.config import SimulationConfig
from ev_charging.environment.single_charger import (
    EpisodeMetrics,
    SingleChargerEnv,
    VehicleObservation,
)
from ev_charging.environment.vehicle import ChargeResult, Vehicle


TOL = 1e-12
DAY = SimulationConfig()
PRICES = (0.60,) * DAY.intervals_per_episode


def offer(
    name: str = "A",
    arrival: int = 0,
    departure: int = 1,
    demand: float = 3,
    limit: float = 11,
) -> Vehicle:
    """Build a 50 kWh offer with the given battery demand at admission."""
    return Vehicle(
        vehicle_id=name,
        capacity_kwh=50,
        initial_soc=(25 - demand) / 50,
        target_soc=0.5,
        arrival_step=arrival,
        departure_step=departure,
        max_power_kw=limit,
        episode_intervals=96,
    )


class ScenarioTests(unittest.TestCase):
    """Construction, input isolation, and replay checks."""

    def test_requires_one_charger(self) -> None:
        for size in (2, 3, 6):
            with self.subTest(size=size), self.assertRaises(ValueError):
                cfg = SimulationConfig.for_station(size)
                SingleChargerEnv(cfg, [], PRICES)

    def test_bad_tariff(self) -> None:
        for prices in ((), PRICES[:-1], PRICES + (1,)):
            with self.assertRaises(ValueError):
                SingleChargerEnv(DAY, [], prices)
        for value in (-1, math.nan, math.inf, -math.inf, True, "0.6"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SingleChargerEnv(DAY, [], PRICES[:-1] + (value,))

    def test_duplicate_identifiers_across_batches(self) -> None:
        with self.assertRaises(ValueError):
            SingleChargerEnv(DAY, [offer(), offer("A", 2, 3)], PRICES)

    def test_revalidate_session_boundaries_and_horizon(self) -> None:
        short = SimulationConfig(duration_hours=1)
        for start, end in ((-1, 1), (1, 1), (2, 1), (0, 5), (0, 1.5)):
            v = offer()
            v.arrival_step, v.departure_step = start, end
            with self.subTest(start=start, end=end), self.assertRaises(
                ValueError
            ):
                SingleChargerEnv(short, [v], PRICES[:4])

    def test_input_isolation_and_fresh_initial_energy(self) -> None:
        v = offer(departure=2)
        v.charge(
            current_step=0, requested_power_kw=11,
            step_hours=0.25, efficiency=0.95,
        )
        original_stored = v.stored_energy_kwh
        sessions = [v]
        prices = list(PRICES)
        env = SingleChargerEnv(DAY, sessions, prices)
        prices[0] = 100
        sessions.clear()
        v.vehicle_id = "changed"
        v.target_soc = 0.9
        obs = env.reset()
        self.assertEqual(obs.vehicle.remaining_demand_kwh, 3)
        info = env.step(11)[3]
        self.assertEqual(info.vehicle_id, "A")
        self.assertAlmostEqual(info.electricity_cost, 1.65, delta=TOL)
        self.assertEqual(v.stored_energy_kwh, original_stored)

    def test_no_future_arrivals_or_mutable_state_in_observation(self) -> None:
        env = SingleChargerEnv(DAY, [offer(), offer("B", 1, 2)], PRICES)
        obs = env.reset()
        self.assertEqual(obs, SingleChargerEnv(DAY, [offer()], PRICES).reset())
        self.assertIsInstance(obs.vehicle, VehicleObservation)
        with self.assertRaises(FrozenInstanceError):
            obs.vehicle.current_soc = 1
        totals = env.metrics
        totals.admitted = 42
        self.assertEqual(env.metrics.admitted, 1)
        env.step(11)
        self.assertEqual(obs.vehicle.remaining_demand_kwh, 3)

    def test_reset_replays_after_partial_and_complete_runs(self) -> None:
        cfg = SimulationConfig(duration_hours=0.5)
        offers = [offer(), offer("B"), offer("C", 1, 2, 1)]
        env = SingleChargerEnv(cfg, offers, (0.6, 0.2))
        initial = env.reset()
        initial_totals = env.metrics
        env.step(0)
        self.assertEqual(env.reset(), initial)
        trace = [env.step(11), env.step(5.5)]
        final = env.metrics
        self.assertTrue(env.terminated)
        self.assertEqual(env.reset(), initial)
        self.assertEqual(env.metrics, initial_totals)
        self.assertEqual([env.step(11), env.step(5.5)], trace)
        self.assertEqual(env.metrics, final)


class TransitionTests(unittest.TestCase):
    """Action masks, metering, boundary events and terminal rewards."""

    def test_empty_then_arrival(self) -> None:
        env = SingleChargerEnv(DAY, [offer("A", 1, 3)], PRICES)
        self.assertIsNone(env.reset().vehicle)
        self.assertEqual(env.metrics, EpisodeMetrics())
        self.assertEqual(env.feasible_actions, (0,))
        with self.assertRaises(ValueError):
            env.step(5.5)
        obs, reward, done, info = env.step(0)
        self.assertEqual((obs.step, reward, done), (1, 0, False))
        self.assertEqual(info.admitted_id, "A")
        self.assertEqual(obs.vehicle.remaining_steps, 2)
        self.assertEqual(info.charge, ChargeResult(0, 0, 0, 0))

    def test_initial_vehicle_and_partial_delivery(self) -> None:
        env = SingleChargerEnv(DAY, [offer(departure=2)], PRICES)
        obs = env.reset()
        self.assertEqual(obs.feasible_actions, (0, 5.5, 11))
        expected = VehicleObservation(50, 0.44, 0.5, 3, 2, 11)
        self.assertEqual(obs.vehicle, expected)
        obs, reward, done, info = env.step(5.5)
        self.assertFalse(done)
        self.assertAlmostEqual(obs.vehicle.remaining_demand_kwh, 1.69375,
                               delta=TOL)
        self.assertAlmostEqual(reward, -0.825, delta=TOL)
        self.assertEqual(info.departure_shortage_kwh, 0)
        self.assertEqual(env.metrics.departed, 0)

    def test_idle_before_and_at_departure(self) -> None:
        cfg = replace(DAY, shortage_penalty=2)
        env = SingleChargerEnv(cfg, [offer(departure=2)], PRICES)
        self.assertEqual(env.step(0)[1], 0)
        self.assertEqual(env.step(0)[1], -6)
        self.assertEqual(env.metrics.unmet_kwh, 3)
        self.assertEqual(env.metrics.grid_energy_kwh, 0)

    def test_invalid_actions_preserve_replay(self) -> None:
        sessions = [offer(departure=2), offer("B", 2, 3)]
        env = SingleChargerEnv(DAY, sessions, PRICES)
        control = SingleChargerEnv(DAY, sessions, PRICES)
        env.step(5.5)
        control.step(5.5)
        for bad in (-1, 1, 12, 5.500001, math.nan, math.inf, False, "11"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                env.step(bad)
            self.assertEqual(env.observation, control.observation)
            self.assertEqual(env.metrics, control.metrics)
        self.assertEqual(env.step(11), control.step(11))
        self.assertEqual(env.step(11), control.step(11))

    def test_grid_vehicle_charger_and_level_limits(self) -> None:
        for cfg, limit, actions, invalid in (
            (replace(DAY, grid_capacity_kw=5), 11, (0,), 5.5),
            (DAY, 7, (0, 5.5), 11),
            (replace(DAY, charger_power_limit_kw=5.5,
                     power_levels_kw=(0, 5.5)), 11, (0, 5.5), 11),
            (replace(DAY, power_levels_kw=(0, 11)), 11, (0, 11), 5.5),
        ):
            env = SingleChargerEnv(cfg, [offer(limit=limit)], PRICES)
            self.assertEqual(env.feasible_actions, actions)
            with self.assertRaises(ValueError):
                env.step(invalid)
            self.assertEqual(env.current_step, 0)

    def test_a_early_top_up_holds_point_until_departure(self) -> None:
        env = SingleChargerEnv(
            DAY, [offer(departure=2, demand=1), offer("B", 1, 2)], PRICES
        )
        obs, reward, _, info = env.step(11)
        self.assertEqual(info.charge.battery_gain_kwh, 1)
        self.assertAlmostEqual(info.charge.grid_energy_kwh, 20 / 19, delta=TOL)
        self.assertAlmostEqual(info.charge.charging_hours, 20 / 209, delta=TOL)
        self.assertAlmostEqual(reward, -12 / 19, delta=TOL)
        self.assertEqual(env.metrics.peak_instantaneous_kw, 11)
        self.assertAlmostEqual(env.metrics.peak_average_kw, 80 / 19, delta=TOL)
        self.assertEqual(obs.vehicle.remaining_demand_kwh, 0)
        self.assertEqual(info.rejected_ids, ("B",))
        self.assertEqual(env.metrics.completed, 0)
        self.assertEqual(env.feasible_actions, (0,))
        with self.assertRaises(ValueError):
            env.step(11)
        self.assertEqual(env.step(0)[1], 0)
        self.assertEqual(env.metrics.completed, 1)

    def test_b_unfinished_departure_paid_once(self) -> None:
        env = SingleChargerEnv(DAY, [offer()], PRICES)
        obs, reward, done, info = env.step(11)
        self.assertFalse(done)
        self.assertIsNone(obs.vehicle)
        self.assertTrue(info.departed)
        self.assertAlmostEqual(info.electricity_cost, 1.65, delta=TOL)
        self.assertAlmostEqual(info.departure_shortage_kwh, .3875, delta=TOL)
        self.assertAlmostEqual(info.shortage_penalty, 1.9375, delta=TOL)
        self.assertAlmostEqual(reward, -3.5875, delta=TOL)
        self.assertEqual(env.step(0)[1], 0)
        self.assertEqual(env.metrics.cumulative_reward, reward)
        self.assertEqual(env.metrics.departed, 1)
        self.assertEqual(env.metrics.completed, 0)

    def test_c_final_step_charges_then_penalizes_and_terminates(self) -> None:
        env = SingleChargerEnv(DAY, [offer("C", 95, 96)], PRICES)
        for _ in range(95):
            self.assertFalse(env.step(0)[2])
        obs, reward, done, info = env.step(11)
        self.assertTrue(done)
        self.assertEqual((obs.step, obs.price_per_kwh), (96, None))
        self.assertEqual(obs.feasible_actions, ())
        self.assertIsNone(obs.vehicle)
        self.assertTrue(info.departed)
        self.assertEqual(info.charge.grid_energy_kwh, 2.75)
        self.assertAlmostEqual(info.charge.battery_gain_kwh, 2.6125, delta=TOL)
        self.assertAlmostEqual(reward, -3.5875, delta=TOL)
        final = env.metrics
        self.assertAlmostEqual(final.unmet_kwh, .3875, delta=TOL)
        self.assertEqual(final.cumulative_reward, reward)
        with self.assertRaises(RuntimeError):
            env.step(0)
        self.assertEqual(env.metrics, final)

    def test_simultaneous_offers_follow_input_order(self) -> None:
        env = SingleChargerEnv(
            DAY, [offer("Z", demand=1), offer("A"), offer("B")], PRICES
        )
        self.assertEqual(env.metrics.rejected, 2)
        self.assertEqual(env.metrics.rejected_requested_kwh, 6)
        self.assertEqual(env.step(11)[3].vehicle_id, "Z")

    def test_departure_frees_slot_before_next_batch(self) -> None:
        offers = [offer("Z", 1, 2, 1), offer(), offer("B", 1, 3)]
        env = SingleChargerEnv(DAY, offers, PRICES)
        obs, reward, _, info = env.step(0)
        self.assertEqual(reward, -15)
        self.assertEqual((info.vehicle_id, info.admitted_id), ("A", "Z"))
        self.assertEqual(info.rejected_ids, ("B",))
        self.assertEqual(info.remaining_demand_kwh, 3)
        self.assertEqual(obs.vehicle.remaining_demand_kwh, 1)

    def test_complete_six_interval_trace(self) -> None:
        cfg = SimulationConfig(duration_hours=1.5)
        offers = [
            offer("A", 0, 2, 1), offer("X", 1, 2, 2),
            offer("B", 2, 3, 3), offer("C", 4, 6, 4),
        ]
        prices = (0.6, 0.9, 0.6, 0.3, 0.2, 0.4)
        env = SingleChargerEnv(cfg, offers, prices)
        for power in (11, 0, 11, 0, 5.5, 11):
            env.step(power)
            m = env.metrics
            self.assertEqual(m.admitted - m.departed,
                             int(env.observation.vehicle is not None))
        self.assertTrue(env.terminated)
        self.assertEqual((m.admitted, m.departed, m.completed), (3, 3, 1))
        self.assertEqual((m.rejected, m.rejected_requested_kwh), (1, 2))
        self.assertEqual(m.admitted_requested_kwh, 8)
        self.assertAlmostEqual(m.battery_gain_kwh, 7.53125, delta=TOL)
        self.assertAlmostEqual(m.unmet_kwh, .46875, delta=TOL)
        self.assertAlmostEqual(m.grid_energy_kwh, 20 / 19 + 6.875, delta=TOL)
        self.assertAlmostEqual(m.grid_energy_kwh, m.battery_gain_kwh
                               + m.loss_kwh, delta=TOL)
        self.assertAlmostEqual(m.electricity_cost, 12 / 19 + 3.025, delta=TOL)
        self.assertAlmostEqual(m.cumulative_reward, -12 / 19 - 5.36875,
                               delta=TOL)
        self.assertEqual(m.peak_average_kw, 11)
        self.assertEqual(m.peak_instantaneous_kw, 11)
