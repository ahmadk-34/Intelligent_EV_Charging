"""Check single-vehicle physics against exact rational examples."""

import math
import unittest
from dataclasses import replace
from fractions import Fraction

from ev_charging.environment.vehicle import ChargeResult, Vehicle


class VehicleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vehicle = Vehicle(
            vehicle_id="EV-1", capacity_kwh=60, initial_soc=0.2,
            target_soc=0.8, arrival_step=0, departure_step=96,
            max_power_kw=11, episode_intervals=96,
        )
        self.interval = dict(current_step=0, requested_power_kw=11,
                             step_hours=0.25, efficiency=0.95)

    def test_initial_energy_and_demand(self) -> None:
        v = self.vehicle
        self.assertEqual(v.stored_energy_kwh, 12)
        self.assertEqual(v.current_soc, 0.2)
        self.assertAlmostEqual(v.requested_energy_kwh, 36)
        self.assertEqual(v.remaining_demand_kwh, 36)
        self.assertFalse(v.target_reached)

    def test_reference_interval(self) -> None:
        v = self.vehicle
        result = v.charge(**self.interval)
        for actual, expected in [
            (result.grid_energy_kwh, Fraction(11, 4)),
            (result.battery_gain_kwh, Fraction(209, 80)),
            (result.loss_kwh, Fraction(11, 80)),
            (result.charging_hours, Fraction(1, 4)),
            (v.stored_energy_kwh, Fraction(1169, 80)),
            (v.remaining_demand_kwh, Fraction(2671, 80)),
            (v.current_soc, Fraction(1169, 4800)),
            (v.requested_energy_kwh, 36),
        ]:
            self.assertAlmostEqual(actual, float(expected), delta=1e-12)

    def test_zero_power(self) -> None:
        interval = self.interval | {"requested_power_kw": 0}
        result = self.vehicle.charge(**interval)
        self.assertEqual(result, ChargeResult(0, 0, 0, 0))
        self.assertEqual(self.vehicle.stored_energy_kwh, 12)

    def test_finishes_at_interval_boundary(self) -> None:
        v = replace(self.vehicle, capacity_kwh=4, initial_soc=0.25,
                    target_soc=0.5, episode_intervals=96)
        interval = self.interval | {"requested_power_kw": 4, "efficiency": 1}
        result = v.charge(**interval)
        self.assertEqual(result, ChargeResult(1, 1, 0, 0.25))
        self.assertTrue(v.target_reached)

    def test_finishes_early(self) -> None:
        v = replace(self.vehicle, capacity_kwh=10, initial_soc=0.7,
                    episode_intervals=96)
        r = v.charge(**self.interval)
        self.assertAlmostEqual(r.grid_energy_kwh, 20 / 19)
        self.assertAlmostEqual(r.charging_hours, 20 / 209)
        self.assertAlmostEqual(r.loss_kwh, 1 / 19)
        self.assertEqual(v.stored_energy_kwh, 8)
        self.assertEqual(v.remaining_demand_kwh, 0)
        self.assertEqual(v.charge(**(self.interval | {"current_step": 1})),
                         ChargeResult(0, 0, 0, 0))

    def test_at_or_above_target(self) -> None:
        for soc in (0.8, 0.9, 1.0):
            with self.subTest(soc=soc):
                v = replace(
                    self.vehicle, initial_soc=soc, episode_intervals=96
                )
                self.assertEqual(v.requested_energy_kwh, 0)
                result = v.charge(**self.interval)
                self.assertEqual(result, ChargeResult(0, 0, 0, 0))
                self.assertEqual(v.stored_energy_kwh, 60 * soc)
                self.assertTrue(v.target_reached)

    def test_session_boundaries(self) -> None:
        v = replace(self.vehicle, arrival_step=94, episode_intervals=96)
        self.assertEqual([v.remaining_steps(t) for t in (0, 94, 95, 96, 97)],
                         [2, 2, 1, 0, 0])
        for t in (93, 96):
            with self.subTest(t=t), self.assertRaises(ValueError):
                v.charge(**(self.interval | {"current_step": t}))
        result = v.charge(**(self.interval | {"current_step": 95}))
        self.assertEqual(result.grid_energy_kwh, 2.75)
        for t in (-1, 1.5, True):
            with self.subTest(t=t), self.assertRaises(ValueError):
                v.remaining_steps(t)

    def test_invalid_vehicle_inputs(self) -> None:
        cases = {
            "vehicle_id": ["", "  ", 1],
            "capacity_kwh": [0, -1, math.inf, math.nan],
            "initial_soc": [-0.1, 1.1, math.inf, math.nan],
            "target_soc": [-0.1, 1.1, math.inf, math.nan],
            "max_power_kw": [-1, math.inf, math.nan],
            "arrival_step": [-1, 96, 97, 0.5], "departure_step": [0, 97, True],
            "episode_intervals": [0, 95, math.inf],
        }
        for key, values in cases.items():
            for value in values:
                inputs = {"episode_intervals": 96} | {key: value}
                with self.subTest(**inputs), self.assertRaises(ValueError):
                    replace(self.vehicle, **inputs)

    def test_invalid_charge_leaves_initial_energy(self) -> None:
        cases = {
            "requested_power_kw": [-1, 11.01, math.nan, math.inf],
            "step_hours": [-1, 0, math.nan, math.inf],
            "efficiency": [-1, 0, 1.1, math.nan, math.inf],
            "current_step": [0.5, math.nan, math.inf, True],
        }
        for key, values in cases.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(
                    ValueError
                ):
                    self.vehicle.charge(**(self.interval | {key: value}))
                self.assertEqual(self.vehicle.stored_energy_kwh, 12)

    def test_repeated_intervals_conserve_energy(self) -> None:
        v = self.vehicle
        initial = v.stored_energy_kwh
        grid = gain = loss = 0.0
        for step in range(v.departure_step):
            previous = v.stored_energy_kwh
            r = v.charge(**(self.interval | {"current_step": step}))
            self.assertGreaterEqual(v.stored_energy_kwh, previous)
            self.assertLessEqual(v.current_soc, v.target_soc)
            self.assertAlmostEqual(r.charging_hours * 11, r.grid_energy_kwh)
            grid += r.grid_energy_kwh
            gain += r.battery_gain_kwh
            loss += r.loss_kwh
        self.assertTrue(v.target_reached)
        stored_gain = v.stored_energy_kwh - initial
        self.assertAlmostEqual(gain, stored_gain, delta=1e-12)
        self.assertAlmostEqual(grid, gain + loss, delta=1e-12)
        self.assertAlmostEqual(grid, 36 / 0.95, delta=1e-12)
