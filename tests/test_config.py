"""Check configuration defaults, station presets and input bounds."""

import math
import unittest
from dataclasses import FrozenInstanceError, replace

from ev_charging.config import SimulationConfig


class SimulationConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        c = SimulationConfig()
        self.assertEqual((c.duration_hours, c.step_minutes), (24, 15))
        self.assertEqual(c.step_hours, 0.25)
        self.assertEqual(c.intervals_per_episode, 96)
        self.assertEqual(c.charging_efficiency, 0.95)
        self.assertEqual((c.num_chargers, c.grid_capacity_kw), (1, 11))
        self.assertEqual(c.charger_power_limit_kw, 11)
        self.assertEqual(c.power_levels_kw, (0, 5.5, 11))
        self.assertEqual((c.shortage_penalty, c.discount_factor), (5, 1))
        self.assertEqual(c.random_seed, 42)

    def test_decimal_time_settings(self) -> None:
        c = SimulationConfig(duration_hours=0.1, step_minutes=1.5)
        self.assertEqual(c.step_hours, 0.025)
        self.assertEqual(c.intervals_per_episode, 4)

    def test_approved_stations(self) -> None:
        for size, cap in [(1, 11), (2, 11), (3, 16.5), (6, 33)]:
            with self.subTest(size=size):
                c = SimulationConfig.for_station(size)
                self.assertEqual(c.num_chargers, size)
                self.assertEqual(c.grid_capacity_kw, cap)

    def test_unknown_preset(self) -> None:
        for size in (0, 4, 2.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                SimulationConfig.for_station(size)

    def test_custom_settings_and_immutability(self) -> None:
        c = SimulationConfig(num_chargers=4, grid_capacity_kw=0)
        idle = replace(c, charger_power_limit_kw=0, power_levels_kw=(0,))
        self.assertEqual(idle.num_chargers, 4)
        with self.assertRaises(FrozenInstanceError):
            c.grid_capacity_kw = 22

    def test_invalid_scalar_settings(self) -> None:
        cases = {
            "duration_hours": [0, -1], "step_minutes": [0, -1, 7],
            "num_chargers": [0, -1, 1.5, True, math.inf],
            "charging_efficiency": [-0.1, 0, 1.01],
            "charger_power_limit_kw": [-1], "grid_capacity_kw": [-0.01],
            "shortage_penalty": [-0.01], "discount_factor": [-0.01, 1.01],
            "random_seed": [True, 0.5, math.nan],
        }
        for key, values in cases.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(
                    ValueError
                ):
                    SimulationConfig(**{key: value})

    def test_nonfinite_settings(self) -> None:
        for key in ("duration_hours", "step_minutes", "charging_efficiency",
                    "charger_power_limit_kw", "grid_capacity_kw",
                    "shortage_penalty", "discount_factor"):
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(key=key, value=value), self.assertRaises(
                    ValueError
                ):
                    SimulationConfig(**{key: value})

    def test_invalid_action_levels(self) -> None:
        for levels in ((), (1,), (0, -1), (0, 12), (0, 0), (0, 8, 4),
                       (0, math.inf), (0, math.nan), (False,), [0, 11]):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                SimulationConfig(power_levels_kw=levels)
