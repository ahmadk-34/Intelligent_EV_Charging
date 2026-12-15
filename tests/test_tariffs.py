"""Deterministic checks for daily profiles and published prices."""

import unittest
from math import fsum, inf, nan

from ev_charging.config import SimulationConfig
from ev_charging.environment.profiles import Period
from ev_charging.environment.tariffs import generate_prices


class TariffTests(unittest.TestCase):
    """Check complete coverage and exact changes at decision boundaries."""

    def test_default_quarter_hours(self) -> None:
        prices = generate_prices(SimulationConfig())
        self.assertEqual(len(prices), 96)
        self.assertEqual(prices[:24], (0.30,) * 24)
        self.assertEqual(prices[24:68], (0.60,) * 44)
        self.assertEqual(prices[68:84], (1.20,) * 16)
        self.assertEqual(prices[84:88], (0.60,) * 4)
        self.assertEqual(prices[88:], (0.30,) * 8)
        self.assertAlmostEqual(fsum(prices) / 96, 0.60)

    def test_replay_and_seed_independence(self) -> None:
        config = SimulationConfig()
        prices = generate_prices(config)
        self.assertEqual(generate_prices(config), prices)
        self.assertEqual(generate_prices(SimulationConfig(random_seed=7)),
                         prices)

    def test_custom_prices_and_short_episode(self) -> None:
        periods = (Period(0, 30, 0), Period(30, 1440, 2))
        config = SimulationConfig(duration_hours=2, step_minutes=30)
        self.assertEqual(generate_prices(config, periods), (0, 2, 2, 2))
        hourly = generate_prices(SimulationConfig(step_minutes=60))
        self.assertEqual(len(hourly), 24)
        self.assertEqual(hourly[16:22], (0.6, 1.2, 1.2, 1.2, 1.2, 0.6))

    def test_invalid_values_and_bounds(self) -> None:
        for value in (-0.1, nan, inf, -inf, True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Period(0, 1440, value)
        for start, end in ((-1, 1), (0, 1441), (3, 3), (5, 4), (0.5, 5)):
            with self.subTest(start=start), self.assertRaises(ValueError):
                Period(start, end, 1)

    def test_incomplete_or_overlapping_profiles(self) -> None:
        early = Period(0, 60, 1)
        late = Period(60, 1440, 2)
        for periods in (
            (), (early,), (late,), (late, early),
            (early, Period(75, 1440, 2)), (early, Period(45, 1440, 2)),
        ):
            with self.subTest(periods=periods), self.assertRaises(ValueError):
                generate_prices(SimulationConfig(), periods)

    def test_incompatible_resolution_or_horizon(self) -> None:
        with self.assertRaises(ValueError):
            generate_prices(SimulationConfig(step_minutes=90))
        with self.assertRaises(ValueError):
            generate_prices(SimulationConfig(duration_hours=25))
