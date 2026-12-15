"""Deterministic tests for Poisson counts and session specifications."""

import random
import unittest
from dataclasses import replace
from math import fsum, inf, nan
from unittest.mock import Mock, patch

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel, _poisson
from ev_charging.environment.profiles import Period


class ArrivalTests(unittest.TestCase):
    """Check the proposed distributions without statistical pass thresholds."""

    def test_default_means(self) -> None:
        means = ArrivalModel().expected_counts(SimulationConfig())
        self.assertEqual(
            means,
            (0.00625,) * 24 + (0.0625,) * 16 + (0.025,) * 24
            + (0.0625,) * 16 + (0.0125,) * 16,
        )
        for size, total in ((1, 2.95), (2, 5.90), (3, 8.85), (6, 17.70)):
            config = SimulationConfig.for_station(size)
            self.assertAlmostEqual(
                fsum(ArrivalModel().expected_counts(config)), total
            )

    def test_scaling_and_resolution(self) -> None:
        config = SimulationConfig(num_chargers=2, step_minutes=30)
        model = ArrivalModel(demand_multiplier=3)
        means = model.expected_counts(config)
        self.assertEqual(len(means), 48)
        self.assertEqual(means[12], 0.75)
        self.assertAlmostEqual(fsum(means), 17.7)

    def test_zero_rate_or_multiplier(self) -> None:
        config = SimulationConfig()
        for model in (ArrivalModel(rates=(Period(0, 1440, 0),)),
                      ArrivalModel(demand_multiplier=0)):
            self.assertEqual(model.expected_counts(config), (0.0,) * 96)
            self.assertEqual(model.generate(config), ())

    def test_known_exponential_gaps(self) -> None:
        rng = Mock(spec=random.Random)
        rng.expovariate.side_effect = [0.6, 0.1, 0.2, 0.8]
        self.assertEqual(_poisson(0, rng), 0)
        rng.expovariate.assert_not_called()
        self.assertEqual(_poisson(0.5, rng), 0)
        self.assertEqual(_poisson(0.5, rng), 2)
        rng.expovariate.assert_called_with(1.0)

    def test_seeds_and_global_state(self) -> None:
        config = SimulationConfig()
        model = ArrivalModel()
        state = random.getstate()
        first = model.generate(config)
        replay = model.generate(config)
        self.assertEqual(first, replay)
        self.assertIsNot(first[0], replay[0])
        other = replace(config, random_seed=43)
        self.assertNotEqual(first, model.generate(other))
        self.assertEqual(random.getstate(), state)

    def test_attributes_do_not_change_timing(self) -> None:
        config = SimulationConfig()
        model = ArrivalModel(demand_multiplier=5)
        custom = replace(model, capacities_kwh=(45,), max_stay_minutes=60)
        self.assertEqual([v.arrival_step for v in model.generate(config)],
                         [v.arrival_step for v in custom.generate(config)])

    def test_session_bounds_and_ids(self) -> None:
        model = ArrivalModel(demand_multiplier=5)
        sessions = model.generate(SimulationConfig())
        self.assertTrue(sessions)
        for number, v in enumerate(sessions, 1):
            self.assertEqual(v.vehicle_id, f"EV-{number}")
            self.assertIn(v.capacity_kwh, range(40, 101, 10))
            self.assertTrue(0.1 <= v.initial_soc <= 0.6)
            self.assertEqual(v.target_soc, 0.8)
            self.assertEqual(v.max_power_kw, 11)
            self.assertTrue(0 <= v.arrival_step < v.departure_step <= 96)
            stay = v.departure_step - v.arrival_step
            self.assertTrue(min(4, 96 - v.arrival_step) <= stay <= 32)

    @patch("ev_charging.environment.arrivals._poisson", side_effect=[1, 0])
    def test_custom_characteristics(self, sampler: Mock) -> None:
        config = SimulationConfig(
            duration_hours=1, step_minutes=30,
            charger_power_limit_kw=5.5, power_levels_kw=(0, 5.5),
        )
        model = ArrivalModel(
            min_stay_minutes=30, max_stay_minutes=30, capacities_kwh=(55,),
            min_soc=0.2, max_soc=0.2, target_soc=0.9,
        )
        vehicle, = model.generate(config)
        self.assertEqual(sampler.call_count, 2)
        self.assertEqual(vehicle.departure_step, 1)
        self.assertEqual(vehicle.capacity_kwh, 55)
        self.assertEqual(vehicle.max_power_kw, 5.5)
        self.assertEqual(vehicle.initial_soc, 0.2)
        self.assertEqual(vehicle.target_soc, 0.9)

    def test_late_simultaneous_offers_survive_clipping(self) -> None:
        counts = [0] * 94 + [1, 2]
        with patch("ev_charging.environment.arrivals._poisson",
                   side_effect=counts):
            offers = ArrivalModel().generate(SimulationConfig())
        self.assertEqual([v.arrival_step for v in offers], [94, 95, 95])
        for v in offers:
            self.assertEqual(v.departure_step, 96)
            self.assertGreater(v.requested_energy_kwh, 2 * 11 * 0.25)

    def test_invalid_parameters(self) -> None:
        for changes in (
            dict(demand_multiplier=-1), dict(demand_multiplier=nan),
            dict(rates=()), dict(capacities_kwh=()), dict(max_power_kw=-1),
            dict(capacities_kwh=(0,)), dict(capacities_kwh=(inf,)),
            dict(min_soc=-0.1), dict(max_soc=0), dict(max_soc=1.1),
            dict(target_soc=nan), dict(target_soc=1.1),
            dict(min_stay_minutes=0), dict(max_stay_minutes=15),
            dict(max_stay_minutes=60.5), dict(min_stay_minutes=61),
            dict(rates=(Period(0, 60, 1),)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ArrivalModel(**changes).generate(SimulationConfig())

    def test_supported_means_after_scaling(self) -> None:
        config = SimulationConfig()
        model = ArrivalModel(rates=(Period(0, 1440, 120),))
        self.assertEqual(model.expected_counts(config), (30,) * 96)
        for multiplier in (2, 1e-16):
            with self.assertRaises(ValueError):
                replace(model, demand_multiplier=multiplier).generate(config)
        with self.assertRaises(ValueError):
            ArrivalModel().generate(SimulationConfig(step_minutes=90))
