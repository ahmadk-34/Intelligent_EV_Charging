"""Exercise generated inputs against the existing one-point environment."""

import unittest
from unittest.mock import patch

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.single_charger import SingleChargerEnv, StepInfo
from ev_charging.environment.tariffs import generate_prices


def replay(env: SingleChargerEnv) -> list[StepInfo]:
    """Replay a fixed signal, substituting zero for infeasible commands."""
    observation = env.reset()
    trace = []
    for t in range(env.config.intervals_per_episode):
        command = (11.0, 5.5, 0.0)[t % 3]
        action = command if command in observation.feasible_actions else 0.0
        observation, _, _, info = env.step(action)
        trace.append(info)
    return trace


class GeneratedScenarioTests(unittest.TestCase):
    """Verify daily accounting, replay, and the online information boundary."""

    def test_full_day_accounting_and_replay(self) -> None:
        config = SimulationConfig()
        prices = generate_prices(config)
        for multiplier in (1, 3):
            with self.subTest(multiplier=multiplier):
                model = ArrivalModel(demand_multiplier=multiplier)
                sessions = model.generate(config)
                env = SingleChargerEnv(config, sessions, prices)
                trace = replay(env)
                totals = env.metrics
                self.assertEqual(len(trace), 96)
                self.assertTrue(env.terminated)
                self.assertEqual(env.current_step, 96)
                self.assertIsNone(env.observation.price_per_kwh)
                self.assertIsNone(env.observation.vehicle)
                self.assertEqual(env.feasible_actions, ())
                with self.assertRaises(RuntimeError):
                    env.step(0)

                departures = {}
                delivered = {}
                for t, info in enumerate(trace):
                    charge = info.charge
                    self.assertEqual(info.price_per_kwh, prices[t])
                    self.assertAlmostEqual(
                        info.electricity_cost,
                        prices[t] * charge.grid_energy_kwh,
                    )
                    self.assertAlmostEqual(
                        charge.grid_energy_kwh,
                        charge.battery_gain_kwh + charge.loss_kwh,
                    )
                    key = info.vehicle_id
                    if key is not None:
                        delivered.setdefault(key, 0.0)
                        delivered[key] += charge.battery_gain_kwh
                    if info.departed:
                        self.assertIsNotNone(key)
                        self.assertNotIn(key, departures)
                        departures[key] = info
                    else:
                        self.assertEqual(info.departure_shortage_kwh, 0)
                    self.assertAlmostEqual(
                        info.shortage_penalty,
                        config.shortage_penalty * info.departure_shortage_kwh,
                    )

                self.assertEqual(set(delivered), set(departures))
                rejected = 0.0
                for v in sessions:
                    if v.vehicle_id not in delivered:
                        rejected += v.requested_energy_kwh
                        continue
                    last = departures[v.vehicle_id]
                    self.assertEqual(last.step + 1, v.departure_step)
                    self.assertAlmostEqual(
                        last.departure_shortage_kwh,
                        v.requested_energy_kwh - delivered[v.vehicle_id],
                    )
                self.assertEqual(totals.admitted, len(delivered))
                self.assertEqual(totals.departed, totals.admitted)
                self.assertEqual(totals.admitted + totals.rejected,
                                 len(sessions))
                self.assertAlmostEqual(totals.rejected_requested_kwh, rejected)
                self.assertAlmostEqual(
                    totals.grid_energy_kwh,
                    totals.battery_gain_kwh + totals.loss_kwh,
                )
                self.assertAlmostEqual(
                    totals.unmet_kwh,
                    sum(s.departure_shortage_kwh for s in trace),
                )
                self.assertAlmostEqual(
                    totals.electricity_cost,
                    sum(s.electricity_cost for s in trace),
                )
                self.assertAlmostEqual(
                    totals.admitted_requested_kwh,
                    totals.battery_gain_kwh + totals.unmet_kwh,
                )
                self.assertAlmostEqual(
                    totals.cumulative_reward,
                    -totals.electricity_cost
                    - config.shortage_penalty * totals.unmet_kwh,
                )
                self.assertEqual(sessions, model.generate(config))
                self.assertEqual(replay(env), trace)
                self.assertEqual(env.metrics, totals)

    def test_private_offers_and_occupied_slot(self) -> None:
        config = SimulationConfig()
        prices = generate_prices(config)
        with patch("ev_charging.environment.arrivals._poisson",
                   side_effect=[0] * 94 + [2, 1]):
            offers = ArrivalModel().generate(config)
        env = SingleChargerEnv(config, offers, prices)
        empty = SingleChargerEnv(config, (), prices)
        for _ in range(94):
            self.assertEqual(env.observation, empty.observation)
            _, _, _, info = env.step(0)
            empty.step(0)
        self.assertEqual(info.admitted_id, "EV-1")
        self.assertEqual(info.rejected_ids, ("EV-2",))
        before = env.observation, env.metrics
        ArrivalModel().generate(config)
        self.assertEqual((env.observation, env.metrics), before)
        _, _, done, info = env.step(0)
        self.assertFalse(done)
        self.assertEqual(info.rejected_ids, ("EV-3",))
        self.assertEqual(info.shortage_penalty, 0)
        _, reward, done, info = env.step(11)
        self.assertTrue(done)
        self.assertTrue(info.departed)
        self.assertGreater(info.shortage_penalty, 0)
        self.assertEqual(
            reward, -info.electricity_cost - info.shortage_penalty
        )
        self.assertEqual(env.metrics.rejected, 2)
        self.assertEqual(env.metrics.departed, 1)
