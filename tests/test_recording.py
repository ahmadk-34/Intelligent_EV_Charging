"""Check pre-charge identity, endpoint accounting and evaluation isolation."""

import unittest
from dataclasses import FrozenInstanceError, replace

from ev_charging.config import SimulationConfig
from ev_charging.environment.station import (
    ChargingStationEnv, PublicStationInfo, StationObservation,
)
from ev_charging.environment.vehicle import Vehicle
from ev_charging.recording import checks, outcome, run_episode, summarize


def offer(
    name: str, start: int, demand: float, end: int | None = None,
) -> Vehicle:
    """Offer a session with exact battery demand and a two-step horizon."""
    return Vehicle(
        vehicle_id=name, arrival_step=start, departure_step=end or start + 1,
        capacity_kwh=64, initial_soc=(32 - demand) / 64, target_soc=0.5,
        max_power_kw=11, episode_intervals=2,
    )


def example() -> ChargingStationEnv:
    """Use simultaneous changes at zero and one, with one overflow each."""
    cfg = replace(SimulationConfig.for_station(2), duration_hours=0.5)
    offers = (
        offer("Z", 0, 1), offer("B", 0, 3), offer("X", 0, 7),
        offer("D", 1, 4), offer("A", 1, 0), offer("Y", 1, 2),
    )
    return ChargingStationEnv(cfg, offers, (0.6, 1.2))


class RecordingTests(unittest.TestCase):
    """Verify immutable traces with an independently worked short episode."""

    def test_transition_identity_and_final_shortage(self) -> None:
        env = example()
        initial = env.observation
        totals = env.metrics
        ids = iter((4, 6))
        day = run_episode(env, lambda state, public: next(ids))
        first, last = day.intervals
        self.assertEqual(first.before, initial)
        self.assertEqual(totals.admitted, 2)
        self.assertEqual(first.info.slots[0].vehicle_id, "Z")
        self.assertEqual(first.info.slots[0].charge.battery_gain_kwh, 1)
        self.assertEqual(first.info.admissions, ((0, "D"), (1, "A")))
        self.assertEqual(last.info.slots[0].vehicle_id, "D")
        self.assertEqual(last.before.slots[0].remaining_demand_kwh, 4)
        self.assertAlmostEqual(last.info.departure_shortage_kwh, 1.3875)
        self.assertEqual(day.metrics, env.metrics)
        self.assertEqual(day.metrics.departed, 4)
        self.assertEqual(day.metrics.completed, 2)
        self.assertTrue(all(checks(day).values()))
        env.reset()
        self.assertEqual(day.metrics.departed, 4)
        with self.assertRaises(FrozenInstanceError):
            first.before.step = 2

    def test_service_denominators_and_reward(self) -> None:
        ids = iter((4, 6))
        day = run_episode(example(), lambda state, public: next(ids))
        s = summarize(day)
        self.assertEqual(s["offered"], 6)
        self.assertEqual(s["incomplete"], 2)
        self.assertEqual(s["offered_requested_kwh"], 17)
        self.assertEqual(s["rejected_requested_kwh"], 9)
        self.assertEqual(s["admitted_completion_rate"], 0.5)
        self.assertEqual(s["all_offer_completion_rate"], 2 / 6)
        self.assertEqual(s["rejection_rate"], 2 / 6)
        gain = 1 + 1.30625 + 2.6125
        grid = 20 / 19 + 1.375 + 2.75
        bill = (20 / 19 + 1.375) * 0.6 + 2.75 * 1.2
        self.assertAlmostEqual(s["admitted_fulfillment"], gain / 8)
        self.assertAlmostEqual(s["all_offer_fulfillment"], gain / 17)
        self.assertAlmostEqual(s["cost_per_battery_kwh"], bill / gain)
        self.assertAlmostEqual(s["effective_grid_price"], bill / grid)
        self.assertAlmostEqual(s["cumulative_reward"], -bill - 5 * (8 - gain))

    def test_at_or_above_target_and_zero_energy(self) -> None:
        cfg = SimulationConfig(duration_hours=0.5)
        offers = [offer("A", 0, 0), offer("B", 1, -2)]
        day = run_episode(ChargingStationEnv(cfg, offers, (0, 0)),
                          lambda state, public: 0)
        s = summarize(day)
        self.assertEqual(s["completed"], 2)
        self.assertEqual(s["all_offer_completion_rate"], 1)
        for key in ("admitted_fulfillment", "all_offer_fulfillment",
                    "effective_grid_price", "cost_per_battery_kwh"):
            self.assertIsNone(s[key])
        self.assertEqual([outcome(r) for r in day.sessions],
                         ["Completed", "Completed"])

    def test_selector_sees_only_public_inputs(self) -> None:
        cfg = SimulationConfig(duration_hours=0.5)
        calls = []

        def inspect(
            state: StationObservation, public: PublicStationInfo,
        ) -> int:
            self.assertIsInstance(state, StationObservation)
            self.assertIsInstance(public, PublicStationInfo)
            calls.append((state, public))
            return 0

        for seed, offers in ((42, []), (8, [offer("hidden", 1, 5)])):
            env = ChargingStationEnv(replace(cfg, random_seed=seed),
                                     offers, (0.3, 0.6))
            run_episode(env, inspect)
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0], calls[2])
        self.assertNotEqual(calls[1], calls[3])

    def test_above_cap_measurement_is_flagged(self) -> None:
        day = run_episode(example(), lambda state, public: 0)
        first, last = day.intervals
        altered = replace(first, info=replace(first.info, instantaneous_kw=12))
        invalid = replace(day, intervals=(altered, last))
        self.assertFalse(checks(invalid)["Shared grid capacity"])
        self.assertEqual(summarize(invalid)["capacity_violations"], 1)
        self.assertEqual(summarize(invalid)["max_excess_kw"], 1)
