"""Reproducible full-day integration tests and printable verification runs."""

import unittest
from math import fsum

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv, StationStepInfo
from ev_charging.environment.tariffs import generate_prices


CASES = ((1, 1), (2, 1), (3, 1), (6, 1), (2, 3))


def replay(env: ChargingStationEnv) -> tuple[StationStepInfo, ...]:
    """Cycle through feasible positions by clock time for a test trace."""
    state = env.reset()
    trace = []
    for t in range(env.config.intervals_per_episode):
        options = state.feasible_actions
        action = options[t % len(options)]
        state, _, _, info = env.step(action)
        trace.append(info)
    return tuple(trace)


class StationDayTests(unittest.TestCase):
    """Check each generated episode at slot, vehicle and station levels."""

    def test_generated_days_and_replay(self) -> None:
        for size, multiplier in CASES:
            with self.subTest(size=size, multiplier=multiplier):
                config = SimulationConfig.for_station(size)
                sessions = ArrivalModel(
                    demand_multiplier=multiplier
                ).generate(config)
                prices = generate_prices(config)
                env = ChargingStationEnv(config, sessions, prices)
                trace = replay(env)
                self.assertTrue(env.terminated)
                self.assertEqual(len(trace), 96)
                self.assertEqual(env.observation.slots, (None,) * size)
                self.assertFalse(any(env.action_mask))
                self.check_meters(config, trace, prices)
                self.check_service(env, trace)
                self.assertEqual(
                    {v.vehicle_id for v in sessions},
                    {r.vehicle_id for r in env.session_results},
                )
                requested = fsum(v.requested_energy_kwh for v in sessions)
                totals = env.metrics
                self.assertAlmostEqual(
                    requested,
                    totals.admitted_requested_kwh
                    + totals.rejected_requested_kwh,
                )
                results = env.session_results
                self.assertEqual(replay(env), trace)
                self.assertEqual(env.session_results, results)
                self.assertEqual(env.metrics, totals)

    def check_meters(
        self, config: SimulationConfig, trace: tuple[StationStepInfo, ...],
        prices: tuple[float, ...],
    ) -> None:
        """Reconstruct station measurements from individual charging meters."""
        for t, info in enumerate(trace):
            requested = sum(s.requested_power_kw for s in info.slots)
            self.assertLessEqual(requested, config.grid_capacity_kw)
            self.assertLessEqual(info.instantaneous_kw, requested)
            self.assertLessEqual(
                info.average_kw, info.instantaneous_kw + 1e-12
            )
            self.assertAlmostEqual(
                info.average_kw, info.grid_energy_kwh / config.step_hours
            )
            self.assertEqual(info.instantaneous_kw, sum(
                s.requested_power_kw for s in info.slots
                if s.charge.charging_hours > 0
            ))
            self.assertAlmostEqual(
                info.electricity_cost, prices[t] * info.grid_energy_kwh
            )
            self.assertAlmostEqual(
                info.grid_energy_kwh, info.loss_kwh + info.battery_gain_kwh
            )
            for s in info.slots:
                self.assertIn(s.requested_power_kw, config.power_levels_kw)
                meter = s.charge
                self.assertLessEqual(meter.grid_energy_kwh,
                                     s.requested_power_kw * config.step_hours)
                self.assertAlmostEqual(
                    meter.grid_energy_kwh,
                    meter.loss_kwh + meter.battery_gain_kwh,
                )
                self.assertAlmostEqual(
                    meter.battery_gain_kwh,
                    config.charging_efficiency * meter.grid_energy_kwh,
                )

    def check_service(
        self, env: ChargingStationEnv, trace: tuple[StationStepInfo, ...],
    ) -> None:
        """Reconcile finalized records with independent interval sums."""
        m = env.metrics
        results = env.session_results
        admitted = [r for r in results if r.slot is not None]
        rejected = [r for r in results if r.slot is None]
        self.assertEqual(len(results), len({r.vehicle_id for r in results}))
        self.assertEqual(m.admitted, len(admitted))
        self.assertEqual(m.departed, m.admitted)
        self.assertEqual(m.rejected, len(rejected))
        self.assertEqual(m.completed,
                         sum(r.unmet_kwh <= 1e-12 for r in admitted))
        self.assertAlmostEqual(
            m.unmet_kwh, fsum(r.unmet_kwh for r in admitted)
        )
        self.assertAlmostEqual(m.rejected_requested_kwh,
                               fsum(r.requested_kwh for r in rejected))
        for r in results:
            readings = [
                (s.step, slot) for s in trace for slot in s.slots
                if slot.vehicle_id == r.vehicle_id
            ]
            ends = [t + 1 for t, slot in readings if slot.departed]
            expected_ends = [] if r.slot is None else [r.departure_step]
            self.assertEqual(ends, expected_ends)
            delivered = fsum(s.charge.battery_gain_kwh for _, s in readings)
            self.assertAlmostEqual(r.delivered_kwh, delivered)
            self.assertAlmostEqual(r.requested_kwh, delivered + r.unmet_kwh)
        self.assertAlmostEqual(
            m.grid_energy_kwh, m.battery_gain_kwh + m.loss_kwh
        )
        self.assertAlmostEqual(m.admitted_requested_kwh,
                               m.battery_gain_kwh + m.unmet_kwh)
        self.assertAlmostEqual(m.electricity_cost,
                               fsum(s.electricity_cost for s in trace))
        self.assertAlmostEqual(m.cumulative_reward, -m.electricity_cost
                               - env.config.shortage_penalty * m.unmet_kwh)
        self.assertEqual(m.peak_instantaneous_kw,
                         max(s.instantaneous_kw for s in trace))
        self.assertEqual(m.peak_average_kw, max(s.average_kw for s in trace))


def main() -> None:
    """Print seed-42 verification totals. Invalid commands abort the run."""
    for size, multiplier in CASES:
        config = SimulationConfig.for_station(size)
        model = ArrivalModel(demand_multiplier=multiplier)
        offers = model.generate(config)
        env = ChargingStationEnv(config, offers, generate_prices(config))
        trace = replay(env)
        simultaneous = sum(
            sum(s.charge.grid_energy_kwh > 0 for s in info.slots) >= 2
            for info in trace
        )
        # In these generated cases all vehicles support the full rating.
        # Reconstruct positive demand at the start, including final top-ups.
        contention = sum(
            sum(
                s.remaining_demand_kwh + s.charge.battery_gain_kwh > 0
                for s in info.slots
            ) * config.charger_power_limit_kw > config.grid_capacity_kw
            for info in trace
        )
        violations = sum(
            max(info.average_kw, info.instantaneous_kw,
                sum(s.requested_power_kw for s in info.slots))
            > config.grid_capacity_kw + 1e-12 for info in trace
        )
        print(f"N={size} m={multiplier} offers={len(offers)} "
              f"requested={fsum(v.requested_energy_kwh for v in offers):.6f} "
              f"simultaneous={simultaneous} contention={contention} "
              f"violations={violations}")
        print(env.metrics)


if __name__ == "__main__":
    main()
