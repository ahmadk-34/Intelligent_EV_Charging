"""Hand calculations, exact allocation oracles and metered price decisions."""

import unittest
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import inf, nan

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    ChargingStationEnv, PublicStationInfo,
)
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.policies import PriceAwarePolicy, SchedulingPolicy
from ev_charging.policies._shared import battery_gains
from ev_charging.policies.price_aware import (
    FutureWindow, action_score, future_windows,
)
from ev_charging.recording import checks, run_episode
from price_diagnostics import decision_rows, fixture, tariff_rows
from test_station_days import CASES


def objectives(env: ChargingStationEnv) -> dict[int, float]:
    """Read positive estimated costs by permanent ID for hand comparisons."""
    state, public = env.observation, env.public_info
    windows = future_windows(state, public)
    return {i: -action_score(state, public, windows, a)[0]
            for i, a in enumerate(env.action_space) if state.action_mask[i]}


def exact_cost(
    prices: tuple[Fraction, ...], residual: Fraction, penalty: Fraction,
) -> Fraction:
    """Enumerate vertices on the half-kWh lattice with 1 kWh step caps."""
    return min(
        sum(p * x for p, x in zip(prices, amounts))
        + penalty * (residual - sum(amounts))
        for amounts in product((0, Fraction(1, 2), 1), repeat=len(prices))
        if sum(amounts) <= residual
    )


class EconomicCases(unittest.TestCase):
    """Check the twelve specified price, deadline and service examples."""

    def setUp(self) -> None:
        self.policy: SchedulingPolicy = PriceAwarePolicy()

    def choose(self, env: ChargingStationEnv) -> int:
        """Select through the public protocol and verify the live mask."""
        index = self.policy.select_action(env.observation, env.public_info)
        self.assertTrue(env.action_mask[index])
        return index

    def test_a_postpone(self) -> None:
        env = fixture((1.2, 0.3), 2.6125)
        for i, cost in enumerate((0.825, 2.0625, 3.30)):
            self.assertAlmostEqual(objectives(env)[i], cost)
        day = run_episode(env, self.policy.select_action)
        self.assertEqual([r.action_index for r in day.intervals], [0, 2])
        self.assertEqual(day.metrics.completed, 1)
        self.assertAlmostEqual(day.metrics.electricity_cost, 0.825)

    def test_b_charge_now(self) -> None:
        env = fixture((0.3, 1.2), 2.6125)
        self.assertEqual(self.choose(env), 2)
        self.assertAlmostEqual(env.step_index(2)[3].electricity_cost, 0.825)

    def test_c_cannot_postpone(self) -> None:
        env = fixture((1.2, 0.3), 5.225)
        self.assertEqual(self.choose(env), 2)
        self.assertAlmostEqual(objectives(env)[2], 4.125)

    def test_d_final_reward(self) -> None:
        env = fixture((0.6,), 3)
        self.assertEqual(self.choose(env), 2)
        j = objectives(env)[2]
        _, reward, done, info = env.step_index(2)
        self.assertTrue(done)
        self.assertAlmostEqual(info.battery_gain_kwh, 2.6125)
        self.assertAlmostEqual(info.electricity_cost, 1.65)
        self.assertAlmostEqual(info.departure_shortage_kwh, 0.3875)
        self.assertAlmostEqual(info.shortage_penalty, 1.9375)
        self.assertAlmostEqual(j, 3.5875)
        self.assertAlmostEqual(j, -reward)

    def test_e_partial_delivery(self) -> None:
        env = fixture((0.6,), 1)
        self.assertEqual(self.choose(env), 1)
        costs = objectives(env)
        self.assertEqual(costs[1], costs[2])
        self.assertAlmostEqual(costs[1], 0.6 / 0.95)

    def test_f_equal_tariffs_and_balancing(self) -> None:
        self.assertEqual(self.choose(fixture((0.6, 0.6), 2.6125)), 2)
        self.assertEqual(self.choose(fixture((0.6, 0.6), 3, 3)), 4)
        cfg = replace(SimulationConfig.for_station(2), grid_capacity_kw=5.5)
        self.assertEqual(self.choose(fixture((0.6,), 3, 3, config=cfg)), 1)

    def test_g_discrete_limit(self) -> None:
        env = fixture((1.2, 0.3), 2.6125, limit=7)
        window = future_windows(env.observation, env.public_info)[0]
        self.assertAlmostEqual(window.limit_kwh, 1.30625)
        self.assertEqual(self.choose(env), 1)
        self.assertAlmostEqual(objectives(env)[1], 2.0625)

    def test_h_economic_shortage_and_equality(self) -> None:
        env = fixture((6,), 2.6125)
        self.assertEqual(self.choose(env), 0)
        self.assertAlmostEqual(objectives(env)[0], 13.0625)
        self.assertEqual(self.choose(fixture((4.75,), 2.6125)), 2)
        env = fixture((6, 4.75, 6, 4.75), 6)
        window = future_windows(env.observation, env.public_info)[0]
        self.assertEqual([k for k, _, _ in window.allocations(6)], [1, 3])
        self.assertAlmostEqual(window.estimate(6), 30)

    def test_i_zero_feasible_power(self) -> None:
        env = fixture((0.6, 0), 3, limit=5)
        self.assertEqual(self.choose(env), 0)
        self.assertEqual(objectives(env), {0: 15})
        day = run_episode(env, self.policy.select_action)
        self.assertEqual(day.metrics.unmet_kwh, 3)

    def test_j_competition_and_executable_witness(self) -> None:
        env = fixture((1.2, 0.3), 2.6125, 2.6125)
        self.assertAlmostEqual(objectives(env)[0], 1.65)
        day = run_episode(env, self.policy.select_action)
        self.assertEqual([r.action_index for r in day.intervals], [0, 4])
        self.assertAlmostEqual(day.metrics.unmet_kwh, 2.6125)
        self.assertAlmostEqual(day.metrics.cumulative_reward, -13.8875)
        actions = iter((6, 2))
        witness = run_episode(env, lambda state, public: next(actions))
        self.assertEqual(witness.metrics.completed, 2)
        self.assertAlmostEqual(witness.metrics.battery_gain_kwh, 5.225)
        self.assertAlmostEqual(witness.metrics.electricity_cost, 4.125)

    def test_k_custom_configuration(self) -> None:
        cfg = SimulationConfig(step_minutes=30, charging_efficiency=0.8,
                               power_levels_kw=(0, 2, 4), grid_capacity_kw=4,
                               charger_power_limit_kw=4, shortage_penalty=0.75)
        env = fixture((0.8, 0.4), 2.4, config=cfg)
        self.assertEqual(env.public_info.shortage_penalty, 0.75)
        self.assertEqual(self.choose(env), 0)
        self.assertAlmostEqual(objectives(env)[0], 1.4)
        day = run_episode(env, self.policy.select_action)
        self.assertAlmostEqual(day.metrics.battery_gain_kwh, 1.6)
        self.assertAlmostEqual(day.metrics.cumulative_reward, -1.4)

    def test_l_empty_satisfied_terminal_and_exclusive_deadline(self) -> None:
        for env in (fixture((0,)), fixture((0,), 0)):
            self.assertEqual(self.choose(env), 0)
            env.step_index(0)
            with self.assertRaises(RuntimeError):
                self.policy.select_action(env.observation, env.public_info)
        env = fixture((1.2, 0.6, 0.0), 3, end=2)
        window = future_windows(env.observation, env.public_info)[0]
        self.assertEqual(window.opportunities, ((0.6 / 0.95, 1),))
        self.assertEqual(window.estimate(0), 0)
        env.step_index(0)
        final = future_windows(env.observation, env.public_info)[0]
        self.assertEqual(final.opportunities, ())
        self.assertEqual(self.choose(env), 2)


class PriceChecks(unittest.TestCase):
    """Independent exact pricing checks and public replay invariants."""

    def test_tariff_metering_and_empty_denominators(self) -> None:
        env = fixture((0.3, 1.2), 1)
        day = run_episode(env, PriceAwarePolicy().select_action)
        low, high = tariff_rows(day)
        self.assertAlmostEqual(low["grid_kwh"], 1 / 0.95)
        self.assertEqual(low["battery_kwh"], 1)
        self.assertEqual(low["grid_fraction"], 1)
        self.assertIsNone(high["cu_per_grid_kwh"])
        empty = run_episode(fixture((0.3,)), PriceAwarePolicy().select_action)
        self.assertIsNone(tariff_rows(empty)[0]["grid_fraction"])

    def test_relaxed_collision_diagnostic(self) -> None:
        env = fixture((1.2, 0.3), 2.6125, 2.6125)
        day = run_episode(env, PriceAwarePolicy().select_action)
        first, last = decision_rows(day, env.public_info)
        self.assertEqual(first["unused_reserved_kw"], 11)
        self.assertEqual(first["overloaded_future_steps"], "[1]")
        self.assertAlmostEqual(first["estimated_cu"], 1.65)
        self.assertEqual(last["overloaded_future_steps"], "[]")

    def test_exact_relaxed_vertices(self) -> None:
        for h in range(4):
            for costs in product((0, 1, 3), repeat=h):
                prices = tuple(map(Fraction, costs))
                window = FutureWindow(1, tuple(sorted(
                    (float(p), k) for k, p in enumerate(prices)
                )), 2)
                for half_units in range(9):
                    r = Fraction(half_units, 2)
                    self.assertEqual(window.estimate(float(r)),
                                     exact_cost(prices, r, Fraction(2)))

    def test_exhaustive_metered_action_objectives(self) -> None:
        # Half-hour steps at 50% efficiency, q = 1. All vertex coordinates
        # lie on the half-kWh lattice by construction.
        for n in (1, 2, 3):
            cfg = SimulationConfig(
                num_chargers=n, step_minutes=30, charging_efficiency=0.5,
                power_levels_kw=(0, 2, 4), grid_capacity_kw=4,
                charger_power_limit_kw=4, shortage_penalty=2,
            )
            for demands in product((0, 0.5, 1.5, 2.5), repeat=n):
                for tariffs in ((0.5, 0, 1.5), (1.5, 1, 0.5), (0, 1, 1)):
                    env = fixture(tariffs, *demands, config=cfg)
                    costs = objectives(env)
                    scores = {}
                    for i, action in enumerate(env.action_space):
                        env.reset()
                        try:
                            info = env.step_index(i)[3]
                        except ValueError:
                            self.assertNotIn(i, costs)
                            continue
                        gains = [Fraction(s.charge.battery_gain_kwh)
                                 for s in info.slots]
                        prices = tuple(2 * Fraction(p) for p in tariffs[1:])
                        j = Fraction(info.electricity_cost) + sum(
                            exact_cost(prices, Fraction(d) - g, Fraction(2))
                            for d, g in zip(demands, gains, strict=True)
                        )
                        self.assertEqual(costs[i], j)
                        scores[i] = (j, -sum(gains), sum(g * g for g in gains),
                                     sum(action), i)
                    selected = PriceAwarePolicy().select_action(
                        env.reset(), env.public_info,
                    )
                    self.assertEqual(selected, min(scores, key=scores.get))

    def test_zero_penalty_and_prices(self) -> None:
        cfg = SimulationConfig(shortage_penalty=0)
        for price, index in ((0, 2), (0.01, 0)):
            env = fixture((price, 0), 3, config=cfg)
            day = run_episode(env, PriceAwarePolicy().select_action)
            self.assertEqual(day.intervals[0].action_index, index)
            self.assertEqual(day.metrics.cumulative_reward, 0)

    def test_invalid_inputs_and_legacy_public_constructor(self) -> None:
        env = fixture((1, 2), 3)
        state, p = env.observation, env.public_info
        legacy = PublicStationInfo(
            p.prices_per_kwh, p.action_space, p.step_hours,
            p.charging_efficiency, p.charger_power_limit_kw,
            p.grid_capacity_kw,
        )
        self.assertEqual(legacy, p)
        for bad in (replace(p, shortage_penalty=-1),
                    replace(p, shortage_penalty=nan),
                    replace(p, prices_per_kwh=(1, inf)),
                    replace(p, charging_efficiency=0)):
            with self.assertRaises(ValueError):
                PriceAwarePolicy().select_action(state, bad)
        with self.assertRaises(ValueError):
            PriceAwarePolicy().select_action(replace(state, action_mask=()), p)

    def test_hidden_arrivals_immutability_and_reset(self) -> None:
        cfg = SimulationConfig(duration_hours=0.5)
        present = Vehicle(vehicle_id="A", capacity_kwh=40, initial_soc=0,
                          target_soc=0.05, arrival_step=0, departure_step=2,
                          max_power_kw=11, episode_intervals=2)
        future = replace(present, vehicle_id="B", arrival_step=1,
                         episode_intervals=2)
        policy = PriceAwarePolicy()
        snapshots = []
        for offers in ([present], [present, future]):
            env = ChargingStationEnv(cfg, offers, (1, 0.3))
            inputs = env.observation, env.public_info
            before = deepcopy(inputs)
            policy.reset()
            snapshots.append((inputs, policy.select_action(*inputs)))
            self.assertEqual(inputs, before)
        self.assertEqual(snapshots[0], snapshots[1])

    def test_generated_days_and_current_cost(self) -> None:
        for n, multiplier in CASES:
            cfg = SimulationConfig.for_station(n)
            model = ArrivalModel(demand_multiplier=multiplier)
            env = ChargingStationEnv(cfg, model.generate(cfg),
                                     generate_prices(cfg))
            policy = PriceAwarePolicy()
            day = run_episode(env, policy.select_action)
            policy.reset()
            self.assertEqual(day, run_episode(env, policy.select_action))
            self.assertTrue(all(checks(day).values()))
            for row in day.intervals:
                self.assertTrue(row.before.action_mask[row.action_index])
                gains = battery_gains(row.before, env.public_info,
                                      row.action_kw)
                expected = (row.info.price_per_kwh * sum(gains)
                            / cfg.charging_efficiency)
                self.assertAlmostEqual(expected, row.info.electricity_cost,
                                       delta=1e-12)
