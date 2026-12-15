"""Reference actions, metered exhaustive checks and public-history replay."""

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from check_policy_comparison import individual_bounds
from ev_charging.config import SimulationConfig
from ev_charging.demonstrate import export
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.policies import (
    FCFSPolicy, ImmediateChargingPolicy, SchedulingPolicy,
)
from ev_charging.policies._shared import battery_gains
from ev_charging.recording import checks, run_episode
from test_station import offer, station
from test_station_days import CASES


def policies() -> tuple[SchedulingPolicy, SchedulingPolicy]:
    """Use the common contract in Immediate, FCFS order."""
    return ImmediateChargingPolicy(), FCFSPolicy()


class ReferenceTests(unittest.TestCase):
    """Give both policies identical histories and inspect real meters."""

    def verify(
        self, env: ChargingStationEnv, ids: tuple[int, int],
        gains: tuple[float, float], *, second: bool = False,
    ) -> None:
        """Optionally hold the first interval idle to set exact demands."""
        cases = zip(policies(), ids, gains, strict=True)
        for policy, expected, total in cases:
            with self.subTest(policy=type(policy).__name__):
                state = env.reset()
                if second:
                    policy.select_action(state, env.public_info)
                    state = env.step_index(0)[0]
                original = deepcopy((state, env.public_info))
                index = policy.select_action(state, env.public_info)
                self.assertEqual(index, expected)
                self.assertEqual(policy.select_action(state, env.public_info),
                                 expected)
                self.assertEqual((state, env.public_info), original)
                self.assertTrue(state.action_mask[index])
                action = env.action_from_index(index)
                predicted = battery_gains(state, env.public_info, action)
                info = env.step_index(index)[3]
                self.assertAlmostEqual(info.battery_gain_kwh, total,
                                       delta=1e-12)
                for gain, meter in zip(predicted, info.slots, strict=True):
                    self.assertAlmostEqual(gain, meter.charge.battery_gain_kwh,
                                           delta=1e-12)

    def test_a_single(self) -> None:
        self.verify(station(1, offer("A", 20)), (2, 2), (2.6125, 2.6125))

    def test_b_balance_or_age(self) -> None:
        env = station(2, offer("older", 20, end=2), offer("new", 15, 1, 2))
        self.verify(env, (4, 6), (2.6125, 2.6125), second=True)

    def test_c_reversed_priority(self) -> None:
        env = station(2, offer("leaves"), offer("EV2", 15, end=2),
                      offer("EV1", 20, 1, 2))
        self.verify(env, (4, 2), (2.6125, 2.6125), second=True)

    def test_d_capped_gain(self) -> None:
        env = station(2, offer("old", 1, end=2), offer("new", 15, 1, 2))
        self.verify(env, (2, 4), (2.6125, 2.30625), second=True)
        self.assertEqual(battery_gains(env.reset(), env.public_info, (11, 0)),
                         (1, 0))
        state = env.step_index(0)[0]
        self.assertEqual(battery_gains(state, env.public_info, (5.5, 5.5)),
                         (1, 1.30625))

    def test_e_satisfied_survivor(self) -> None:
        env = station(2, offer("old", 0, end=2), offer("new", 20, 1, 2))
        self.verify(env, (2, 2), (2.6125, 2.6125), second=True)

    def test_f_vehicle_limit(self) -> None:
        env = station(1, offer("slow", 20, limit=5.5))
        self.verify(env, (1, 1), (1.30625, 1.30625))

    def test_g_admission_order_beats_id_and_urgency(self) -> None:
        env = station(2, offer("Z", 20, end=2), offer("A", 15))
        self.verify(env, (4, 6), (2.6125, 2.6125))

    def test_h_slot_reuse_in_recorded_episode(self) -> None:
        env = station(2, offer("first", 1), offer("older", 20, end=2),
                      offer("new", 20, 1, 2))
        day = run_episode(env, FCFSPolicy().select_action)
        self.assertEqual([r.action_index for r in day.intervals], [4, 2])
        self.assertEqual(day.intervals[0].info.admissions, ((0, "new"),))
        self.assertEqual(day.intervals[1].info.slots[1].vehicle_id, "older")
        self.assertEqual(day.intervals[1].info.battery_gain_kwh, 2.6125)
        day = run_episode(env, ImmediateChargingPolicy().select_action)
        self.assertEqual(day.intervals[1].action_index, 4)
        self.assertEqual(day.intervals[1].info.battery_gain_kwh, 2.6125)

    def test_i_empty_and_terminal(self) -> None:
        env = station(2)
        for policy in policies():
            day = run_episode(env, policy.select_action)
            self.assertEqual([r.action_index for r in day.intervals], [0, 0])
            with self.assertRaises(RuntimeError):
                policy.select_action(env.observation, env.public_info)

    def test_minimum_power_then_permanent_id(self) -> None:
        self.verify(station(1, offer("tiny", 1)), (1, 1), (1, 1))
        cfg = replace(SimulationConfig.for_station(2), grid_capacity_kw=5.5,
                      duration_hours=0.5)
        env = ChargingStationEnv(cfg, (offer("a"), offer("b")), (0, 0))
        self.verify(env, (1, 3), (1.30625, 1.30625))

    def test_near_tie_and_tiny_positive_gain(self) -> None:
        env = station(2, offer("a", 1.30625 - 1e-13), offer("b", 8))
        self.verify(env, (4, 4), (2.6125, 2.6125))
        self.verify(station(1, offer("tiny", 1e-13)), (1, 1), (1e-13, 1e-13))


class IndependentChecks(unittest.TestCase):
    """Use station execution as an oracle independent of the policies."""

    def test_bound_uses_discrete_limit_and_excludes_rejections(self) -> None:
        offers = (offer("slow", 5, end=2, limit=8), offer("rejected", 20))
        for cap, expected in ((11, 5 - 2 * 1.30625), (5, 5)):
            cfg = SimulationConfig(duration_hours=0.5, grid_capacity_kw=cap)
            env = ChargingStationEnv(cfg, offers, (1, 1))
            day = run_episode(env, ImmediateChargingPolicy().select_action)
            count, bound = individual_bounds(day, offers)
            self.assertEqual(count, 1)
            self.assertAlmostEqual(bound, expected)
            self.assertAlmostEqual(day.metrics.unmet_kwh, expected)

    def test_policy_report_labels(self) -> None:
        day = run_episode(station(1), FCFSPolicy().select_action)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            export(day, path, policy_name="FCFS <example>")
            meta = json.loads((path / "metadata.json").read_text())
            html = (path / "report.html").read_text()
        self.assertEqual(meta["selector"], "FCFS <example>")
        self.assertIsNone(meta["action_seed"])
        self.assertIn("FCFS &lt;example&gt;", html)
        self.assertNotIn("Manual commands", html)

    def test_fcfs_order_survives_multiple_replacements(self) -> None:
        # At step two the oldest vehicle is in slot 2, followed by 1 and 0.
        cfg = replace(SimulationConfig.for_station(3), duration_hours=0.75)
        offers = (
            offer("a", end=2), offer("b"), offer("c", 20, end=3),
            offer("d", 20, 1, 3), offer("e", 20, 2, 3),
        )
        env = ChargingStationEnv(cfg, offers, (1, 1, 1))
        day = run_episode(env, FCFSPolicy().select_action)
        self.assertEqual(day.intervals[-1].action_kw, (0, 5.5, 11))

    def test_all_small_commands_against_actual_delivery(self) -> None:
        # The demands and default gains below are integer multiples of
        # 1/160 kWh. Exact integer comparisons avoid policy tie tolerances.
        for n in (1, 2, 3):
            for demands in product((0, 1, 2, 20), repeat=n):
                env = station(n, *(offer(str(i), d)
                                   for i, d in enumerate(demands)))
                outcomes = {}
                for index, action in enumerate(env.action_space):
                    state = env.reset()
                    try:
                        info = env.step_index(index)[3]
                    except ValueError:
                        self.assertFalse(state.action_mask[index])
                        continue
                    actual = tuple(s.charge.battery_gain_kwh
                                   for s in info.slots)
                    predicted = battery_gains(state, env.public_info, action)
                    for a, b in zip(actual, predicted, strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-12)
                    outcomes[index] = tuple(round(x * 160) for x in actual)
                state = env.reset()
                # For fixed total, minimum pairwise disparity is equivalent
                # to minimum sum of squares. Compare metered gains only.
                throughput = max(map(sum, outcomes.values()))
                finalists = [i for i, v in outcomes.items()
                             if sum(v) == throughput]
                balanced = min(finalists, key=lambda i: (
                    sum((x - y)**2 for x in outcomes[i] for y in outcomes[i]),
                    sum(env.action_space[i]), i,
                ))
                # Simultaneous admission order is 0..n-1. Eliminate every
                # command beaten at the first unequal metered coordinate.
                oldest = max(outcomes.values())
                fcfs = min((i for i, v in outcomes.items() if v == oldest),
                           key=lambda i: (sum(env.action_space[i]), i))
                for p, expected in zip(policies(), (balanced, fcfs)):
                    self.assertEqual(p.select_action(state, env.public_info),
                                     expected, (demands, type(p).__name__))

    def test_fcfs_requires_contiguous_history_and_reset(self) -> None:
        cfg = SimulationConfig(duration_hours=1)
        env = ChargingStationEnv(cfg, (), (1,) * 4)
        p = FCFSPolicy()
        initial = env.observation
        one = env.step_index(0)[0]
        two = env.step_index(0)[0]
        with self.assertRaises(ValueError):
            p.select_action(one, env.public_info)
        p.select_action(initial, env.public_info)
        with self.assertRaises(ValueError):
            p.select_action(two, env.public_info)
        p.select_action(one, env.public_info)
        with self.assertRaises(ValueError):
            p.select_action(initial, env.public_info)
        p.reset()
        self.assertEqual(p.select_action(initial, env.public_info), 0)

    def test_bad_input_does_not_change_history(self) -> None:
        env = station(1, offer("old", end=2))
        state = env.observation
        for policy in policies():
            for bad in (replace(state, action_mask=()),
                        replace(state, price_per_kwh=None),
                        replace(state, feasible_actions=()),
                        replace(state, slots=(replace(state.slots[0],
                                                      remaining_steps=0),))):
                with self.assertRaises(ValueError):
                    policy.select_action(bad, env.public_info)
            self.assertEqual(policy.select_action(state, env.public_info), 2)

    def test_prices_and_future_arrivals_do_not_change_decision(self) -> None:
        first = station(2, offer("a"), offer("b"))
        other = ChargingStationEnv(
            first.config, (offer("a"), offer("b"), offer("future", 8, 1, 2)),
            (100, 0),
        )
        for policy in policies():
            a = run_episode(first, policy.select_action)
            policy.reset()
            b = run_episode(other, policy.select_action)
            self.assertEqual(a.intervals[0].action_index,
                             b.intervals[0].action_index)
            self.assertNotEqual(a.intervals[0].reward, b.intervals[0].reward)
            self.assertNotEqual(a.intervals[1].before.slots,
                                b.intervals[1].before.slots)

    def test_all_station_days_and_independent_resets(self) -> None:
        for policy in policies():
            for size, multiplier in CASES:
                cfg = SimulationConfig.for_station(size)
                model = ArrivalModel(demand_multiplier=multiplier)
                offers = model.generate(cfg)
                env = ChargingStationEnv(cfg, offers, generate_prices(cfg))
                policy.reset()
                day = run_episode(env, policy.select_action)
                self.assertTrue(all(checks(day).values()))
                for row in day.intervals:
                    self.assertTrue(row.before.action_mask[row.action_index])
                    self.assertLessEqual(row.requested_kw,
                                         cfg.grid_capacity_kw)
                    gains = battery_gains(row.before, env.public_info,
                                          row.action_kw)
                    for g, slot in zip(gains, row.info.slots, strict=True):
                        self.assertAlmostEqual(g, slot.charge.battery_gain_kwh,
                                               delta=1e-12)
                policy.reset()
                self.assertEqual(day, run_episode(env, policy.select_action))
