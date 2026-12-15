"""Deadline priorities checked against hand cases and station meters."""

import unittest
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product

from check_policy_comparison import audit, urgency_steps, urgency_summary
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.policies import EDFPolicy, LSTPolicy, SchedulingPolicy
from ev_charging.policies._shared import battery_gains
from ev_charging.policies.lst import slack_order
from ev_charging.recording import checks, run_episode
from test_station_days import CASES


def policies() -> tuple[SchedulingPolicy, SchedulingPolicy]:
    """Exercise the common protocol in EDF, LST order."""
    return EDFPolicy(), LSTPolicy()


def fixture(
    *requests: tuple[float, int], size: int = 2,
    limits: tuple[float, ...] = (),
) -> ChargingStationEnv:
    """Set exact initial battery kWh using a power-of-two capacity."""
    cfg = replace(SimulationConfig.for_station(size), duration_hours=2)
    offers = [
        Vehicle(vehicle_id=str(size - i), capacity_kwh=64, initial_soc=0,
                target_soc=demand / 64, arrival_step=0, departure_step=h,
                max_power_kw=limits[i] if limits else 11, episode_intervals=8)
        for i, (demand, h) in enumerate(requests)
    ]
    return ChargingStationEnv(cfg, offers, (0.6,) * 8)


class DeadlineCases(unittest.TestCase):
    """Check IDs, physical execution, repeatability and immutable inputs."""

    def verify(
        self, env: ChargingStationEnv, edf: int, lst: int,
        gain: float = 2.6125,
    ) -> None:
        """Check both policies against a specified initial action and gain."""
        for policy, expected in zip(policies(), (edf, lst), strict=True):
            with self.subTest(policy=type(policy).__name__):
                state = env.reset()
                before = deepcopy((state, env.public_info))
                for _ in range(2):
                    index = policy.select_action(state, env.public_info)
                    self.assertEqual(index, expected)
                    self.assertTrue(state.action_mask[index])
                    policy.reset()
                self.assertEqual(before, (state, env.public_info))
                info = env.step_index(expected)[3]
                self.assertAlmostEqual(info.battery_gain_kwh, gain,
                                       delta=1e-12)

    def test_a_single_eligible(self) -> None:
        self.verify(fixture((20, 8)), 6, 6)

    def test_b_equal_demands(self) -> None:
        self.verify(fixture((5, 3), (5, 6)), 6, 6)

    def test_c_continuous_slack_disagrees_with_edf(self) -> None:
        env = fixture((3, 2), (7.5, 3))
        second, first = slack_order(env.observation, env.public_info)
        self.assertAlmostEqual(first[0], 0.212918660, delta=1e-9)
        self.assertAlmostEqual(second[0], 0.032296651, delta=1e-9)
        self.assertEqual([first[2], second[2]], [0, 1])
        self.verify(env, 6, 2)

    def test_d_more_negative_slack_first(self) -> None:
        env = fixture((3, 1), (20, 2))
        order = slack_order(env.observation, env.public_info)
        self.assertAlmostEqual(order[0][0], 0.5 - 20 / 10.45)
        self.assertLess(order[0][0], order[1][0])
        self.assertLess(order[1][0], 0)
        self.verify(env, 6, 2)
        day = run_episode(env, LSTPolicy().select_action)
        self.assertTrue(all(checks(day).values()))
        self.assertEqual(day.metrics.departed, 2)
        self.assertEqual(day.sessions[1].delivered_kwh, 5.225)

    def test_e_zero_slack(self) -> None:
        env = fixture((3, 2), (10.45, 4))
        order = slack_order(env.observation, env.public_info)
        self.assertEqual(order[0], (0, 4, 1))
        self.assertGreater(order[1][0], 0)
        self.verify(env, 6, 2)

    def test_f_discrete_maximum(self) -> None:
        env = fixture((5, 3), (3, 3), limits=(11, 7))
        order = slack_order(env.observation, env.public_info)
        self.assertEqual(order[0][2], 1)
        self.assertAlmostEqual(order[0][0], 0.75 - 3 / 5.225)
        self.assertFalse(env.action_mask[2])
        self.verify(env, 6, 4)

    def test_g_equal_departures(self) -> None:
        self.verify(fixture((3, 4), (8, 4)), 6, 2)

    def test_h_equal_slack_deadline_then_slot(self) -> None:
        env = fixture((10.45, 4), (5.225, 2))
        self.assertEqual(slack_order(env.observation, env.public_info),
                         [(0, 2, 1), (0, 4, 0)])
        self.verify(env, 2, 2)
        self.verify(fixture((5, 3), (5, 3)), 6, 6)

    def test_i_near_target_reservation(self) -> None:
        self.verify(fixture((1, 1), (15, 8)), 4, 4, 2.30625)
        self.verify(fixture((1, 1)), 3, 3, 1)

    def test_j_recompute_slack(self) -> None:
        env = fixture((5, 5), (6, 5))
        day = run_episode(env, LSTPolicy().select_action)
        self.assertEqual([r.action_index for r in day.intervals[:2]], [2, 6])
        self.assertEqual([slack_order(r.before, env.public_info)[0][2]
                          for r in day.intervals[:2]], [1, 0])

    def test_k_unchargeable_stays_until_deadline(self) -> None:
        env = fixture((7, 2), limits=(5,))
        self.assertEqual(slack_order(env.observation, env.public_info), [])
        self.verify(env, 0, 0, 0)
        for policy in policies():
            day = run_episode(env, policy.select_action)
            self.assertIsNotNone(day.intervals[1].before.slots[0])
            self.assertEqual(day.intervals[1].info.departure_shortage_kwh, 7)
            self.assertEqual(day.metrics.unmet_kwh, 7)
            self.assertEqual(day.metrics.departed, 1)
        self.verify(fixture((7, 2), (8, 3), limits=(5, 11)), 2, 2)

    def test_l_empty_satisfied_terminal(self) -> None:
        self.verify(fixture((0, 1), (5, 3)), 2, 2)
        for env in (fixture(), fixture((0, 1))):
            for policy in policies():
                day = run_episode(env, policy.select_action)
                self.assertTrue(all(i.action_index == 0
                                    for i in day.intervals))
                with self.assertRaises(RuntimeError):
                    policy.select_action(env.observation, env.public_info)


class DeadlineChecks(unittest.TestCase):
    """Independent enumeration, information boundaries and full days."""

    def test_no_demand_has_undefined_ceiling(self) -> None:
        env = fixture()
        day = run_episode(env, LSTPolicy().select_action)
        self.assertIsNone(audit(day, ())["fulfillment_upper_bound"])

    def test_urgency_counts_and_reversal(self) -> None:
        env = fixture((20, 2), (3, 3))
        day = run_episode(env, LSTPolicy().select_action)
        steps = urgency_steps(day, env.public_info)
        stats = urgency_summary(day, steps)
        self.assertEqual(stats["negative_steps"], 3)
        self.assertEqual(stats["mixed_steps"], 2)
        self.assertEqual(stats["negative_charged"], 3)
        self.assertEqual(stats["nonnegative_charged"], 0)
        self.assertEqual(stats["reversals"], 0)
        self.assertAlmostEqual(stats["negative_kwh"], 3 * 2.6125)
        env = fixture((5, 5), (6, 5))
        day = run_episode(env, LSTPolicy().select_action)
        steps = urgency_steps(day, env.public_info)
        self.assertEqual(steps[1]["priority_reversal"], 1)

    def test_near_equal_slack_is_strictly_ordered(self) -> None:
        env = fixture((5, 4), (5 + 1e-13, 4), (5 + 2e-13, 4), size=3)
        order = slack_order(env.observation, env.public_info)
        self.assertEqual([item[2] for item in order], [2, 1, 0])
        self.assertLess(order[-1][0] - order[0][0], 1e-12)
        index = LSTPolicy().select_action(env.observation, env.public_info)
        self.assertEqual(env.action_space[index], (0, 5.5, 11))

    def test_grid_cap_also_limits_individual_rate(self) -> None:
        cfg = SimulationConfig(duration_hours=2, grid_capacity_kw=10)
        vehicle = Vehicle(vehicle_id="A", capacity_kwh=40, initial_soc=0,
                          target_soc=0.25, arrival_step=0, departure_step=4,
                          max_power_kw=11, episode_intervals=8)
        env = ChargingStationEnv(cfg, [vehicle], (0,) * 8)
        slack = slack_order(env.observation, env.public_info)[0][0]
        self.assertAlmostEqual(slack, 1 - 10 / 5.225)

        for policy in policies():
            index = policy.select_action(env.observation, env.public_info)
            self.assertEqual(index, 1)

    def test_invalid_decision_fields(self) -> None:
        env = fixture((5, 2))
        state, public = env.observation, env.public_info
        for policy in policies():
            for bad in (replace(state, step=-1),
                        replace(state, feasible_actions=()),
                        replace(state, action_mask=(False,) * 9),
                        replace(state, slots=(replace(state.slots[0],
                                                      remaining_steps=0),
                                              None))):
                with self.assertRaises(ValueError):
                    policy.select_action(bad, public)
            for bad_info in (replace(public, step_hours=0),
                             replace(public, charging_efficiency=0),
                             replace(public, grid_capacity_kw=7)):
                with self.assertRaises(ValueError):
                    policy.select_action(state, bad_info)

    def test_prices_and_unseen_offers(self) -> None:
        cfg = replace(SimulationConfig.for_station(2), duration_hours=2)
        offers = [
            Vehicle(vehicle_id=str(i), capacity_kwh=40, initial_soc=0,
                    target_soc=0.5, arrival_step=start, departure_step=end,
                    max_power_kw=11, episode_intervals=8)
            for i, (start, end) in enumerate(((0, 2), (0, 1), (1, 4)))
        ]
        for policy in policies():
            selections = []
            for batch, price in ((offers[:2], 0), (offers, 0), (offers, 50)):
                env = ChargingStationEnv(cfg, batch, (price,) * 8)
                day = run_episode(env, policy.select_action)
                selections.append(day.intervals[0].action_index)
            self.assertEqual(selections, [2, 2, 2])

    def test_independent_metered_maxima(self) -> None:
        # Precompute priority from fixture inputs using exact rational
        # intervals. Execute every command, including masked commands.
        for n in (1, 2, 3):
            steps_left = (4, 2, 3)[:n]
            for demands in product((0, 1, 3, 6), repeat=n):
                env = fixture(*zip(demands, steps_left), size=n)
                outcomes = {}
                for i, action in enumerate(env.action_space):
                    state = env.reset()
                    try:
                        info = env.step_index(i)[3]
                    except ValueError:
                        self.assertFalse(state.action_mask[i])
                        continue
                    outcomes[i] = tuple(s.charge.battery_gain_kwh
                                        for s in info.slots)
                    predicted = battery_gains(state, env.public_info, action)
                    for x, y in zip(outcomes[i], predicted, strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-12)
                deadlines = sorted(range(n), key=steps_left.__getitem__)
                urgency = sorted(deadlines, key=lambda j: (
                    steps_left[j] - Fraction(80 * demands[j], 209)
                ))
                for policy, order in zip(policies(), (deadlines, urgency)):
                    winners = list(outcomes)
                    for slot in order:
                        maximum = max(outcomes[i][slot] for i in winners)
                        winners = [i for i in winners
                                   if outcomes[i][slot] == maximum]
                    expected = min(winners, key=lambda i: (
                        sum(env.action_space[i]), i,
                    ))
                    actual = policy.select_action(env.reset(), env.public_info)
                    self.assertEqual(actual, expected, (n, demands, order))

    def test_generated_replay_and_meters(self) -> None:
        for n, multiplier in CASES:
            cfg = SimulationConfig.for_station(n)
            model = ArrivalModel(demand_multiplier=multiplier)
            env = ChargingStationEnv(cfg, model.generate(cfg),
                                     generate_prices(cfg))
            for policy in policies():
                day = run_episode(env, policy.select_action)
                policy.reset()
                self.assertEqual(day, run_episode(env, policy.select_action))
                self.assertTrue(all(checks(day).values()))
                for row in day.intervals:
                    self.assertTrue(row.before.action_mask[row.action_index])
                    gains = battery_gains(row.before, env.public_info,
                                          row.action_kw)
                    for gain, slot in zip(gains, row.info.slots, strict=True):
                        self.assertAlmostEqual(gain,
                                               slot.charge.battery_gain_kwh,
                                               delta=1e-12)
