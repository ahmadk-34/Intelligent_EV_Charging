"""Hand-calculated and adversarial checks of the station transition."""

import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
from itertools import product
from math import inf, nan

from ev_charging.config import SimulationConfig
from ev_charging.environment.single_charger import SingleChargerEnv
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.vehicle import Vehicle


def offer(
    name: str, demand: float = 3, start: int = 0, end: int = 1,
    limit: float = 11,
) -> Vehicle:
    """Use a 64 kWh battery for exactly representable integer demands."""
    return Vehicle(
        vehicle_id=name, capacity_kwh=64, initial_soc=(32 - demand) / 64,
        target_soc=0.5, arrival_step=start, departure_step=end,
        max_power_kw=limit, episode_intervals=96,
    )


def station(size: int, *vehicles: Vehicle) -> ChargingStationEnv:
    """Build a short test with the approved station cap and flat price."""
    config = replace(SimulationConfig.for_station(size), duration_hours=0.5)
    return ChargingStationEnv(config, vehicles, (0.60, 0.60))


class JointActionTests(unittest.TestCase):
    """Stable action identities, independent masks and atomic validation."""

    def test_a_integer_enumeration(self) -> None:
        for n, budget, expected in ((1, 2, 3), (2, 2, 6), (3, 3, 17),
                                    (6, 6, 435)):
            with self.subTest(n=n):
                env = station(n, *(offer(str(i)) for i in range(n)))
                digits = list(product(range(3), repeat=n))
                legal = tuple(sum(d) <= budget for d in digits)
                self.assertEqual(sum(legal), expected)
                self.assertEqual(len(env.action_space), 3 ** n)
                self.assertEqual(env.action_mask, legal)
                self.assertEqual(len(env.feasible_actions), expected)
                for i, action in enumerate(env.action_space):
                    self.assertEqual(action, tuple(x * 5.5 for x in digits[i]))

    def test_indices_survive_occupancy_and_reset(self) -> None:
        env = station(2, offer("A"), offer("B", start=1, end=2))
        actions = env.action_space
        self.assertEqual(actions[6], (11, 0))
        self.assertEqual(env.feasible_actions, ((0, 0), (5.5, 0), (11, 0)))
        self.assertTrue(env.action_mask[6])
        env.step((0, 0))
        self.assertTrue(env.action_mask[6])
        env.step((11, 0))
        self.assertFalse(any(env.action_mask))
        self.assertEqual(len(env.action_mask), 9)
        env.reset()
        self.assertEqual(actions, env.action_space)
        self.assertTrue(env.action_mask[6])

    def test_vehicle_limit_empty_and_satisfied_slots(self) -> None:
        env = station(3, offer("A", limit=6), offer("B", demand=0))
        self.assertEqual(env.feasible_actions, ((0, 0, 0), (5.5, 0, 0)))
        self.assertEqual(env.observation.slots[0].power_limit_kw, 6)
        self.assertIsNotNone(env.observation.slots[1])
        self.assertIsNone(env.observation.slots[2])
        for action in ((11, 0, 0), (5.5, 5.5, 0), (5.5, 0, 5.5)):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.current_step, 0)

    def test_custom_levels_and_charger_rating(self) -> None:
        config = SimulationConfig(
            num_chargers=2, grid_capacity_kw=6, charger_power_limit_kw=4,
            power_levels_kw=(0, 2, 4),
        )
        env = ChargingStationEnv(config, (offer("A"), offer("B")), [1] * 96)
        self.assertEqual(env.observation.slots[0].power_limit_kw, 4)
        self.assertEqual(len(env.feasible_actions), 8)
        self.assertNotIn((4, 4), env.feasible_actions)
        self.assertIn((2, 4), env.feasible_actions)
        with self.assertRaises(ValueError):
            env.step((0, 5.5))

    def test_d_atomic_rejection_and_future_events(self) -> None:
        offers = [offer(str(i), demand=1, end=2) for i in range(6)]
        offers.append(offer("overflow", start=1, end=2))
        env = station(6, *offers)
        control = station(6, *offers)
        for action in (
            (11,) * 6, (11,) * 4 + (0, 0), (), (0,) * 5, (0,) * 7,
            [0] * 6, None, 11,
        ):
            with self.subTest(action=action), self.assertRaises(ValueError):
                env.step(action)
            self.assertEqual(env.observation, control.observation)
            self.assertEqual(env.metrics, control.metrics)
            self.assertEqual(env.session_results, ())
        for action in ((11, 11, 11, 0, 0, 0), (0, 0, 0, 11, 11, 11)):
            self.assertEqual(env.step(action), control.step(action))
        self.assertEqual(env.metrics, control.metrics)
        self.assertEqual(env.session_results, control.session_results)
        self.assertEqual(env.metrics.rejected, 1)

    def test_invalid_final_component_after_partial_delivery(self) -> None:
        offers = [offer("A", end=2), offer("B", end=2)]
        env = station(2, *offers)
        control = station(2, *offers)
        for instance in (env, control):
            instance.step((5.5, 0))
        for bad in (nan, inf, -inf, -1, 5.50001, False, "0", None, 12):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                env.step((5.5, bad))
            self.assertEqual(env.current_step, 1)
            self.assertEqual(env.metrics, control.metrics)
            self.assertEqual(env.observation, control.observation)
        self.assertEqual(env.step((5.5, 5.5)), control.step((5.5, 5.5)))

    def test_cap_applies_even_to_tiny_top_ups(self) -> None:
        env = station(2, offer("A", 1), offer("B", 1))
        self.assertNotIn((11, 11), env.feasible_actions)
        with self.assertRaises(ValueError):
            env.step((11, 11))
        self.assertEqual(env.step((5.5, 5.5))[3].battery_gain_kwh, 2)


class StationTransitionTests(unittest.TestCase):
    """Check exact examples and boundary events against the approved MDP."""

    def test_b_reference_transition(self) -> None:
        env = station(3, offer("A"), offer("B", 20, end=2),
                      offer("C", 15, end=2))
        obs, reward, done, info = env.step((11, 5.5, 0))
        self.assertFalse(done)
        self.assertIsNone(obs.slots[0])
        self.assertAlmostEqual(obs.slots[1].remaining_demand_kwh, 18.69375)
        self.assertEqual(obs.slots[2].remaining_demand_kwh, 15)
        self.assertEqual(info.instantaneous_kw, 16.5)
        self.assertEqual(info.average_kw, 16.5)
        self.assertEqual(info.grid_energy_kwh, 4.125)
        for actual, expected in (
            (info.battery_gain_kwh, 3.91875), (info.loss_kwh, 0.20625),
            (info.electricity_cost, 2.475),
            (info.departure_shortage_kwh, 0.3875),
            (info.shortage_penalty, 1.9375), (reward, -4.4125),
        ):
            self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_c_exact_early_completion_and_no_reallocation(self) -> None:
        env = station(3, offer("A", 1), offer("B"))
        _, reward, _, info = env.step((11, 5.5, 0))
        first, second, empty = info.slots
        self.assertTrue(first.departed and second.departed)
        self.assertIsNone(empty.vehicle_id)
        self.assertEqual(empty.charge.grid_energy_kwh, 0)
        self.assertEqual(first.remaining_demand_kwh, 0)
        self.assertEqual(info.instantaneous_kw, 16.5)
        for actual, exact in (
            (first.charge.grid_energy_kwh, Fraction(20, 19)),
            (second.charge.grid_energy_kwh, Fraction(11, 8)),
            (info.grid_energy_kwh, Fraction(369, 152)),
            (info.battery_gain_kwh, Fraction(369, 160)),
            (info.loss_kwh, Fraction(369, 3040)),
            (second.remaining_demand_kwh, Fraction(271, 160)),
            (info.departure_shortage_kwh, Fraction(271, 160)),
            (info.average_kw, Fraction(369, 38)),
            (info.electricity_cost, Fraction(1107, 760)),
            (info.shortage_penalty, Fraction(271, 32)),
            (reward, Fraction(-30173, 3040)),
        ):
            self.assertAlmostEqual(actual, float(exact), delta=1e-12)
        self.assertEqual(env.metrics.completed, 1)
        self.assertEqual(env.metrics.departed, 2)
        self.assertEqual(env.step((0, 0, 0))[1], 0)

    def test_e_departures_before_ordered_admissions(self) -> None:
        env = station(
            3, offer("A", 2), offer("B", 1, end=2), offer("C", 4),
            offer("Z", 1, 1, 2), offer("D", 1, 1, 2), offer("X", 7, 1, 2),
        )
        obs, reward, _, info = env.step((0, 11, 0))
        self.assertEqual(info.admissions, ((0, "Z"), (2, "D")))
        self.assertEqual(info.rejected_ids, ("X",))
        self.assertEqual(info.departure_shortage_kwh, 6)
        self.assertEqual(info.shortage_penalty, 30)
        self.assertAlmostEqual(reward, -30 - 12 / 19)
        self.assertEqual(obs.slots[1].remaining_demand_kwh, 0)
        self.assertEqual(env.metrics.completed, 0)
        self.assertEqual(env.metrics.rejected_requested_kwh, 7)
        with self.assertRaises(ValueError):
            env.step((0, 5.5, 0))
        _, _, done, last = env.step((5.5, 0, 5.5))
        self.assertTrue(done)
        self.assertEqual(tuple(s.vehicle_id for s in last.slots),
                         ("Z", "B", "D"))
        self.assertEqual(last.shortage_penalty, 0)
        self.assertEqual(env.metrics.unmet_kwh, 6)
        self.assertEqual(env.metrics.completed, 3)
        self.assertEqual(env.metrics.departed, 5)
        self.assertEqual([r.unmet_kwh for r in env.session_results],
                         [2, 4, 7, 0, 0, 0])

    def test_final_interval_and_terminal_state(self) -> None:
        env = station(2, offer("A", 4, 1, 2), offer("B", 4, 1, 2))
        self.assertEqual(env.feasible_actions, ((0, 0),))
        env.step((0, 0))
        obs, reward, done, info = env.step((5.5, 5.5))
        self.assertTrue(done)
        self.assertAlmostEqual(info.battery_gain_kwh, 2.6125)
        self.assertAlmostEqual(info.departure_shortage_kwh, 5.3875)
        self.assertAlmostEqual(reward, -1.65 - 5 * 5.3875)
        self.assertEqual(obs.slots, (None, None))
        self.assertIsNone(obs.price_per_kwh)
        self.assertEqual(obs.feasible_actions, ())
        self.assertFalse(any(obs.action_mask))
        before = env.metrics
        with self.assertRaises(RuntimeError):
            env.step((0, 0))
        self.assertEqual(env.metrics, before)

    def test_immutable_snapshots_and_hidden_future(self) -> None:
        env = station(2, offer("A"), offer("B", start=1, end=2))
        obs = env.observation
        self.assertEqual(obs, station(2, offer("A")).observation)
        totals = env.metrics
        with self.assertRaises(FrozenInstanceError):
            obs.step = 10
        with self.assertRaises(FrozenInstanceError):
            obs.slots[0].current_soc = 1
        with self.assertRaises(FrozenInstanceError):
            totals.admitted = 42
        env.step((11, 0))
        self.assertEqual(obs.slots[0].remaining_demand_kwh, 3)
        self.assertEqual(totals.admitted, 1)
        with self.assertRaises(FrozenInstanceError):
            env.session_results[0].slot = 1

    def test_admission_independent_of_delivery_and_reset(self) -> None:
        env = station(2, offer("A", 1, end=2), offer("B", end=2),
                      offer("X"), offer("Y", start=1, end=2))
        initial = env.reset()
        self.assertEqual(env.session_results[0].vehicle_id, "X")
        env.step((11, 0))
        self.assertEqual(env.reset(), initial)
        placements = []
        for power in (0, 11):
            env.reset()
            env.step((power, 0))
            env.step((0, 0))
            placements.append({r.vehicle_id: r.slot
                               for r in env.session_results})
        self.assertEqual(placements[0], placements[1])
        self.assertEqual(placements[0], {"A": 0, "B": 1, "X": None, "Y": None})

    def test_single_point_scalar_compatibility(self) -> None:
        config = SimulationConfig(duration_hours=0.5, discount_factor=0.5)
        offers = (offer("A", 1), offer("B", 3, 1, 2), offer("C", 1, 1, 2))
        scalar = SingleChargerEnv(config, offers, (0.3, 1.2))
        joint = ChargingStationEnv(config, offers, (0.3, 1.2))
        rewards = []
        for power in (11, 5.5):
            a, ra, da, ia = scalar.step(power)
            b, rb, db, ib = joint.step((power,))
            rewards.append(rb)
            self.assertEqual((a.step, a.price_per_kwh, a.vehicle, ra, da),
                             (b.step, b.price_per_kwh, b.slots[0], rb, db))
            self.assertEqual(a.feasible_actions,
                             tuple(x[0] for x in b.feasible_actions))
            self.assertEqual(ia.charge, ib.slots[0].charge)
            self.assertEqual(ia.rejected_ids, ib.rejected_ids)
            self.assertEqual(asdict(scalar.metrics), asdict(joint.metrics))
        self.assertEqual(joint.metrics.cumulative_reward, sum(rewards))
