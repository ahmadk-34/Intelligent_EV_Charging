"""Step 5.1 tests for the multi-charger feature and feasibility layer."""

import unittest
from dataclasses import replace
from itertools import product
from math import inf, isclose, nextafter, sqrt

from ev_charging.agents.features import (
    CHARGER_FEATURES,
    CHARGER_WIDTH,
    GLOBAL_FEATURES,
    GLOBAL_WIDTH,
    MAX_CHARGERS,
    URGENCY_CAP,
    FeasibilityBreakdown,
    StationFeatureEncoder,
    best_feasible_index,
    feasibility,
    feasible_actions,
    masked_scores,
    vehicle_limits,
)
from ev_charging.agents.network import for_station
from ev_charging.agents.network_policy import MaskedGreedyPolicy
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import (
    ChargingStationEnv,
    PublicStationInfo,
    StationObservation,
    VehicleObservation,
)
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.evaluation.benchmark import POLICIES
from ev_charging.policies import RandomPolicy

SIZES = (1, 2, 3, 6)
PERMANENT = {1: 3, 2: 9, 3: 27, 6: 729}
MOST_FEASIBLE = {1: 3, 2: 6, 3: 17, 6: 435}
CAPS = {1: 11.0, 2: 11.0, 3: 16.5, 6: 33.0}
STEP_ENERGY_KWH = 0.95 * 11.0 * 0.25
PRICES = generate_prices(SimulationConfig.for_station(1))


def info_for(chargers: int) -> PublicStationInfo:
    """Published settings for one approved station size."""
    cfg = SimulationConfig.for_station(chargers)
    return PublicStationInfo(
        prices_per_kwh=PRICES,
        action_space=tuple(product(cfg.power_levels_kw, repeat=chargers)),
        step_hours=cfg.step_hours,
        charging_efficiency=cfg.charging_efficiency,
        charger_power_limit_kw=cfg.charger_power_limit_kw,
        grid_capacity_kw=cfg.grid_capacity_kw,
    )


def vehicle(
    capacity: float = 60.0, soc: float = 0.3, target: float = 0.8,
    demand: float = 30.0, steps: int = 20, limit: float = 11.0,
) -> VehicleObservation:
    """One occupied point with explicit physical fields."""
    return VehicleObservation(capacity, soc, target, demand, steps, limit)


def snapshot(
    chargers: int, step: int, slots: list, info: PublicStationInfo | None = None,
) -> tuple[StationObservation, PublicStationInfo]:
    """Build an observation whose mask comes from the real feasibility rule."""
    data = info or info_for(chargers)
    draft = StationObservation(
        step=step,
        price_per_kwh=PRICES[step] if step < len(PRICES) else None,
        grid_capacity_kw=data.grid_capacity_kw,
        slots=tuple(slots),
        action_mask=(True,) * len(data.action_space),
        feasible_actions=(),
    )
    mask = feasibility(draft, data).feasible
    return replace(draft, action_mask=mask, feasible_actions=tuple(
        a for a, allowed in zip(data.action_space, mask) if allowed
    )), data


def episode(chargers: int, seed: int = 100, multiplier: float = 1.0):
    """A development-seed environment for integration diagnostics."""
    cfg = replace(SimulationConfig.for_station(chargers), random_seed=seed)
    offers = ArrivalModel(demand_multiplier=multiplier).generate(cfg)
    return ChargingStationEnv(cfg, offers, generate_prices(cfg))


class LayoutTests(unittest.TestCase):
    """Fix the published width, ordering and normalization constants."""

    def test_dimensions_for_every_station_size(self) -> None:
        for n, exact in zip(SIZES, (18, 28, 38, 68), strict=True):
            encoder = StationFeatureEncoder(info_for(n))
            padded = StationFeatureEncoder(info_for(n), layout="padded")
            self.assertEqual(encoder.chargers, n)
            self.assertEqual(encoder.dimension, GLOBAL_WIDTH + CHARGER_WIDTH*n)
            self.assertEqual(encoder.dimension, exact)
            self.assertEqual(padded.dimension,
                             GLOBAL_WIDTH + CHARGER_WIDTH * MAX_CHARGERS)
            self.assertEqual(padded.dimension, 68)
            self.assertEqual(encoder.horizon, 96)
            self.assertAlmostEqual(encoder.step_energy_kwh, STEP_ENERGY_KWH)

    def test_names_are_unique_ordered_and_aligned(self) -> None:
        encoder = StationFeatureEncoder(info_for(3))
        names = encoder.names
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), encoder.dimension)
        self.assertEqual(names[:GLOBAL_WIDTH], GLOBAL_FEATURES)
        for slot in range(3):
            block = names[GLOBAL_WIDTH + CHARGER_WIDTH * slot:][:CHARGER_WIDTH]
            self.assertEqual(
                block, tuple(f"slot{slot}_{k}" for k in CHARGER_FEATURES),
            )

    def test_padding_extends_the_exact_vector_with_zeros(self) -> None:
        slots = [vehicle(), None, vehicle(demand=0.0, soc=0.8)]
        obs, data = snapshot(3, 40, slots)
        exact = StationFeatureEncoder(data).encode(obs)
        padded = StationFeatureEncoder(data, layout="padded").encode(obs)
        self.assertEqual(padded[:len(exact)], exact)
        self.assertEqual(set(padded[len(exact):]), {0.0})

    def test_encoding_is_deterministic_and_pure(self) -> None:
        obs, data = snapshot(2, 40, [vehicle(), vehicle(limit=5.5)])
        first = StationFeatureEncoder(data).encode(obs)
        again = StationFeatureEncoder(data).encode(obs)
        self.assertEqual(first, again)
        self.assertEqual(first, StationFeatureEncoder(info_for(2)).encode(obs))


class NormalizationTests(unittest.TestCase):
    """Check every published equation against hand arithmetic."""

    def test_global_block_values(self) -> None:
        obs, data = snapshot(1, 40, [vehicle()])
        x = StationFeatureEncoder(data).encode(obs)
        self.assertAlmostEqual(x[0], 40 / 96)
        # 2*pi*40/96 is 150 degrees: sin 0.5 and cos -sqrt(3)/2.
        self.assertAlmostEqual(x[1], (0.5 + 1) / 2)
        self.assertAlmostEqual(x[2], (-sqrt(3) / 2 + 1) / 2)
        self.assertAlmostEqual(x[3], 0.6 / 1.2)
        rest = PRICES[40:]
        self.assertAlmostEqual(x[4], sum(c >= 0.6 for c in rest) / len(rest))
        self.assertAlmostEqual(x[4], 48 / 56)
        self.assertAlmostEqual(x[5], 11.0 / 11.0)
        self.assertAlmostEqual(x[6], 1.0)
        self.assertEqual(x[7], 0.0)

    def test_grid_ratios_differ_by_station_size(self) -> None:
        expected = {1: (1.0, 1.0), 2: (0.5, 0.5),
                    3: (16.5 / 33, 1 / 3), 6: (0.5, 0.5)}
        for n in SIZES:
            obs, data = snapshot(n, 10, [None] * n)
            x = StationFeatureEncoder(data).encode(obs)
            self.assertAlmostEqual(x[5], expected[n][0])
            self.assertAlmostEqual(x[6], expected[n][1])

    def test_occupied_vehicle_block(self) -> None:
        obs, data = snapshot(1, 40, [vehicle(capacity=60.0, soc=0.3,
                                             demand=30.0, steps=20)])
        x = StationFeatureEncoder(data).encode(obs)[GLOBAL_WIDTH:]
        needed = 30.0 / STEP_ENERGY_KWH          # 11.4832... full intervals
        self.assertEqual(x[0], 1.0)              # occupied
        self.assertEqual(x[1], 0.0)              # not satisfied
        self.assertAlmostEqual(x[2], 0.3)        # state of charge
        self.assertAlmostEqual(x[3], 30.0 / 60.0)
        self.assertAlmostEqual(x[4], needed / 96)
        self.assertAlmostEqual(x[5], 20 / 96)
        self.assertAlmostEqual(x[6], 1.0)
        self.assertAlmostEqual(x[7], (needed / 20) / URGENCY_CAP)
        self.assertEqual((x[8], x[9]), (0.0, 0.0))

    def test_urgency_thresholds(self) -> None:
        needed = 30.0 / STEP_ENERGY_KWH
        for steps, infeasible, must in ((20, 0.0, 0.0), (12, 0.0, 1.0),
                                        (10, 1.0, 0.0)):
            obs, data = snapshot(1, 40, [vehicle(demand=30.0, steps=steps)])
            x = StationFeatureEncoder(data).encode(obs)[GLOBAL_WIDTH:]
            self.assertAlmostEqual(x[7], min(needed / steps, URGENCY_CAP)
                                   / URGENCY_CAP)
            self.assertEqual(x[8], infeasible, f"infeasible at {steps}")
            self.assertEqual(x[9], must, f"must_charge at {steps}")

    def test_urgency_is_clipped_not_unbounded(self) -> None:
        v = vehicle(capacity=100, soc=0, target=1, demand=100, steps=1)
        obs, data = snapshot(1, 40, [v])
        x = StationFeatureEncoder(data).encode(obs)[GLOBAL_WIDTH:]
        self.assertEqual(x[7], 1.0)
        self.assertEqual((x[8], x[9]), (1.0, 0.0))

    def test_half_power_vehicle_needs_twice_the_intervals(self) -> None:
        full, data = snapshot(1, 40, [vehicle(soc=0.8 - 10.45 / 60,
                                               demand=10.45, steps=8)])
        half, _ = snapshot(1, 40, [replace(full.slots[0], power_limit_kw=5.5)])
        encoder = StationFeatureEncoder(data)
        a = encoder.encode(full)[GLOBAL_WIDTH:]
        b = encoder.encode(half)[GLOBAL_WIDTH:]
        self.assertAlmostEqual(b[6], 0.5)
        self.assertAlmostEqual(b[4], 2 * a[4])
        self.assertAlmostEqual(b[7], 2 * a[7])

    def test_zero_capability_vehicle_is_blocked(self) -> None:
        obs, data = snapshot(1, 40, [vehicle(limit=0.0)])
        x = StationFeatureEncoder(data).encode(obs)[GLOBAL_WIDTH:]
        self.assertEqual((x[6], x[7], x[8], x[9]), (0.0, 1.0, 0.0, 0.0))
        self.assertEqual(x[4], 0.0)

    def test_every_feature_stays_inside_the_unit_interval(self) -> None:
        for n in SIZES:
            env = episode(n)
            obs = env.reset()
            encoder = StationFeatureEncoder(env.public_info)
            while not env.terminated:
                for name, value in zip(encoder.names, encoder.encode(obs),
                                       strict=True):
                    self.assertGreaterEqual(value, 0.0, name)
                    self.assertLessEqual(value, 1.0, name)
                obs, *_ = env.step_index(0)


class OccupancyTests(unittest.TestCase):
    """Separate a vacant point from an occupied point already at target."""

    def test_vacant_block_is_exactly_zero(self) -> None:
        obs, data = snapshot(1, 40, [None])
        x = StationFeatureEncoder(data).encode(obs)[GLOBAL_WIDTH:]
        self.assertEqual(x, (0.0,) * CHARGER_WIDTH)

    def test_satisfied_vehicle_is_distinguishable_from_vacant(self) -> None:
        empty, data = snapshot(1, 40, [None])
        done, _ = snapshot(1, 40, [vehicle(soc=0.8, demand=0.0)])
        encoder = StationFeatureEncoder(data)
        a = encoder.encode(empty)[GLOBAL_WIDTH:]
        b = encoder.encode(done)[GLOBAL_WIDTH:]
        self.assertNotEqual(a, b)
        self.assertEqual((a[0], a[1]), (0.0, 0.0))
        self.assertEqual((b[0], b[1]), (1.0, 1.0))
        self.assertEqual(b[3], 0.0)
        self.assertGreater(b[5], 0.0)
        # Neither may be charged, so both leave only the idle command.
        self.assertEqual(empty.feasible_actions, ((0.0,),))
        self.assertEqual(done.feasible_actions, ((0.0,),))

    def test_mixed_station_keeps_slot_order(self) -> None:
        slots = [None, vehicle(demand=0.0, soc=0.8),
                 vehicle(demand=12.0, soc=0.6)]
        obs, data = snapshot(3, 40, slots)
        x = StationFeatureEncoder(data).encode(obs)
        blocks = [x[GLOBAL_WIDTH + CHARGER_WIDTH*i:][:CHARGER_WIDTH]
                  for i in range(3)]
        self.assertEqual(blocks[0][0], 0.0)
        self.assertEqual((blocks[1][0], blocks[1][1]), (1.0, 1.0))
        self.assertEqual((blocks[2][0], blocks[2][1]), (1.0, 0.0))
        shifted, _ = snapshot(3, 40, [slots[2], slots[1], slots[0]])
        self.assertNotEqual(StationFeatureEncoder(data).encode(shifted), x)


class DiscreteUrgencyTests(unittest.TestCase):
    """Compare individual scheduling slack with the Phase 4 thresholds."""

    def test_off_catalogue_ratings_and_station_headroom(self) -> None:
        for rating, cap, power, label in (
            (7, 11, 5.5, "infeasible"), (4, 11, 0, "blocked"),
            (11, 7, 5.5, "infeasible"), (11, 4, 0, "blocked"),
            (11, 11, 11, "can_wait"),
        ):
            info = replace(info_for(1), grid_capacity_kw=cap)
            v = vehicle(40, 0.5, 0.8, 12, 8, rating)
            obs, _ = snapshot(1, 0, [v], info)
            x = StationFeatureEncoder(info).encode(obs)[GLOBAL_WIDTH:]
            self.assertEqual(TabularEncoder(info).encode(obs).urgency, label)
            self.assertEqual(x[6], power / 11)
            self.assertEqual(x[8:], (float(label == "infeasible"), 0.0))
            if power:
                self.assertAlmostEqual(x[4], 12 / (0.2375 * power) / 96)
            else:
                self.assertEqual((x[4], x[7]), (0.0, 1.0))

    def test_exact_boundaries_and_adjacent_floats(self) -> None:
        for h, below, exact, above in (
            (7, "can_wait", "can_wait", "must_charge"),
            (8, "must_charge", "must_charge", "infeasible"),
        ):
            edge = h * STEP_ENERGY_KWH
            for demand, expected in (
                (nextafter(edge, -inf), below), (edge, exact),
                (nextafter(edge, inf), above),
            ):
                v = vehicle(soc=0.8 - demand / 60, demand=demand, steps=8)
                obs, data = snapshot(1, 0, [v])
                x = StationFeatureEncoder(data).encode(obs)
                self.assertEqual(x[-2:], (float(expected == "infeasible"),
                                          float(expected == "must_charge")))
                self.assertEqual(TabularEncoder(data).encode(obs).urgency,
                                 expected)

    def test_individual_urgency_does_not_split_grid_power(self) -> None:
        obs, info = snapshot(2, 40, [vehicle(steps=12)] * 2)
        x = StationFeatureEncoder(info).encode(obs)
        self.assertEqual(x[16:18], (0.0, 1.0))
        self.assertEqual(x[-2:], x[16:18])
        self.assertLess(x[-3], 0.5)
        self.assertNotIn((11, 11), obs.feasible_actions)

    def test_padded_ambiguity_and_permanent_action_seven(self) -> None:
        vectors = []
        for n in (2, 6):
            obs, data = snapshot(n, 0, [None] * n)
            vectors.append(StationFeatureEncoder(data, "padded").encode(obs))
        self.assertEqual(*vectors)
        self.assertEqual(info_for(6).action_space[7], (0, 0, 0, 0, 11, 5.5))


class ActionTests(unittest.TestCase):
    """Reuse the permanent catalogue and keep infeasible commands out."""

    def test_permanent_and_maximum_feasible_counts(self) -> None:
        for n in SIZES:
            data = info_for(n)
            self.assertEqual(len(data.action_space), PERMANENT[n])
            self.assertEqual(len(data.action_space), 3 ** n)
            self.assertEqual(data.grid_capacity_kw, CAPS[n])
            ready = [vehicle(capacity=100.0, soc=0.0, target=1.0,
                             demand=100.0, steps=56)] * n
            obs, _ = snapshot(n, 40, ready, data)
            self.assertEqual(feasibility(obs, data).count, MOST_FEASIBLE[n])

    def test_catalogue_indices_are_stable_and_match_the_simulator(self) -> None:
        for n in SIZES:
            env = episode(n)
            data = info_for(n)
            self.assertEqual(env.action_space, data.action_space)
            for index, action in enumerate(data.action_space):
                self.assertEqual(env.action_from_index(index), action)
                self.assertEqual(env.action_index(action), index)

    def test_breakdown_matches_the_simulator_mask_every_step(self) -> None:
        for n in SIZES:
            env = episode(n)
            obs = env.reset()
            policy = RandomPolicy(7)
            while not env.terminated:
                breakdown = feasibility(obs, env.public_info)
                self.assertEqual(breakdown.feasible, obs.action_mask)
                self.assertEqual(
                    feasible_actions(env.public_info, breakdown.feasible),
                    obs.feasible_actions,
                )
                self.assertGreaterEqual(breakdown.count, 1)
                obs, *_ = env.step_index(
                    policy.select_action(obs, env.public_info)
                )

    def test_vehicle_and_grid_causes_are_separable(self) -> None:
        # Two full-capability vehicles under an 11 kW cap: no vehicle
        # limit binds, but three joint commands exceed the shared cap.
        obs, data = snapshot(2, 40, [vehicle(), vehicle(capacity=80.0, soc=0.2,
                                                        demand=48.0)])
        breakdown = feasibility(obs, data)
        self.assertTrue(all(breakdown.vehicle_ok))
        self.assertEqual(breakdown.grid_binding, 3)
        self.assertEqual(breakdown.count, 6)
        blocked = {a for a, ok in zip(data.action_space, breakdown.grid_ok)
                   if not ok}
        self.assertEqual(blocked, {(5.5, 11.0), (11.0, 5.5), (11.0, 11.0)})
        # A satisfied point instead blocks on its own limit, not the cap.
        rested, _ = snapshot(2, 40, [vehicle(), vehicle(soc=0.8, demand=0.0)])
        other = feasibility(rested, data)
        self.assertEqual(other.grid_binding, 0)
        self.assertEqual(other.count, 3)

    def test_vehicle_limits_zero_vacant_and_satisfied_points(self) -> None:
        obs, data = snapshot(3, 40, [None, vehicle(soc=0.8, demand=0.0),
                                     vehicle(limit=5.5)])
        self.assertEqual(vehicle_limits(obs, data), (0.0, 0.0, 5.5))

    def test_masking_makes_infeasible_commands_unselectable(self) -> None:
        obs, data = snapshot(2, 40, [vehicle(), vehicle(soc=0.8, demand=0.0)])
        mask = obs.action_mask
        # Score the infeasible commands highest on purpose.
        scores = [0.0 if allowed else 99.0 for allowed in mask]
        masked = masked_scores(scores, mask)
        for value, allowed in zip(masked, mask, strict=True):
            self.assertEqual(value == float("-inf"), not allowed)
        self.assertTrue(mask[best_feasible_index(scores, mask)])
        for _ in range(len(mask)):
            self.assertTrue(mask[best_feasible_index(scores, mask)])

    def test_greedy_breaks_ties_on_the_lowest_index(self) -> None:
        mask = (False, True, True, True)
        self.assertEqual(best_feasible_index([9.0, 1.0, 1.0, 1.0], mask), 1)
        self.assertEqual(best_feasible_index([9.0, 1.0, 2.0, 2.0], mask), 2)

    def test_masking_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            masked_scores([1.0, 2.0], (True,))
        with self.assertRaises(ValueError):
            masked_scores([1.0, 2.0], (False, False))
        with self.assertRaises(ValueError):
            masked_scores([1.0, float("nan")], (True, True))
        with self.assertRaises(ValueError):
            masked_scores([1.0, float("inf")], (True, True))
        with self.assertRaises(ValueError):
            feasible_actions(info_for(2), (True, False))

    def test_breakdown_rejects_an_inconsistent_conjunction(self) -> None:
        with self.assertRaises(ValueError):
            FeasibilityBreakdown((True, False), (True, True), (True, True))
        with self.assertRaises(ValueError):
            FeasibilityBreakdown((True,), (True, True), (True, True))
        with self.assertRaises(ValueError):
            FeasibilityBreakdown((), (), ())


class TerminalTests(unittest.TestCase):
    """A closed day carries the flag alone and admits no command."""

    def test_terminal_vector_and_empty_mask(self) -> None:
        for n in SIZES:
            obs, data = snapshot(n, 96, [None] * n)
            encoder = StationFeatureEncoder(data)
            x = encoder.encode(obs)
            self.assertEqual(x[GLOBAL_WIDTH - 1], 1.0)
            self.assertEqual(set(x) - {0.0, 1.0}, set())
            self.assertEqual(sum(x), 1.0)
            self.assertEqual(feasibility(obs, data).count, 0)

    def test_terminal_rejects_residual_occupants(self) -> None:
        obs, data = snapshot(1, 96, [vehicle()])
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data).encode(obs)

    def test_live_observation_never_sets_the_terminal_flag(self) -> None:
        env = episode(2)
        obs = env.reset()
        encoder = StationFeatureEncoder(env.public_info)
        while not env.terminated:
            self.assertEqual(encoder.encode(obs)[GLOBAL_WIDTH - 1], 0.0)
            obs, *_ = env.step_index(0)
        self.assertEqual(encoder.encode(obs)[GLOBAL_WIDTH - 1], 1.0)


class ValidationTests(unittest.TestCase):
    """Reject malformed settings, foreign observations and bad numbers."""

    def test_rejects_unknown_layout_and_bad_settings(self) -> None:
        data = info_for(1)
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data, layout="wide")
        for field, value in (("step_hours", 0.0), ("charging_efficiency", 0.0),
                             ("charger_power_limit_kw", -1.0),
                             ("grid_capacity_kw", 0.0)):
            with self.assertRaises(ValueError):
                StationFeatureEncoder(replace(data, **{field: value}))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(replace(data, prices_per_kwh=()))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(replace(data, action_space=()))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(replace(data, prices_per_kwh=(0.0, 0.0)))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(replace(
                data, prices_per_kwh=(float("nan"), 1.0)))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(replace(data, prices_per_kwh=(-1.0, 1.0)))

    def test_rejects_an_observation_from_another_station(self) -> None:
        obs, _ = snapshot(2, 40, [vehicle(), None])
        with self.assertRaises(ValueError):
            StationFeatureEncoder(info_for(3)).encode(obs)
        wrong, data = snapshot(1, 40, [vehicle()])
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data).encode(
                replace(wrong, action_mask=(True, True)))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data).encode(replace(wrong, step=97))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data).encode(replace(wrong, step=-1))
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data).encode("not an observation")

    def test_rejects_nonfinite_and_out_of_range_vehicle_fields(self) -> None:
        data = info_for(1)
        encoder = StationFeatureEncoder(data)
        cases = [
            vehicle(capacity=0.0),
            vehicle(capacity=float("nan")),
            vehicle(demand=float("inf")),
            vehicle(demand=-1.0),
            vehicle(capacity=10.0, demand=20.0),
            vehicle(steps=0),
            vehicle(steps=97),
            vehicle(limit=12.0),
            vehicle(limit=float("-inf")),
            vehicle(soc=1.5),
            vehicle(target=-0.1),
        ]
        for bad in cases:
            obs, _ = snapshot(1, 40, [bad], data)
            with self.assertRaises(ValueError, msg=repr(bad)):
                encoder.encode(obs)
        with self.assertRaises(ValueError):
            obs, _ = snapshot(1, 40, [None], data)
            encoder.encode(replace(obs, slots=("not a vehicle",)))

    def test_rejects_a_boolean_masquerading_as_a_number(self) -> None:
        obs, data = snapshot(1, 40, [replace(vehicle(), remaining_steps=True)])
        with self.assertRaises(ValueError):
            StationFeatureEncoder(data).encode(obs)


    def test_policy_rejects_stale_or_forged_decisions(self) -> None:
        obs, info = snapshot(1, 95, [None])
        end, _ = snapshot(1, 96, [None])
        policy = MaskedGreedyPolicy(
            for_station(1, 18, hidden=()), StationFeatureEncoder(info), seed=1,
        )
        for bad in (
            replace(obs, grid_capacity_kw=5.5),
            replace(obs, price_per_kwh=0.6),
            replace(obs, price_per_kwh=None),
            replace(obs, action_mask=(1, 0, 0)),
            replace(obs, action_mask=(True, False, True),
                    feasible_actions=((0.0,), (11.0,))),
            replace(obs, action_mask=(False,) * 3, feasible_actions=()),
            replace(obs, feasible_actions=((False,),)),
            replace(obs, feasible_actions=()),
            replace(obs, slots=(vehicle(steps=2, limit=0),)),
            replace(obs, slots=(vehicle(steps=1, limit=12),)),
            replace(obs, slots=(vehicle(steps=1, limit=0, demand=5),)),
            replace(end, price_per_kwh=0.3),
            replace(end, action_mask=(False, False, True),
                    feasible_actions=((11.0,),)),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy.select_action(bad, info)

    def test_invalid_catalogues_are_rejected(self) -> None:
        for actions in (((0,), (11,), (5.5,)), ((0,), (12,)), ((1,),),
                        ((0, 0), (5.5, 5.5)), ((False,), (11,))):
            with self.assertRaises(ValueError):
                info = replace(info_for(1), action_space=actions)
                StationFeatureEncoder(info)


class InformationTests(unittest.TestCase):
    """Only the current observation and published settings may be read."""

    def test_features_ignore_the_scenario_and_its_future(self) -> None:
        # Identical observations drawn from stations whose future offers
        # differ must encode identically. The encoder has no other input.
        first, second = episode(3, seed=100), episode(3, seed=4321)
        left, right = first.reset(), second.reset()
        # Both days open with an empty station, so advance until the two
        # hidden arrival streams have actually produced different states.
        while left == right and not first.terminated:
            left, *_ = first.step_index(0)
            right, *_ = second.step_index(0)
        self.assertNotEqual(left, right)
        slots = [vehicle(), None, vehicle(demand=0.0, soc=0.8)]
        obs, _ = snapshot(3, 40, slots)
        a = StationFeatureEncoder(first.public_info).encode(obs)
        b = StationFeatureEncoder(second.public_info).encode(obs)
        self.assertEqual(a, b)

    def test_published_inputs_only(self) -> None:
        # Every field the encoder consumes is published or current.
        allowed = {"step", "price_per_kwh", "grid_capacity_kw", "slots",
                   "action_mask", "feasible_actions"}
        self.assertEqual(set(StationObservation.__slots__), allowed)
        self.assertNotIn("random_seed", allowed)
        env = episode(2)
        obs = env.reset()
        encoder = StationFeatureEncoder(env.public_info)
        baseline = encoder.encode(obs)
        # Replacing the simulator's hidden future leaves features intact.
        other = episode(2, seed=777)
        self.assertEqual(StationFeatureEncoder(other.public_info).encode(obs),
                         baseline)

    def test_tariff_lookahead_uses_only_the_published_schedule(self) -> None:
        obs, data = snapshot(1, 95, [vehicle(steps=1)])
        x = StationFeatureEncoder(data).encode(obs)
        # At the last epoch only the current price remains, so the rank
        # is one by construction and no future draw can influence it.
        self.assertEqual(x[4], 1.0)
        cheap, _ = snapshot(1, 0, [vehicle()], data)
        self.assertTrue(isclose(
            StationFeatureEncoder(data).encode(cheap)[4],
            sum(c >= PRICES[0] for c in PRICES) / 96,
        ))


class DefaultBoundTests(unittest.TestCase):
    """Pin the default tariff and simulate packed minimum-length stays."""

    def test_daily_bill_bounds(self) -> None:
        for n, fixed, peak in ((1, 158.4, 316.8), (2, 158.4, 316.8),
                               (3, 237.6, 475.2), (6, 475.2, 950.4)):
            cfg = SimulationConfig.for_station(n)
            prices = generate_prices(cfg)
            scale = cfg.grid_capacity_kw * cfg.step_hours
            self.assertAlmostEqual(scale * sum(prices), fixed)
            self.assertAlmostEqual(scale * max(prices) * len(prices), peak)

    def test_clipped_stay_and_rejections_preserve_shortage_bound(self) -> None:
        cfg = SimulationConfig()
        model = ArrivalModel()
        horizon = cfg.intervals_per_episode
        stay = int(model.min_stay_minutes / cfg.step_minutes)
        capacity = max(model.capacities_kwh)
        self.assertEqual((horizon, stay), (96, 4))
        request = capacity * (model.target_soc - model.min_soc)
        self.assertAlmostEqual(request, 70)
        # Offer one maximum request each step from t=3. The last
        # admitted vehicle arrives at t=95 and stays only one interval.
        offers = tuple(Vehicle(
            vehicle_id=str(t), capacity_kwh=capacity,
            initial_soc=model.min_soc, target_soc=model.target_soc,
            arrival_step=t, departure_step=min(t + stay, horizon),
            max_power_kw=model.max_power_kw, episode_intervals=horizon,
        ) for t in range(3, horizon))
        env = ChargingStationEnv(cfg, offers, generate_prices(cfg))
        for _ in range(horizon):
            env.step_index(0)
        self.assertEqual(env.metrics.admitted, 24)
        self.assertEqual(env.metrics.rejected, len(offers) - 24)
        self.assertAlmostEqual(env.metrics.unmet_kwh, 1680)


class IntegrationTests(unittest.TestCase):
    """Run the layer beside the approved simulator and baseline policies."""

    def test_every_baseline_policy_stays_inside_the_mask(self) -> None:
        for name, factory in POLICIES.items():
            for n in (1, 3):
                env = episode(n)
                encoder = StationFeatureEncoder(env.public_info)
                policy = factory()
                policy.reset()
                obs = env.reset()
                seen = 0
                while not env.terminated:
                    index = policy.select_action(obs, env.public_info)
                    mask = feasibility(obs, env.public_info).feasible
                    self.assertTrue(mask[index], f"{name} at {obs.step}")
                    self.assertEqual(mask, obs.action_mask)
                    self.assertEqual(len(encoder.encode(obs)),
                                     encoder.dimension)
                    obs, *_ = env.step_index(index)
                    seen += 1
                self.assertEqual(seen, 96)

    def test_six_point_station_encodes_a_full_day(self) -> None:
        env = episode(6, multiplier=3.0)
        encoder = StationFeatureEncoder(env.public_info)
        obs = env.reset()
        policy = RandomPolicy(11)
        occupied = 0
        while not env.terminated:
            x = encoder.encode(obs)
            self.assertEqual(len(x), 68)
            occupied += sum(
                x[GLOBAL_WIDTH + CHARGER_WIDTH * i] for i in range(6)
            )
            obs, *_ = env.step_index(
                policy.select_action(obs, env.public_info)
            )
        self.assertGreater(occupied, 0.0)

    def test_simulator_rejects_what_the_mask_rejects(self) -> None:
        env = episode(2)
        obs = env.reset()
        breakdown = feasibility(obs, env.public_info)
        blocked = [i for i, ok in enumerate(breakdown.feasible) if not ok]
        self.assertTrue(blocked)
        with self.assertRaises(ValueError):
            env.step_index(blocked[0])


if __name__ == "__main__":
    unittest.main()
