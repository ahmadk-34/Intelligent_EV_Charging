"""Independent simulator enumeration, controlled examples and dual checks."""

import unittest
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as Q
from itertools import product
from unittest.mock import patch

from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.tariffs import generate_prices
from ev_charging.environment.vehicle import Vehicle
from ev_charging.optimization.bounds import compare
from ev_charging.optimization.exact import Status, search
from ev_charging.optimization.flow import Edge, Flow, Network, certify, solve
from ev_charging.optimization.problem import Problem, build_problem, reconcile
from ev_charging.optimization.relaxation import Relaxation, network, relax
from ev_charging.optimization.schedule import evaluate, project, replay
from offline_cases import fixtures, online, small
from test_station_days import CASES


def plans(p: Problem) -> tuple[Relaxation, Relaxation]:
    """Obtain both certified continuous relaxations."""
    return (relax(network(p, energy_only=False)),
            relax(network(p, energy_only=True)))


def exhaustive(p: Problem) -> tuple[float, float]:
    """Execute the full Cartesian product through the unmodified simulator."""
    env = p.station()
    costs, gains = [], []
    for ids in product(range(len(env.action_space)), repeat=len(p.prices)):
        env.reset()
        for j in ids:
            if not env.action_mask[j]:
                break
            env.step_index(j)
        else:
            costs.append(-env.metrics.cumulative_reward)
            gains.append(env.metrics.battery_gain_kwh)
    return min(costs), max(gains)


class ReferenceCases(unittest.TestCase):
    """A–N cover exact dispatch, strict gaps and information isolation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = fixtures()

    def test_a_one_interval(self) -> None:
        p = self.cases["A"]
        path = search(p).economic
        self.assertEqual(path.ids, (2,))
        self.assertEqual(path.cost, Q(33, 20))
        self.assertEqual(plans(p)[0].flow.objective, path.cost)
        day = replay(p, path.ids)
        self.assertEqual(day.intervals[0].action_kw, (11,))
        self.assertEqual(day.metrics.grid_energy_kwh, 2.75)
        self.assertAlmostEqual(day.metrics.battery_gain_kwh, 2.6125)
        self.assertAlmostEqual(day.metrics.electricity_cost, 1.65)
        self.assertAlmostEqual(day.metrics.unmet_kwh, 0)

    def test_b_flexible(self) -> None:
        path = search(self.cases["B"]).economic
        self.assertEqual((path.ids, path.cost), ((0, 2), Q(33, 40)))
        self.assertEqual(path.delivery, self.cases["B"].demand)

    def test_c_both_required(self) -> None:
        path = search(self.cases["C"]).economic
        self.assertEqual((path.ids, path.cost), ((2, 2), Q(33, 8)))

    def test_d_infeasible(self) -> None:
        p = self.cases["D"]
        r = search(p)
        self.assertEqual(r.energy.delivery, Q("5.225"))
        self.assertEqual(p.demand - r.energy.delivery, Q("0.775"))
        self.assertEqual(r.economic.cost, 8)

    def test_e_shared_deferral(self) -> None:
        p = self.cases["E"]
        economic, energy = plans(p)
        self.assertEqual(economic.flow.objective, Q("4.125"))
        self.assertEqual(search(p).economic.cost, economic.flow.objective)
        for plan in (economic, energy):
            day = replay(p, project(plan))
            self.assertEqual(day.metrics.completed, 2)
            self.assertAlmostEqual(day.metrics.cumulative_reward, -4.125)
            self.assertEqual(evaluate(p, day), (Q("4.125"), Q("5.225")))
        self.assertAlmostEqual(
            online(p)["PriceAwarePolicy"].metrics.unmet_kwh, 2.6125,
        )

    def test_f_strict_relaxation_gap(self) -> None:
        p = self.cases["F"]
        a, b = plans(p)
        self.assertEqual(a.flow.objective, Q(156, 95))
        self.assertEqual(b.delivery, Q(13, 5))
        r = search(p)
        self.assertEqual(r.economic.ids, (2,))
        self.assertEqual(r.economic.cost, Q(79, 38))
        self.assertEqual(r.energy.delivery, Q(5, 2))
        day = replay(p, project(a))
        self.assertEqual(day.intervals[0].action_kw, (0, 11))
        self.assertAlmostEqual(day.metrics.unmet_kwh, 0.1)
        self.assertAlmostEqual(day.metrics.electricity_cost, 2.5 * 0.6 / 0.95)

    def test_g_distinct_objectives(self) -> None:
        p = self.cases["G"]
        r = search(p)
        self.assertEqual((r.economic.ids, r.economic.cost), ((0,), Q(209, 16)))
        self.assertEqual((r.energy.ids, r.energy.cost), ((2,), Q(33, 2)))
        self.assertEqual(r.energy.delivery, p.demand)
        self.assertEqual([project(plan) for plan in plans(p)], [(0,), (2,)])

    def test_h_reverse_edge(self) -> None:
        p = self.cases["H"]
        a, _ = plans(p)
        self.assertGreater(a.flow.reversals, 0)
        self.assertEqual(a.allocations[0][0], 0)
        self.assertEqual(a.allocations[1][0], Q("2.6125"))
        self.assertAlmostEqual(exhaustive(p)[0], float(a.flow.objective))

    def test_i_overlapping_windows(self) -> None:
        p = self.cases["I"]
        for plan in plans(p):
            self.assertEqual(plan.allocations[0][2], 0)
            self.assertEqual(plan.allocations[1][0], 0)
            self.assertEqual(plan.delivery, Q("7.8375"))
            for column in zip(*plan.allocations):
                self.assertLessEqual(sum(column), Q("2.6125"))

    def test_j_discrete_limit(self) -> None:
        p = self.cases["J"]
        self.assertEqual(p.admitted[0].maximum_kw, Q("5.5"))
        self.assertEqual(plans(p)[1].delivery, Q("1.30625"))

    def test_k_empty_satisfied_rejected_and_blocked(self) -> None:
        p = self.cases["K"]
        self.assertEqual(p.offers[1].demand, 5)
        self.assertIsNone(p.offers[1].slot)
        for problem in (p, small((0,), ())):
            self.assertIsNone(plans(problem)[1].fulfillment)
            self.assertEqual(search(problem).economic.cost, 0)
        blocked = small((0,), (3,), rating=4)
        self.assertEqual(plans(blocked)[1].delivery, 0)
        self.assertEqual(search(blocked).economic.cost, 15)

    def test_l_custom_undiscounted(self) -> None:
        p = self.cases["L"]
        a, b = plans(p)
        self.assertEqual(p.config.discount_factor, 0.8)
        self.assertEqual(a.flow.objective, Q("1.4"))
        self.assertEqual(b.delivery, Q("2.4"))
        self.assertEqual(search(p).economic.delivery, Q("1.6"))
        self.assertEqual(search(p).energy.cost, Q("1.6"))

    def test_m_incomplete(self) -> None:
        for budget in ({"max_states": 1}, {"max_transitions": 1}):
            r = search(self.cases["M"], **budget)
            self.assertEqual(r.status, Status.LIMIT)
            self.assertIsNone(r.economic)
            self.assertIsNone(r.energy)

    def test_n_admissions(self) -> None:
        p = self.cases["N"]
        self.assertEqual([v.slot for v in p.offers], [0, None, 0])
        for day in online(p).values():
            p.verify(day)
        for plan in plans(p):
            p.verify(replay(p, project(plan)))
        self.assertEqual(p.demand, 3)
        self.assertEqual(search(p).economic.cost, Q(54, 19))


class IndependentChecks(unittest.TestCase):
    """Reject invalid certificates and compare against brute-force meters."""

    def test_all_development_traces_and_bounds(self) -> None:
        for n, multiplier in CASES:
            cfg = SimulationConfig.for_station(n)
            model = ArrivalModel(demand_multiplier=multiplier)
            p = build_problem(cfg, model.generate(cfg), generate_prices(cfg))
            runs = online(p)
            self.assertEqual(len(runs), 6)
            a, b = plans(p)
            runs["cost"] = replay(p, project(a))
            runs["energy"] = replay(p, project(b))
            ref = compare(a, b, runs)
            self.assertLessEqual(ref.lower, ref.cost)
            self.assertLessEqual(ref.delivery, ref.upper)
            if n == 6:
                self.assertEqual(evaluate(p, runs["LSTPolicy"]),
                                 (ref.lower, ref.upper))
                self.assertLess(ref.upper, p.individual_limit)

    def test_exact_against_independent_simulator(self) -> None:
        for n in (1, 2):
            for demands in product((0, 0.1, 2.5, 4), repeat=n):
                for prices in ((0, 0), (1.2, 0.3), (6, 0.6), (0.3, 6)):
                    with self.subTest(demands=demands, prices=prices):
                        p = small(prices, demands)
                        minimum, maximum = exhaustive(p)
                        r = search(p)
                        self.assertEqual(r.status, Status.OPTIMAL)
                        self.assertAlmostEqual(float(r.economic.cost), minimum)
                        self.assertAlmostEqual(
                            float(r.energy.delivery), maximum,
                        )
                        a, b = plans(p)
                        self.assertLessEqual(a.flow.objective, r.economic.cost)
                        self.assertLessEqual(r.energy.delivery, b.delivery)
                        self.assertLessEqual(b.delivery, p.individual_limit)
                        for plan in (a, b):
                            ids = project(plan)
                            self.assertEqual(ids, project(plan))
                            day = replay(p, ids)
                            cost, gain = evaluate(p, day)
                            self.assertLessEqual(r.economic.cost, cost)
                            self.assertLessEqual(gain, r.energy.delivery)

    def test_reject_bad_certificates(self) -> None:
        g = Network(3, (Edge(0, 1, 1, 0), Edge(1, 2, 1, 2),
                        Edge(1, 2, 1, 1)), Q(1))
        good = solve(g)
        self.assertEqual(good.objective, 1)
        potential = certify(g, good)
        for e, x in zip(g.edges, good.amounts):
            reduced = e.cost + potential[e.start] - potential[e.end]
            if x:
                self.assertLessEqual(reduced, 0)
            if x < e.capacity:
                self.assertGreaterEqual(reduced, 0)
        for bad in (replace(good, amounts=(2, 0, 1)),
                    replace(good, amounts=(1, 0, 0)),
                    replace(good, residual=(1, 0) * 3),
                    replace(good, objective=2)):
            with self.assertRaises(ValueError):
                certify(g, bad)
        with self.assertRaisesRegex(ValueError, "Negative residual cycle"):
            certify(g, Flow((1, 1, 0), (0, 1, 0, 1, 1, 0), 2, 1, 0))

    def test_reject_inexact_flow_certificate(self) -> None:
        """Rounding must never make excess source flow look balanced."""
        graph = Network(2, (Edge(0, 1, 1, 0), Edge(0, 1, 1, 0)), 1)
        excess = 1e-20
        self.assertEqual(1.0 + excess, 1.0)
        self.assertGreater(Q(1) + Q(excess), graph.required)
        rounded = Flow((1.0, excess), (0.0, 1.0, 1.0, excess), 0, 0, 0)
        good = solve(graph)
        for bad in (rounded, replace(good, objective=0.0),
                    replace(good, residual=tuple(map(float, good.residual)))):
            with self.subTest(flow=bad), self.assertRaises(ValueError):
                certify(graph, bad)

    def test_network_and_failure(self) -> None:
        g = network(fixtures()["A"], energy_only=False).graph
        self.assertEqual((g.size, len(g.edges)), (4, 4))
        self.assertEqual(g.required, Q("2.6125"))
        self.assertEqual(g.edges[2].cost, Q(12, 19))
        self.assertEqual(solve(g), solve(g))
        with self.assertRaises(ArithmeticError):
            solve(Network(2, (), Q(1)))
        with self.assertRaises(ValueError):
            Network(2, (Edge(0, 1, 1, -1),), Q(1))

    def test_immutable_and_private(self) -> None:
        cfg = SimulationConfig(duration_hours=0.25)
        v = Vehicle(vehicle_id="x", capacity_kwh=64, initial_soc=0.9,
                    target_soc=0.5, arrival_step=0, departure_step=1,
                    max_power_kw=11, episode_intervals=1)
        before = v.stored_energy_kwh
        p = build_problem(cfg, [v], [1])
        self.assertEqual(p.demand, 0)
        self.assertEqual(before, v.stored_energy_kwh)
        v.initial_soc = 0
        self.assertEqual(p.offers[0].initial_soc, 0.9)
        with self.assertRaises(FrozenInstanceError):
            p.offers[0].slot = 1
        with self.assertRaises(FrozenInstanceError):
            p.prices = ()
        first = fixtures()["N"]
        second = small((1.2, 0.3), (2,), windows=((0, 1),))
        x, y = first.station(), second.station()
        self.assertEqual(x.public_info, y.public_info)
        self.assertEqual(x.observation, y.observation)
        self.assertNotEqual(first.offers, second.offers)

    def test_status_and_reconciliation(self) -> None:
        p = small((0,), (), config=SimulationConfig.for_station(6))
        self.assertEqual(search(p).status, Status.UNSUPPORTED)
        with patch("ev_charging.optimization.exact.replay",
                   side_effect=ArithmeticError("mismatch")):
            self.assertEqual(search(fixtures()["A"]).status, Status.FAILURE)
        reconcile(1 + 1e-11, Q(1))
        with self.assertRaises(ArithmeticError):
            reconcile(1.0001, Q(1))

    def test_incumbents_and_regret(self) -> None:
        p = fixtures()["G"]
        a, b = plans(p)
        runs = {"service": replay(p, (2,)), "idle": replay(p, (0,))}
        ref = compare(a, b, runs)
        self.assertEqual((ref.economic_source, ref.energy_source),
                         ("idle", "service"))
        self.assertEqual(ref.regret(Q("16.5")), (Q(55, 16), Q(55, 16)))
        with self.assertRaises(ValueError):
            compare(b, a, runs)

    def test_more_energy_can_complete_fewer_sessions(self) -> None:
        cfg = SimulationConfig(num_chargers=3, grid_capacity_kw=11)
        p = small((0.6,), (0.1, 0.1, 2.6125), config=cfg)
        best = search(p).energy
        self.assertEqual(best.delivery, Q("2.6125"))
        self.assertEqual(replay(p, best.ids).metrics.completed, 1)
        split = p.station().action_index((5.5, 5.5, 0))
        day = replay(p, (split,))
        self.assertEqual(day.metrics.completed, 2)
        self.assertAlmostEqual(day.metrics.battery_gain_kwh, 0.2)
