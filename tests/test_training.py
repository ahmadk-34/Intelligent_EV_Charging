"""Schedules, seed allocation, real rollouts and frozen decision tests."""

import random
import unittest
from dataclasses import replace
from math import fsum, inf, nan
from unittest.mock import patch

from check_sarsa import run_day
from ev_charging.agents.action_values import EpsilonGreedyPolicy, SparseQTable
from ev_charging.agents.model import TabularModel
from ev_charging.agents.q_learning import QLearning, QUpdate
from ev_charging.agents.sarsa import SARSA
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.evaluation.frozen import evaluate_baseline, evaluate_frozen
from ev_charging.policies import ImmediateChargingPolicy
from ev_charging.recording import checks, run_episode, summarize
from ev_charging.scenarios import Scenarios, SeedPartitions
from ev_charging.training import Exploration, TrainingConfig, train


def settings() -> TrainingConfig:
    """Return a small paired development case with an empty day."""
    return TrainingConfig(
        algorithm="q_learning", days=Scenarios((100, 102, 101, 100)),
        learning_rate=0.2, discount_factor=1,
        exploration=Exploration("linear", 0.8, 0.2),
        policy_seed=7, evaluation_seed=23,
    )


class DesignTests(unittest.TestCase):
    """Check episode indexing and role boundaries without sampling new data."""

    def test_schedules_and_single_episode(self) -> None:
        for schedule, expected in (
            (Exploration("constant", 0.8), (0.8,) * 4),
            (Exploration("linear", 0.8, 0.2), (0.8, 0.6, 0.4, 0.2)),
            (Exploration("exponential", 0.8, 0.2, 0.5), (0.8, 0.4, 0.2, 0.2)),
            (Exploration("exponential", 0.8, 0, 0.5), (0.8, 0.4, 0.2, 0.1)),
        ):
            self.assertEqual(schedule.at(0, 1), 0.8)
            for index, value in enumerate(expected):
                self.assertAlmostEqual(schedule.at(index, 4), value)
        self.assertEqual(Exploration("linear", 1).at(2, 3), 0)

    def test_invalid_schedules(self) -> None:
        for args in (
            ("other", 1), ("linear", True), ("constant", nan),
            ("linear", 1.1), ("linear", 0.3, 0.4), ("constant", 1, -1),
            ("exponential", 1), ("exponential", 1, 0, 0),
            ("exponential", 1, 0, 1), ("exponential", 1, 0, inf),
            ("linear", 1, 0, 0.8),
        ):
            with self.assertRaises(ValueError):
                Exploration(*args)
        for index, budget in ((1, 1), (-1, 2), (True, 2), (0, 0), (0, 1.0)):
            with self.assertRaises(ValueError):
                Exploration("linear", 1).at(index, budget)

    def test_epsilon_changes_preserve_rng(self) -> None:
        env = next(iter(Scenarios((100,))))
        while sum(env.action_mask) == 1:
            env.step_index(0)
        obs = env.observation
        encoder = TabularEncoder(env.public_info)
        table = SparseQTable(encoder)
        key = encoder.encode(obs)
        table.set(key, 2, 8)
        policy = EpsilonGreedyPolicy(table, epsilon=1, seed=7)
        reference = random.Random(7)
        for epsilon in (1, 0, 0.5, 0.2, 0.9) * 8:
            policy.set_epsilon(epsilon)
            with self.assertRaises(ValueError):
                policy.set_epsilon(nan)
            ids = (0, 1, 2) if reference.random() < epsilon else (2,)
            self.assertEqual(policy.select_action(obs, env.public_info),
                             reference.choice(ids))
        self.assertEqual(table.get(key, 2), 8)

    def test_disjoint_pools_and_ordered_revisits(self) -> None:
        for seed in (0, 42, *range(100, 120), 9999):
            with self.assertRaises(ValueError):
                SeedPartitions(training=(seed,))
        for pools in (
            {"training": (10001, 10001)},
            {"training": (10001,), "validation": (10001,)},
            {"validation": (10002,), "test": (10002,)},
            {"test": (10002,), "training": (10002,)},
        ):
            with self.assertRaises(ValueError):
                SeedPartitions(**pools)
        # Membership checks only. No experimental station is constructed.
        manifest = SeedPartitions(training=(10001,), validation=(10002,))
        manifest.check((10001, 10001), "training")
        with self.assertRaises(ValueError):
            manifest.check((10001,), "validation")
        with self.assertRaises(ValueError):
            manifest.check((10001,), "development")
        for seeds in ((), (True,), (-1,), [100], (10000,)):
            with self.assertRaises(ValueError):
                Scenarios(seeds)

    def test_invalid_run_configurations(self) -> None:
        for changes in (
            {"algorithm": "typo"}, {"learning_rate": 0},
            {"learning_rate": inf}, {"discount_factor": 0.5},
            {"discount_factor": True}, {"initial_value": nan},
            {"exploration": None}, {"days": None}, {"policy_seed": 23},
            {"policy_seed": 100}, {"evaluation_seed": False},
            {"evaluate_every": 1}, {"evaluation": Scenarios((100,))},
            {"evaluation": Scenarios((23,))},
            {"evaluation": Scenarios((110,)), "evaluate_every": 0},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(settings(), **changes)
        with self.assertRaises(ValueError):
            Scenarios((100,), config=SimulationConfig.for_station(2))

    def test_incompatible_physics_rejected_before_training(self) -> None:
        days = Scenarios((103,), config=SimulationConfig(shortage_penalty=2))
        with self.assertRaises(ValueError):
            train(settings(), encoder=TabularEncoder(days.public_info))
        with patch.object(QLearning, "update") as update:
            with self.assertRaises(ValueError):
                train(replace(settings(), evaluation=days))
            update.assert_not_called()


class TrainingTests(unittest.TestCase):
    """Check both update orders, station accounting and independent replay."""

    def test_fresh_runs_and_persistent_visits(self) -> None:
        for algorithm in ("q_learning", "sarsa"):
            config = replace(settings(), algorithm=algorithm)
            a, b = train(config), train(config)
            self.assertIsNot(a.model.table, b.model.table)
            self.assertIsNot(a.model.visits, b.model.visits)
            self.assertEqual(a.history, b.history)
            self.assertEqual(a.model.visits, b.model.visits)
            self.assertEqual(list(a.model.table.entries()),
                             list(b.model.table.entries()))
            self.assertEqual(len(a.history), 4)
            self.assertEqual(a.model.visits.total(), 384)
            self.assertGreater(max(a.model.visits.values()), 1)
            self.assertTrue(any(q != 0 for _, _, q in a.model.table.entries()))
            for k, day in enumerate(a.history):
                self.assertEqual(day.seed, config.days.seeds[k])
                self.assertEqual(day.metrics["updates"], 96)
                self.assertEqual(day.metrics["updated_pairs"], 96)
                self.assertEqual(day.metrics["epsilon"],
                                 config.exploration.at(k, 4))
                self.assertLessEqual(day.metrics["mean_abs_td"],
                                     day.metrics["max_abs_td"])
                self.assertGreaterEqual(day.runtime_seconds,
                                        day.selection_seconds)

    def test_periodic_evaluation_does_not_affect_learning(self) -> None:
        global_state = random.getstate()
        for algorithm in ("q_learning", "sarsa"):
            config = replace(settings(), algorithm=algorithm)
            days = Scenarios((108, 109))
            plain = train(config)
            reviewed = train(replace(config, evaluation=days,
                                     evaluate_every=3))
            self.assertEqual(tuple(reviewed.evaluations), (3, 4))
            self.assertEqual(plain.history, reviewed.history)
            self.assertEqual(plain.model.visits, reviewed.model.visits)
            self.assertEqual(list(plain.model.table.entries()),
                             list(reviewed.model.table.entries()))
            self.assertEqual(reviewed.evaluations[4],
                             evaluate_frozen(plain.model, days, seed=23))
        self.assertEqual(random.getstate(), global_state)

    def test_order_and_exact_sarsa_carry(self) -> None:
        for algorithm, cls in (("q_learning", QLearning), ("sarsa", SARSA)):
            events = []
            update = cls.update
            select = EpsilonGreedyPolicy.select_action

            def record_selection(policy, obs, info) -> int:
                action = select(policy, obs, info)
                events.append(("select", obs.step, action))
                return action

            def record_update(learner, *args) -> QUpdate:
                events.append(("update", args[0].step, args[1]))
                if cls is SARSA:
                    pending = None if args[4] else events[-2][2]
                    self.assertEqual(args[5], pending)
                return update(learner, *args)

            config = replace(settings(), algorithm=algorithm,
                             days=Scenarios((101,)))
            with patch.object(cls, "update", record_update), patch.object(
                EpsilonGreedyPolicy, "select_action", record_selection,
            ):
                run = train(config)
            actions = run.history[0].actions
            expected = [("select", 0, actions[0])]
            for t, action in enumerate(actions):
                block = [("update", t, action)]
                if t < 95:
                    block.append(("select", t + 1, actions[t + 1]))
                expected.extend(reversed(block) if cls is SARSA else block)
            self.assertEqual(events, expected)

    def test_continuous_stream_matches_step_44_driver(self) -> None:
        config = replace(settings(), algorithm="sarsa")
        run = train(config)
        table = SparseQTable(TabularEncoder(config.days.public_info))
        learner = SARSA(table, learning_rate=0.2, discount_factor=1)
        policy = EpsilonGreedyPolicy(table, epsilon=0.8, seed=7)
        for k, env in enumerate(config.days):
            policy.set_epsilon(config.exploration.at(k, 4))
            day, _ = run_day(env, learner, policy)
            self.assertEqual(run.history[k].actions,
                             tuple(i.action_index for i in day.intervals))
        self.assertEqual(list(table.entries()),
                         list(run.model.table.entries()))

    def test_accounting_and_discounted_return(self) -> None:
        for gamma in (0, 0.95, 1):
            days = Scenarios((101,), config=SimulationConfig(
                discount_factor=gamma,
            ))
            config = replace(settings(), days=days, discount_factor=gamma)
            episode = train(config).history[0]
            actions = iter(episode.actions)
            replay = run_episode(next(iter(days)), lambda *_: next(actions))
            self.assertTrue(all(checks(replay).values()))
            for key, value in summarize(replay).items():
                self.assertEqual(episode.metrics[key], value)
            expected = fsum(gamma**t * row.reward
                            for t, row in enumerate(replay.intervals))
            self.assertAlmostEqual(episode.metrics["discounted_return"],
                                   expected)

    def test_empty_days_and_distinct_pairs(self) -> None:
        days = Scenarios((102, 102))
        encoder = TabularEncoder(days.public_info, time_bin_steps=4)
        run = train(replace(settings(), days=days), encoder=encoder)
        for episode in run.history:
            m = episode.metrics
            self.assertEqual(m["offered"], 0)
            self.assertEqual(m["updates"], 96)
            self.assertEqual(m["updated_pairs"], 24)
            self.assertEqual(m["visited_states"], 24)
            self.assertEqual(m["visited_pairs"], 24)
            self.assertEqual(m["cumulative_reward"], 0)
            self.assertIsNone(m["admitted_completion_rate"])
            self.assertIsNone(m["all_offer_fulfillment"])
        self.assertEqual(run.model.visits.total(), 192)

    def test_unwritten_and_assigned_but_unvisited(self) -> None:
        days = Scenarios((102,))
        encoder = TabularEncoder(days.public_info)
        table = SparseQTable(encoder, initial_value=-2)
        model = TabularModel("sarsa", 1, table)
        state = encoder.encode(next(iter(days)).observation)
        table.set(state, 0, -2)
        with patch.object(table, "set", wraps=table.set) as writes:
            result = evaluate_frozen(model, days, seed=23)[0]
            writes.assert_not_called()
        self.assertEqual(result.metrics["unseen_state_visits"], 96)
        self.assertEqual(result.metrics["unseen_pair_visits"], 96)
        self.assertEqual(table.state_count, 1)
        self.assertEqual(table.pair_count, 1)
        self.assertEqual(model.visits.total(), 0)

    def test_matching_scenario_inputs_across_policies(self) -> None:
        arrivals = ArrivalModel(demand_multiplier=3)
        days = Scenarios((108, 109), arrivals=arrivals)
        baseline = evaluate_baseline(ImmediateChargingPolicy(), days)
        for algorithm in ("sarsa", "q_learning"):
            model = train(replace(settings(), algorithm=algorithm)).model
            frozen = evaluate_frozen(model, days, seed=23)
            for a, b in zip(baseline, frozen, strict=True):
                self.assertEqual(a.seed, b.seed)
                for field in ("offered", "admitted", "rejected",
                              "offered_requested_kwh", "capacity_violations"):
                    self.assertEqual(a.metrics[field], b.metrics[field])
                self.assertEqual(b.metrics["updates"], 0)
                self.assertEqual(b.metrics["epsilon"], 0)

    def test_unseen_command_in_visited_state(self) -> None:
        days = Scenarios((100,))
        env = next(iter(days))
        while sum(env.action_mask) == 1:
            env.step_index(0)
        encoder = TabularEncoder(days.public_info)
        table = SparseQTable(encoder)
        model = TabularModel("q_learning", 1, table)
        state = encoder.encode(env.observation)
        table.set(state, 0, -1)
        model.visits[state, 0] = 1
        episode = evaluate_frozen(model, days, seed=23)[0]
        self.assertNotEqual(episode.actions[env.current_step], 0)
        self.assertEqual(episode.metrics["unseen_state_visits"], 95)
        self.assertEqual(episode.metrics["unseen_pair_visits"], 96)
        self.assertEqual(model.visits.total(), 1)
