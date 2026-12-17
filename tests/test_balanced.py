"""Protocol tests use only synthetic data or development days."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch

from ev_charging.agents.dqn import torch
from ev_charging.deep_episode import station
from ev_charging.deep_training import LEARNERS
from ev_charging.evaluation.deep_frozen import FrozenPolicy, evaluate
from ev_charging.recording import run_episode
from experiments import balanced_run as runner
from experiments.balanced_plan import BANK, VALID, Job, advance, jobs, plan
from experiments.balanced_scoring import BASE, day, inputs, panel


class DesignTests(TestCase):
    def test_envelope(self):
        self.assertEqual(plan()["counts"], [112, 36, 80])
        self.assertEqual(len(BANK), 14)
        for s, length in enumerate([7372, 19660, 29491]):
            self.assertEqual(Job(s, "dqn", "C02", 3, 0).config.decay_decisions, length)
        choices = {"dqn": ["C00"], "double_dqn": ["C00", "C02"]}
        self.assertEqual(len(jobs(2, choices)), 60)

    def test_advancement(self):
        def rows(j):
            code = int(j.code[1:])
            return [dict(cumulative_reward=-j.n*(2 if code == 3 else 1),
                         admitted_requested_kwh=10, battery_gain_kwh=code)
                    for _ in VALID[0]]

        panel_jobs = jobs(0, {a: BANK[:4] for a in LEARNERS})
        fixture = {j: rows(j) for j in panel_jobs}
        result = advance(0, fixture)
        for key in LEARNERS:
            self.assertEqual(result["choices"][key], ["C02", "C01", "C03"])
        fixture[panel_jobs[0]].pop()
        with self.assertRaises(ValueError):
            advance(0, fixture)

    def test_unassigned(self):
        for bad in (42, 70100, 90000, True):
            with self.assertRaises(ValueError):
                inputs(1, bad, "nominal")
        with self.assertRaises(ValueError):
            inputs(2, 70300, "low")

    def test_lock(self):
        with TemporaryDirectory() as d, patch.object(runner, "ROOT", Path(d)):
            key = runner.lock("check", {"ok": 1})
            self.assertEqual(key, runner.lock("check", {"ok": 1}))
            with self.assertRaises(ValueError):
                runner.lock("check", {"ok": 0})
            clock = runner.Budget()
            clock.used = runner.LIMIT
            with self.assertRaises(TimeoutError):
                clock.check()


@skipIf(torch is None, "optional PyTorch")
class ScoringTests(TestCase):
    def test_inputs_and_shifts(self):
        for load in ("nominal", "low", "high"):
            rows = [day(2, 42, load, key, 23, True)[0] for key in [*BASE, "Random"]]
            self.assertEqual(len({r["inputs"] for r in rows}), 1)
            self.assertEqual(len({r["offered_requested_kwh"] for r in rows}), 1)
            self.assertFalse(any(r["capacity_violations"] for r in rows))
            if load == "nominal":
                ref = run_episode(station(2, 42, "development"),
                                  BASE["Immediate"]().select_action)
                self.assertEqual(rows[0]["cumulative_reward"], ref.metrics.cumulative_reward)
        self.assertLess(len(inputs(3, 42, "low", development=True)[1]),
                        len(inputs(3, 42, "high", development=True)[1]))

    def test_frozen_equivalence(self):
        for n in (1, 2, 3, 6):
            job = Job(0, "dqn", "C00", n, 0)
            agent = LEARNERS["dqn"](job.config)
            text = agent.online.to_json()
            policy = FrozenPolicy(agent.online.spec, text,
                                  runner.sha256(text.encode()).hexdigest(),
                                  agent.seeds["evaluation"])
            first, _ = panel(n, range(42, 43), "nominal", policy, 0, lambda: None, True)
            second, _ = panel(n, range(42, 43), "nominal", policy, 0, lambda: None, True)
            self.assertEqual(first, second)
            ref = evaluate(policy, n, "development", (42,))[0]
            if not ref["ties"]:
                self.assertEqual(first[0]["actions"], ref["actions"])
