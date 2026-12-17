"""Development diagnostic regressions without accessing held-out pools."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase, skipIf
from unittest.mock import patch

from ev_charging.agents.dqn import DQNConfig, torch
from ev_charging.deep_episode import train_day
from ev_charging.deep_training import LEARNERS, canonical, save
from ev_charging.scenarios import DEVELOPMENT
from experiments import diagnose_deep as diag


class ProtocolTests(TestCase):
    def test_separated_development_ids(self) -> None:
        for job in diag.jobs():
            seeds = set(range(job.first, job.first + job.days))
            self.assertTrue(seeds.issubset(DEVELOPMENT))
            self.assertFalse(seeds.intersection(diag.REVIEW))
        self.assertTrue(set(diag.REVIEW).issubset(DEVELOPMENT))
        self.assertEqual(len({j.name for j in diag.jobs()}), 13)

    def test_ignore_incomplete_then_reject_corruption(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            partial = root / "partial"
            partial.mkdir()
            job = diag.jobs()[0]
            save(partial / "started.json", canonical(asdict(job)))
            self.assertIsNone(diag.checked(root, job))
            complete = root / "done"
            complete.mkdir()
            digest = save(complete / "data.json", "{}")
            record = dict(job=asdict(job), hashes={"data.json": digest},
                          provenance={})
            save(complete / "complete.json", canonical(record))
            with patch.object(diag.provenance, "verify"):
                self.assertIsNotNone(diag.checked(root, job))
                with self.assertRaises(ValueError):
                    diag.checked(root, replace(job, days=1))
                (complete / "data.json").write_text("corrupt")
                with self.assertRaises(ValueError):
                    diag.checked(root, job)


@skipIf(torch is None, "optional PyTorch is absent")
class InstrumentTests(TestCase):
    def test_terminal_control(self) -> None:
        for kind in LEARNERS:
            result = diag.control(kind)
            self.assertEqual(result["updates"], 178)
            self.assertEqual(max(range(3), key=result["q"].__getitem__), 2)

    def test_observers_do_not_change_learning(self) -> None:
        cfg = DQNConfig(chargers=2, hidden=(8,), capacity=40, master=5701)
        for kind, watched in (("dqn", diag.TracedDQN),
                              ("double_dqn", diag.TracedDouble)):
            a, b = LEARNERS[kind](cfg), watched(cfg)
            for seed in (8000, 8001):
                b.begin(2, seed)
                plain = train_day(a, seed, "development")
                traced = train_day(b, seed, "development")
                self.assertEqual(plain.episode, traced.episode)
                self.assertEqual(plain.updates, traced.updates)
                self.assertEqual(b.stats["samples"], len(plain.updates)*16)
                self.assertLessEqual(b.stats["active"], b.stats["opportunities"])
                self.assertTrue(b.seen.issubset(b.penalties))
            self.assertEqual(a.online.to_json(), b.online.to_json())
            self.assertEqual(a.target.to_json(), b.target.to_json())

    def test_restart_and_timeout(self) -> None:
        cfg = DQNConfig(hidden=(), batch=4)
        job = diag.Job("tiny", "dqn", cfg, 8000, 1)
        with TemporaryDirectory() as tmp, patch.object(diag, "ROOT", Path(tmp)):
            with self.assertRaises(TimeoutError):
                diag.run(job, monotonic()-1)
            result = diag.run(job, monotonic()+60)
            with patch.object(diag, "execute", side_effect=AssertionError):
                self.assertEqual(diag.run(job, monotonic())["science"],
                                 result["science"])
            self.assertEqual(len(list(Path(tmp).rglob("failed.json"))), 1)
            self.assertEqual(len(list(Path(tmp).rglob("complete.json"))), 1)
