"""Test instrumentation on development fixtures without a forensic rerun."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf

from ev_charging.agents.dqn import DQNConfig, Update, torch
from ev_charging.deep_episode import station, train_day
from ev_charging.deep_training import LEARNERS
from experiments.balanced_run import identity
from experiments.stability_v2 import (
    Journal, ObservedDQN, ObservedDouble, recorded_day, records, stop_if_unstable,
)


class JournalTests(TestCase):
    def test_failure_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"test"
            with self.assertRaises(KeyboardInterrupt):
                with Journal(root, {}) as log:
                    log.emit("begin", seed=1)
                    raise KeyboardInterrupt
            self.assertFalse((root/"complete.json").exists())
            self.assertTrue((root/"failed.json").is_file())
            self.assertEqual(len(list(records(root))), 2)
            with self.assertRaises(FileExistsError):
                Journal(root, {})

    def test_torn_or_corrupt_record(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"test"
            log = Journal(root, {})
            log.emit("begin", seed=42)
            with log.log.open("ab") as stream:
                stream.write(b"torn")
            self.assertEqual(len(list(records(root, partial=True))), 2)
            with self.assertRaises(ValueError):
                list(records(root))
            original = log.log.read_bytes()
            self.assertIn(b'"seed":42', original)
            log.log.write_bytes(original.replace(b'"seed":42', b'"seed":43'))
            with self.assertRaises(ValueError):
                list(records(root, partial=True))

    def test_threshold_and_trigger(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"test"
            log = Journal(root, {})
            u = Update(32, 1, 32, 1, 0, 1, 1, 100000, 100100, 10, False)
            self.assertFalse(stop_if_unstable(log, 1, (u,)))
            first = replace(u, update=2, max_abs_q=100001)
            last = replace(u, update=3, max_abs_q=100002, gradient_norm=100005)
            self.assertTrue(stop_if_unstable(log, 1, (u, first, last)))
            failure = json.loads((root/"failed.json").read_text())
            self.assertEqual(failure["triggers"]["max_abs_q"], dict(first=2, peak=3))
            self.assertEqual(failure["triggers"]["gradient_norm"]["first"], 3)
            self.assertFalse((root/"complete.json").exists())
            with self.assertRaises(RuntimeError):
                log.emit("late")


@skipIf(torch is None, "optional PyTorch")
class ObserverTests(TestCase):
    def compare(self, kind, cls):
        cfg = DQNConfig(chargers=2, master=5707, run=101, batch=32)
        original, observed = LEARNERS[kind](cfg), cls(cfg)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"test"
            with Journal(root, {}) as journal:
                observed.attach(journal)
                for seed in (42, 117):
                    ref = train_day(original, seed, "development")
                    ep, updates = recorded_day(observed, station(2, seed, "development"),
                                               lambda: None)
                    self.assertEqual(ref.episode, ep)
                    self.assertEqual(ref.updates, updates)
                    self.assertEqual(identity(original), identity(observed))
                    self.assertEqual(original.replay._rng.getstate(),
                                     observed.replay._rng.getstate())
                    for a, b in zip(original.optimizer.state.values(),
                                    observed.optimizer.state.values(), strict=True):
                        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            rows = list(records(root))
            batch = [r for r in rows if r["event"] == "update"]
            self.assertEqual(len(batch), observed.updates)
            self.assertEqual(sum(r["synced"] for r in batch), observed.updates//8)
            for r in batch:
                w = r["witness"]
                self.assertEqual(w["feasible"], bool(w["mask"] >> w["action"] & 1))
                self.assertEqual(abs(w["q"]), r["max_abs_q"])
                self.assertEqual(r["q"][0], 32*9)
                self.assertEqual(r["q"][0], r["feasible"][0]+r["infeasible"][0])
                self.assertEqual(len(set(r["insertions"])), 32)
                self.assertEqual(r["lr"], cfg.learning_rate)
                self.assertLessEqual(r["saturated_penalties"], r["penalties"])

    def test_double(self):
        self.compare("double_dqn", ObservedDouble)

    def test_dqn(self):
        self.compare("dqn", ObservedDQN)
