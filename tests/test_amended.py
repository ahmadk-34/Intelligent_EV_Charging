"""Synthetic eligibility, compression and dispatch checks. No study fits."""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf

from ev_charging.agents.dqn import DQNConfig, torch
from ev_charging.deep_episode import station, train_day
from experiments.amended_evidence import Compressed, inspect_trace
from experiments.amended_run import (
    JOB, LEARNERS, METHODS, VALID, dispatch, eligibility, identity, jobs,
    recorded_day, stop_if_unstable,
)
from experiments.stability_v2 import Journal

CHOICES = {"dqn": ["C01", "C05", "C08"], "double_dqn": ["C06", "C01", "C00"]}


def synthetic():
    return {j: None if j == JOB else [
        dict(seed=i, battery_gain_kwh=1, capacity_violations=0,
             admitted_requested_kwh=5, cumulative_reward=-int(j.code[1:])*j.n)
        for i in VALID[1]] for j in jobs(1, CHOICES)}


class Protocol(TestCase):
    def test_dispatch(self):
        pending = dispatch(CHOICES)
        self.assertEqual(len(pending), 28)
        self.assertNotIn(JOB, pending)
        self.assertEqual(sum(j.code == "C06" for j in pending), 4)
        result = eligibility(CHOICES, synthetic())
        self.assertEqual(len(jobs(2, result["choices"])), 60)
        self.assertEqual(result["selected"], {"dqn": "C01", "double_dqn": "C00"})

    def test_all_slots(self):
        for job in jobs(1, CHOICES):
            data = synthetic()
            data[job] = None
            result = eligibility(CHOICES, data)
            self.assertNotEqual(result["selected"][job.algorithm], job.code)
        data = synthetic()
        for job in data:
            if job.algorithm == "dqn":
                data[job] = None
        with self.assertRaises(ArithmeticError):
            eligibility(CHOICES, data)

    def test_missing_and_grid(self):
        for flag in ("missing", "grid"):
            data = synthetic()
            rows = next(iter(data.values()))
            if flag == "missing":
                rows.pop()
            else:
                rows[0]["capacity_violations"] = 1
            with self.assertRaises(ValueError):
                eligibility(CHOICES, data)

    def test_codec(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with Journal(root/"raw", {}) as raw, Compressed(root/"zip", {}) as log:
                for obj in (raw, log):
                    obj.emit("initial", value=1.2345678901234567)
                    obj.fail("numerical", limit=100000)
            self.assertEqual(gzip.decompress(log.log.read_bytes()), raw.log.read_bytes())
            self.assertTrue((log.root/"failed.json").is_file())
            self.assertFalse((log.root/"complete.json").exists())
            self.assertEqual(inspect_trace(log.root, log.plain.hexdigest(), log.chain), (0, 0))
            with self.assertRaises(ValueError):
                inspect_trace(log.root, "bad", log.chain)

    @skipIf(torch is None, "optional PyTorch")
    def test_observers(self):
        for name, cls in METHODS.items():
            cfg = DQNConfig(chargers=2, master=5707, run=101, batch=32)
            raw, obs = LEARNERS[name](cfg), cls(cfg)
            with TemporaryDirectory() as d:
                with Compressed(Path(d)/"new", {}) as log:
                    obs.attach(log)
                    ref = train_day(raw, 42, "development")
                    episode, updates = recorded_day(obs, station(2, 42, "development"),
                                                    lambda: None)
                    self.assertFalse(stop_if_unstable(log, 42, updates))
                    self.assertEqual((ref.episode, ref.updates), (episode, updates))
                    self.assertEqual(identity(raw), identity(obs))
                self.assertEqual(inspect_trace(log.root, log.plain.hexdigest(),
                                               log.chain), (1, len(updates)))
