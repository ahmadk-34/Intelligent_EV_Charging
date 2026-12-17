"""Deep pipeline verification using only short explicitly allowed days."""

import json
import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ev_charging.agents.dqn import DQN, DQNConfig, torch
from ev_charging.deep_training import (
    Pilot, canonical, fit, frozen_check, means, verify,
)
from ev_charging.evaluation.deep_frozen import FrozenPolicy, evaluate
from ev_charging.training import Exploration
from experiments.run_deep_pilot import report


def small(algorithm: str = "dqn") -> Pilot:
    """Short legal fit for validation and persistence tests."""
    cfg = DQNConfig(hidden=(5,), batch=2, warmup=4, capacity=24,
                    exploration=Exploration("exponential", 0.6, 0.1, 0.99))
    return Pilot(algorithm, cfg, (60101,), (70100,), (117,))


class ProtocolTests(unittest.TestCase):
    def test_nested_config_round_trip(self) -> None:
        pilot = small()
        self.assertEqual(pilot, Pilot.parse(json.loads(canonical(asdict(pilot)))))

    def test_bad_roles_and_aliases(self) -> None:
        for kw in (dict(training=(70000,)), dict(validation=(42,)),
                   dict(training=(60000, 60000)), dict(development=(True,)),
                   dict(validation=()), dict(algorithm="unknown")):
            with self.assertRaises(ValueError):
                replace(small(), **kw)

    def test_missing_service_is_not_zero(self) -> None:
        values = means([{"metrics": {"x": x}} for x in (0.5, None, 1)])
        self.assertEqual(values["x"], dict(mean=0.75, defined=2, missing=1))
        self.assertIsNone(means([{"metrics": {"x": None}}])["x"]["mean"])

    def test_nonfinite_json_forbidden(self) -> None:
        with self.assertRaises(ValueError):
            canonical({"loss": float("nan")})


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class FrozenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot = small()
        self.agent = DQN(self.pilot.agent)
        text = self.agent.online.to_json()
        self.policy = FrozenPolicy(self.pilot.spec, text,
                                   sha256(text.encode()).hexdigest(),
                                   self.agent.seeds["evaluation"])

    def test_model_gradients_disabled_and_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            self.policy.evaluation_seed = 0
        model = self.policy.restore()
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual(model.to_json(), self.policy.text)

    def test_validation_never_invokes_learning(self) -> None:
        with patch.object(DQN, "observe", side_effect=AssertionError):
            a = frozen_check(self.agent, self.policy, self.pilot, "validation")
            b = frozen_check(self.agent, self.policy, self.pilot, "validation")
        self.assertEqual(a, b)
        self.assertEqual(self.agent.updates, 0)
        self.assertEqual(len(self.agent.replay), 0)

    def test_separate_day_rng(self) -> None:
        order = (42, 117)
        a = evaluate(self.policy, 1, "development", order)
        b = evaluate(self.policy, 1, "development", order[::-1])
        self.assertEqual(a, b[::-1])

    def test_learner_mutation_detected(self) -> None:
        def corrupt(*args):
            self.agent.ties.random()
            return []
        with patch("ev_charging.deep_training.evaluate", corrupt):
            with self.assertRaisesRegex(RuntimeError, "Learner changed"):
                frozen_check(self.agent, self.policy, self.pilot, "validation")

    def test_reject_tamper_and_wrong_station(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.policy, text=self.policy.text + " ").restore()
        with self.assertRaises(ValueError):
            evaluate(self.policy, 2, "development", (42,))
        with self.assertRaises(ValueError):
            evaluate(self.policy, 1, "training", (60001,))


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class PersistenceTests(unittest.TestCase):
    def test_both_pipelines_and_report_restore(self) -> None:
        for name in ("dqn", "double_dqn"):
            with TemporaryDirectory() as tmp:
                directory = Path(tmp) / name
                pin = fit(small(name), directory, report)
                result = verify(directory, pin)
                row = result["history"][0]
                self.assertEqual(len(row["actions"]), 96)
                self.assertEqual(row["replay_size"], 24)
                self.assertEqual(row["validation_mean"]["capacity_violations"]
                                 ["mean"], 0)
                self.assertTrue(row["updates"])
                html = (directory / "report.html").read_text()
                self.assertIn("<svg", html)
                self.assertIn("Frozen validation", html)
                with self.assertRaises(FileExistsError):
                    fit(small(name), directory, report)

    def test_verified_digest_and_artifact_rejection(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            pin = fit(small(), root, report)
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify(root, "0" * 64)
            (root / "policy_0001.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Artifact mismatch"):
                verify(root, pin)

    def test_identical_scientific_records(self) -> None:
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("one", "two")]
            for directory in paths:
                fit(small("double_dqn"), directory, report)
            for file in ("curves.json", "policy_0001.json", "report.html"):
                self.assertEqual(*[(p / file).read_bytes() for p in paths])

    def test_no_success_manifest_after_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "failed"
            with patch("ev_charging.deep_training.train_day",
                       side_effect=ArithmeticError("nonfinite")):
                with self.assertRaises(ArithmeticError):
                    fit(small(), root, report)
            self.assertTrue((root / "failure.json").is_file())
            self.assertFalse((root / "manifest.json").exists())
