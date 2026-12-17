"""Strict policy format and complete round-trip verification."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_training import settings
from ev_charging.agents.model import load_model, save_model
from ev_charging.agents.tabular import TabularEncoder
from ev_charging.evaluation.frozen import evaluate_frozen
from ev_charging.scenarios import Scenarios
from ev_charging.training import train


class ModelTests(unittest.TestCase):
    """Exercise policy files in isolated temporary directories."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "policy.json"
        self.days = Scenarios((100,))
        self.encoder = TabularEncoder(self.days.public_info, time_bin_steps=4,
                                      price_edges=(0.5,), remaining_edges=())

    def test_round_trip_all_estimates_and_behavior(self) -> None:
        for algorithm in ("q_learning", "sarsa"):
            config = replace(settings(), algorithm=algorithm,
                             initial_value=-1.5)
            model = train(config, encoder=self.encoder).model
            state = self.encoder.encode(next(iter(self.days)).observation)
            model.table.set(state, 2, -1.5)  # Explicit unvisited default.
            path = self.path.with_name(algorithm + ".json")
            save_model(model, path)
            restored = load_model(
                path, encoder=self.encoder, discount_factor=1,
            )
            self.assertEqual(restored.algorithm, algorithm)
            self.assertEqual(restored.table.encoder, self.encoder)
            self.assertEqual(restored.table.initial_value, -1.5)
            self.assertEqual(restored.visits, model.visits)
            self.assertEqual(list(restored.table.entries()),
                             list(model.table.entries()))
            self.assertIsNot(restored.table, model.table)
            days = Scenarios((108, 109))
            self.assertEqual(evaluate_frozen(restored, days, seed=23),
                             evaluate_frozen(model, days, seed=23))
            with self.assertRaises(FileExistsError):
                save_model(model, path)

    def test_incompatibility(self) -> None:
        model = train(settings(), encoder=self.encoder).model
        save_model(model, self.path)
        info = replace(self.encoder.public_info, action_space=((0,), (5.5,)))
        for encoder in (replace(self.encoder, time_bin_steps=1),
                        replace(self.encoder, public_info=info)):
            with self.assertRaises(ValueError):
                load_model(self.path, encoder=encoder)
        with self.assertRaises(ValueError):
            load_model(self.path, discount_factor=0.9)
        with self.assertRaises(ValueError):
            evaluate_frozen(replace(model, discount_factor=0.9),
                            self.days, seed=23)

    def test_invalid_json_and_duplicate_fields(self) -> None:
        for text in ("{", "[]", "null", '{"format":1,"format":2}'):
            self.path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model(self.path)

    def test_reject_corrupted_schema_and_pairs(self) -> None:
        model = train(replace(settings(), days=Scenarios((102,)))).model
        save_model(model, self.path)
        original = self.path.read_text(encoding="utf-8")
        for mutate in (
            lambda p: p.update(format="future"),
            lambda p: p.update(algorithm="other"),
            lambda p: p.update(discount_factor=True),
            lambda p: p.update(initial_value=float("nan")),
            lambda p: p.update(extra="unknown"),
            lambda p: p["encoder"].pop("time_bin_steps"),
            lambda p: p["encoder"]["public_info"].pop("shortage_penalty"),
            lambda p: p["encoder"]["public_info"].update(action_space=[[1]]),
            lambda p: p["encoder"].update(price_edges=[1, 0]),
            lambda p: p["entries"].append(p["entries"][0]),
            lambda p: p["entries"][0].pop(),
            lambda p: p["entries"][0][0].update(time_bin=-1),
            lambda p: p["entries"][0][0].update(price_bin=True),
            lambda p: p["entries"][0][0].update(urgency="bad"),
            lambda p: p["entries"][0][0].update(energy_bin=1),
            lambda p: p["entries"][0].__setitem__(1, 3),
            lambda p: p["entries"][0].__setitem__(1, 2),
            lambda p: p["entries"][0].__setitem__(2, float("inf")),
            lambda p: p["entries"][0].__setitem__(3, -1),
        ):
            payload = json.loads(original)
            mutate(payload)
            self.path.write_text(json.dumps(payload), encoding="utf-8")
            with self.subTest(change=mutate), self.assertRaises(ValueError):
                load_model(self.path)
