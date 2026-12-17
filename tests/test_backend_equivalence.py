"""Independent audit regressions on tiny fixtures."""

import unittest
from random import Random

from ev_charging.agents.network import for_station
from ev_charging.agents.torch_network import TorchActionValueNetwork
from tests.check_backend_equivalence import close, gradient_check, torch


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class AuditTests(unittest.TestCase):
    """Check numerical criteria, independence and tie consequences."""

    def test_absolute_floor_and_rejections(self) -> None:
        self.assertEqual(close(1e-12, 0), 1e-12)
        for value in (1.1e-12, float("nan"), float("inf")):
            with self.assertRaises(AssertionError):
                close(value, 0)

    def test_kink_is_detected(self) -> None:
        ref = for_station(1, 18, (4, 3), "relu", 41)
        with self.assertRaisesRegex(AssertionError, "finite difference.*True"):
            gradient_check(ref, False)

    def test_every_layer_has_both_coordinate_checks(self) -> None:
        for kind in ("relu", "tanh"):
            ref = for_station(1, 18, (4, 3), kind, 41)
            for layer in ref.layers:
                layer.bias = [0.125] * len(layer.bias)
            before = ref.parameters()
            for robust in (True, False):
                check = gradient_check(ref, robust)
                self.assertEqual(check["coordinates"], 6)
                self.assertEqual(before, ref.parameters())

    def test_tie_split_shifts_future_draws(self) -> None:
        ref = for_station(1, 18, (1,), "tanh")
        ref.layers[0].bias = [1e-18]
        ref.layers[1].weights = [[0.0], [1.0], [2.0]]
        a, b = Random(42), Random(42)
        x = torch.zeros(18, dtype=torch.float64)
        mask = torch.tensor([True, True, False])
        a.choice((0, 1))
        result = TorchActionValueNetwork(ref).select(x, mask, b)
        self.assertEqual(result.near_ties, (0,))
        self.assertNotEqual(a.getstate(), b.getstate())

    def test_large_safe_margin(self) -> None:
        ref = for_station(1, 18, ())
        ref.layers[0].bias = [4.0, 4.0 + 1e-8, 1e6]
        net = TorchActionValueNetwork(ref)
        result = net.select(torch.zeros(18, dtype=torch.float64),
                            torch.tensor([True, True, False]), Random(2))
        self.assertEqual((result.maximizers, result.near_ties), ((1,), ()))
