"""Step 5.4C numerical, transfer, isolation and policy contracts."""

import json
import math
import subprocess
import sys
import unittest
from dataclasses import replace
from random import Random

from ev_charging.agents.network import for_station
from ev_charging.agents.network_policy import maximizers, select_uniform
from ev_charging.agents.replay import ActionMask
from ev_charging.agents.torch_network import TorchActionValueNetwork
from tests.check_torch_network import compare, examples, flat, tensor, torch


class OptionalBackendTests(unittest.TestCase):
    """Check the public failure mode without installed site packages."""

    def test_no_torch_import_required(self) -> None:
        subprocess.run([sys.executable, "-B", "-S", "-c", """
import sys
sys.path.insert(0, "src")
from ev_charging.agents.torch_network import TorchActionValueNetwork
from ev_charging.agents.network import for_station
for_station(1, 18, ()).forward([0.0] * 18)
try:
    TorchActionValueNetwork.for_station(1)
except RuntimeError as exc:
    if ".venv-torch" not in str(exc):
        raise
else:
    raise AssertionError("Expected a clear missing dependency error")
"""], check=True)


@unittest.skipIf(torch is None, "optional PyTorch is absent")
class TorchNetworkTests(unittest.TestCase):
    """Use a small linear fixture unless the test needs hidden layers."""

    def setUp(self) -> None:
        self.ref = for_station(1, 18, (), seed=1)
        self.net = TorchActionValueNetwork(self.ref)
        self.x = tensor([0.0] * 18)
        self.mask = torch.tensor([True, True, False])

    def test_equivalence_at_all_station_sizes(self) -> None:
        for i, n in enumerate((1, 2, 3, 6)):
            for j, kind in enumerate(("linear", "relu", "tanh")):
                with self.subTest(n=n, kind=kind):
                    record = compare(n, kind, i * 3 + j)
                    for decision in record["decisions"]:
                        self.assertTrue(decision["match"], decision)

    def test_configurable_depth_and_batch_axis(self) -> None:
        net = TorchActionValueNetwork.for_station(3, (5, 3, 4), "tanh")
        self.assertEqual(net.forward(tensor([0.0] * 38)).shape, (27,))
        for b in (1, 5):
            x = torch.zeros(b, 38, dtype=torch.float64)
            self.assertEqual(net.forward(x).shape, (b, 27))
        self.assertEqual(flat(net.parameters()).numel(),
                         net.spec.parameter_count)

    def test_shape_and_station_failures(self) -> None:
        for n in (True, 0, 4, 7, 1.0):
            with self.assertRaises(ValueError):
                TorchActionValueNetwork.for_station(n)
        with self.assertRaises(ValueError):
            TorchActionValueNetwork(for_station(1, 68))
        for x in (None, [0.0] * 18, tensor(1), self.x[:-1],
                  self.x[None, None, :], self.x[None, :][:0],
                  self.x.float(), self.x.long(), self.x.to("meta"),
                  self.x.to_sparse()):
            with self.assertRaises(ValueError):
                self.net.forward(x)

    def test_global_rng_unchanged_and_repeatable(self) -> None:
        state = torch.get_rng_state()
        a = TorchActionValueNetwork.for_station(2, (5,), seed=17)
        b = TorchActionValueNetwork.for_station(2, (5,), seed=17)
        x = tensor(examples(2)[0])
        for net in (a, b):
            net.forward(x).sum().backward()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(a.to_json(), b.to_json())
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p.grad.view(torch.uint8),
                                        q.grad.view(torch.uint8)))

    def test_exact_row_order_signed_zero_and_independence(self) -> None:
        self.ref.layers[0].bias = [-3.0, -0.0, 2.0]
        net = TorchActionValueNetwork(self.ref)
        copy = net.to_reference()
        self.assertEqual(net.forward(self.x).tolist(), [-3, 0, 2])
        restored = net.from_json(net.to_json(), self.ref.spec)
        expected = tensor(self.ref.parameters()).view(torch.uint8)
        saved = flat(restored.parameters()).view(torch.uint8)
        self.assertTrue(torch.equal(expected, saved))
        self.ref.layers[0].weights[0][0] = 100.0
        copy.layers[0].bias[0] = 120.0
        live = flat(net.parameters()).view(torch.uint8)
        self.assertTrue(torch.equal(expected, live))
        with torch.no_grad():
            next(net.parameters()).fill_(1.0)
        self.assertEqual(self.ref.layers[0].weights[0][0], 100.0)
        self.assertNotEqual(copy.layers[0].weights[0][0], 1.0)

    def test_reject_malformed_reference(self) -> None:
        for bad in (True, 1, math.inf, math.nan, "1"):
            self.ref.layers[0].weights[0][0] = bad
            with self.assertRaises(ValueError):
                TorchActionValueNetwork(self.ref)
        self.ref.layers.clear()
        with self.assertRaises(ValueError):
            TorchActionValueNetwork(self.ref)

    def test_json_rejects_untrusted_records(self) -> None:
        text = self.net.to_json()
        for bad in ("", b"pickle", "null", "[]" * 10000, '{"a":1,"a":2}',
                    text.replace('"float64"', '"float32"'),
                    text.replace('"seed":1', '"seed":true'),
                    text.replace('"exact"', '"padded"'),
                    text.replace('"layers":', '"extra":0,"layers":')):
            with self.assertRaises(ValueError):
                self.net.from_json(bad, self.net.spec)
        with self.assertRaises(ValueError):
            self.net.from_json(text, replace(self.net.spec, activation="tanh"))

    def test_json_rejects_transpose_and_corrupt_parameters(self) -> None:
        for field, bad in (
            ("weights", [list(r) for r in zip(*self.ref.layers[0].weights)]),
            ("bias", [0.0, 0.0]), ("bias", [0.0, False, 0.0]),
            ("bias", [math.inf] * 3), ("bias", [math.nan] * 3),
        ):
            record = json.loads(self.net.to_json())
            record["layers"][0][field] = bad
            with self.assertRaises(ValueError):
                self.net.from_json(json.dumps(record), self.net.spec)

    def test_nonfinite_inputs_and_live_parameters(self) -> None:
        for bad in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ArithmeticError):
                self.net.forward(self.x.fill_(bad))
        with torch.no_grad():
            next(self.net.parameters())[2, 0] = math.nan
        with self.assertRaises(ArithmeticError):
            self.net.select(self.x.zero_(), self.mask, Random(0))
        with self.assertRaises(ArithmeticError):
            self.net.to_json()
        with self.assertRaises(ArithmeticError):
            self.net.to_reference()

    def test_overflow_precedes_activation(self) -> None:
        for activation in ("relu", "tanh"):
            net = TorchActionValueNetwork.for_station(1, (1,), activation)
            with torch.no_grad():
                next(net.parameters()).fill_(-1e308)
            with self.assertRaises(ArithmeticError):
                net.forward(self.x.fill_(2.0))

    def test_reverse_overflow_rejected(self) -> None:
        y = self.net.forward(self.x.fill_(2.0))
        with self.assertRaises(ArithmeticError):
            y.backward(tensor([1e308, 0, 0]))

    def test_activation_boundary_and_saturation(self) -> None:
        for activation, bias in (("relu", 0.0), ("tanh", -400.0)):
            ref = for_station(1, 18, (1,), activation)
            ref.layers[0].bias[0] = bias
            net = TorchActionValueNetwork(ref)
            y = net.forward(self.x)
            torch.testing.assert_close(y, tensor(ref.forward(self.x.tolist())))
            y.sum().backward()
            self.assertEqual(list(net.parameters())[1].grad.item(), 0.0)

    def test_masked_values_and_packed_masks(self) -> None:
        mask = ActionMask.pack(self.mask.tolist())
        scores = tensor([[-2, -1, 1e200], [-3, -4, 1e200]])
        masks = torch.tensor([mask.unpack(), mask.unpack()])
        result = self.net.masked(scores, masks)
        self.assertTrue(scores.isfinite().all())
        self.assertTrue(result[:, 2].isneginf().all())
        self.assertEqual(result.argmax(1).tolist(), [1, 0])
        with self.assertRaises(ArithmeticError):
            self.net.masked(result, masks)

    def test_terminal_and_invalid_masks_do_not_consume_rng(self) -> None:
        rng = Random(4)
        state = rng.getstate()
        for mask in (self.mask.long(), self.mask[:2],
                     torch.zeros_like(self.mask), self.mask[None, :],
                     self.mask.to("meta")):
            with self.assertRaises(ValueError):
                self.net.select(self.x, mask, rng)
        self.assertEqual(rng.getstate(), state)
        with self.assertRaises(ValueError):
            self.net.masked(tensor([[1, 2, 3], [4, 5, 6]]),
                            torch.tensor([[True] * 3, [False] * 3]))

    def test_exact_ties_match_policy_draws(self) -> None:
        self.ref.layers[0].bias[2] = 1e200
        net = TorchActionValueNetwork(self.ref)
        a, b = Random(34), Random(34)
        seen = set()
        for _ in range(64):
            decision = net.select(self.x, self.mask, a)
            self.assertEqual(decision.maximizers, (0, 1))
            self.assertEqual(decision.near_ties, ())
            expected = select_uniform(self.ref, self.x.tolist(),
                                      tuple(self.mask.tolist()), b)
            self.assertEqual(decision.action, expected)
            seen.add(decision.action)
        self.assertEqual(seen, {0, 1})
        self.assertEqual(a.getstate(), b.getstate())

    def test_near_ties_do_not_consume_a_draw(self) -> None:
        self.ref.layers[0].bias = [1.0, math.nextafter(1.0, 2.0), 2.0]
        rng = Random(55)
        state = rng.getstate()
        decision = TorchActionValueNetwork(self.ref).select(
            self.x, self.mask, rng)
        self.assertEqual(decision.action, 1)
        self.assertEqual(decision.maximizers, (1,))
        self.assertEqual(decision.near_ties, (0,))
        self.assertEqual(rng.getstate(), state)

    def test_tanh_rounding_can_split_an_exact_tie(self) -> None:
        ref = for_station(1, 18, (1,), "tanh")
        ref.layers[0].bias = [1e-18]
        ref.layers[1].weights = [[0.0], [1.0], [2.0]]
        values = ref.forward(self.x.tolist())
        self.assertEqual(maximizers(values, tuple(self.mask.tolist())), (0, 1))
        result = TorchActionValueNetwork(ref).select(
            self.x, self.mask, Random(3))
        self.assertEqual(result.maximizers, (1,))
        self.assertEqual(result.near_ties, (0,))

    def test_hand_losses_and_sparse_output_gradients(self) -> None:
        for delta, individual, gradient in (
            (None, [2, 0.5], [1, -0.5]), (1.0, [1.5, 0.5], [0.5, -0.5]),
        ):
            values = tensor([[3, 4, 5], [8, -2, 1]]).requires_grad_()
            args = (values, self.mask.repeat(2, 1),
                    torch.tensor([0, 1]), tensor([1, -1]))
            rows = self.net.action_loss(*args, huber_delta=delta,
                                        reduction="none")
            self.assertEqual(rows.tolist(), individual)
            mean = self.net.action_loss(*args, huber_delta=delta)
            self.assertEqual(mean.item(), sum(individual) / 2)
            mean.backward()
            self.assertEqual(values.grad.tolist(),
                             [[gradient[0], 0, 0], [0, gradient[1], 0]])

    def test_invalid_loss_inputs(self) -> None:
        y = self.net.forward(self.x[None, :])
        args = [y, self.mask[None, :], torch.tensor([0]), tensor([0])]
        for index, bad in (
            (0, y[0]), (0, y.float()), (0, y + math.inf),
            (1, self.mask), (1, self.mask[None, :].long()),
            (2, torch.tensor([True])), (2, torch.tensor([-1])),
            (2, torch.tensor([2])), (2, torch.tensor([3])),
            (3, tensor([0]).requires_grad_()), (3, tensor([[0]])),
            (3, tensor([math.nan])), (3, tensor([0]).float()),
        ):
            changed = args.copy()
            changed[index] = bad
            with self.assertRaises((ValueError, ArithmeticError)):
                self.net.action_loss(*changed)
        for delta in (True, 0, -1, math.nan, math.inf, "1"):
            with self.assertRaises(ValueError):
                self.net.action_loss(*args, huber_delta=delta)
        with self.assertRaises(ValueError):
            self.net.action_loss(*args, reduction="sum")
        with self.assertRaises(ArithmeticError):
            self.net.action_loss(*args[:3], tensor([1e308]))
