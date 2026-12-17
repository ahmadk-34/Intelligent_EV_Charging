"""Step 5.2 tests for the action-out value network and masked selection."""

import unittest
from dataclasses import replace
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from ev_charging.agents.features import (
    StationFeatureEncoder, feasibility,
)
from ev_charging.agents.network import (
    ActionValueNetwork,
    DenseLayer,
    NetworkSpec,
    for_station,
    huber,
    masked_values,
    select,
    select_batch,
    squared_error,
)
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

SIZES = (1, 2, 3, 6)
DIMS = {1: 18, 2: 28, 3: 38, 6: 68}
OUTPUTS = {1: 3, 2: 9, 3: 27, 6: 729}
PARAMS_128 = {1: 19_331, 2: 21_385, 3: 24_987, 6: 119_385}


def episode(chargers: int, seed: int = 100, multiplier: float = 1.0):
    """A development-seed environment for integration diagnostics."""
    cfg = replace(SimulationConfig.for_station(chargers), random_seed=seed)
    offers = ArrivalModel(demand_multiplier=multiplier).generate(cfg)
    return ChargingStationEnv(cfg, offers, generate_prices(cfg))


def wired() -> ActionValueNetwork:
    """A two-layer network with explicit weights for hand calculation."""
    net = ActionValueNetwork(NetworkSpec(2, 2, (2,), "relu"))
    net.layers[0] = DenseLayer([[1.0, -2.0], [0.5, 0.25]], [0.5, -1.0])
    net.layers[1] = DenseLayer([[2.0, -1.0], [0.0, 3.0]], [-0.5, 1.0])
    return net


class ShapeTests(unittest.TestCase):
    """Widths and parameter counts for every approved station size."""

    def test_dimensions_for_every_station_size(self) -> None:
        for n in SIZES:
            net = for_station(n, DIMS[n])
            self.assertEqual(net.inputs, DIMS[n])
            self.assertEqual(net.outputs, OUTPUTS[n])
            self.assertEqual(net.outputs, 3 ** n)
            self.assertEqual(len(net.forward([0.0] * DIMS[n])), OUTPUTS[n])

    def test_output_width_matches_the_feature_encoder_and_catalogue(
        self,
    ) -> None:
        for n in SIZES:
            env = episode(n)
            encoder = StationFeatureEncoder(env.public_info)
            net = for_station(n, encoder.dimension)
            self.assertEqual(net.inputs, encoder.dimension)
            self.assertEqual(net.outputs, len(env.public_info.action_space))

    def test_parameter_count_formula(self) -> None:
        for n in SIZES:
            net = for_station(n, DIMS[n], hidden=(128, 128))
            widths = (DIMS[n], 128, 128, OUTPUTS[n])
            expected = sum(a * b + b for a, b in zip(widths, widths[1:]))
            self.assertEqual(net.parameter_count, expected)
            self.assertEqual(net.parameter_count, PARAMS_128[n])
            self.assertEqual(net.spec.parameter_count, expected)
            self.assertEqual(len(net.parameters()), expected)

    def test_linear_control_has_no_hidden_layer(self) -> None:
        for n in SIZES:
            net = for_station(n, DIMS[n], hidden=())
            self.assertEqual(len(net.layers), 1)
            self.assertEqual(net.parameter_count,
                             DIMS[n] * OUTPUTS[n] + OUTPUTS[n])

    def test_configurable_depth_and_width(self) -> None:
        net = for_station(3, 38, hidden=(8, 16, 32))
        self.assertEqual([layer.shape for layer in net.layers],
                         [(8, 38), (16, 8), (32, 16), (27, 32)])

    def test_spec_rejects_invalid_shapes(self) -> None:
        for kwargs in ({"inputs": 0}, {"outputs": 0}, {"inputs": 1.5},
                       {"hidden": (0,)}, {"hidden": [4]},
                       {"activation": "sigmoid"}, {"seed": "x"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                NetworkSpec(**{"inputs": 4, "outputs": 2, **kwargs})
        for bad in (0, 4, 7, 1.0, True):
            with self.assertRaises(ValueError):
                for_station(bad, 18)


class ForwardTests(unittest.TestCase):
    """Hand-calculated passes and numerical hygiene."""

    def test_hand_calculated_forward_pass_with_relu_cutoff(self) -> None:
        # z1 = [1*1 - 2*2 + 0.5, 0.5*1 + 0.25*2 - 1] = [-2.5, 0]
        # relu(z1) = [0, 0]; q = b2 = [-0.5, 1.0]
        pre, post = wired().activations([1.0, 2.0])
        self.assertEqual(pre[0], [-2.5, 0.0])
        self.assertEqual(post[1], [0.0, 0.0])
        self.assertEqual(wired().forward([1.0, 2.0]), [-0.5, 1.0])

    def test_hand_calculated_forward_pass_through_the_linear_region(
        self,
    ) -> None:
        net = wired()
        pre, post = net.activations([2.0, 0.5])
        self.assertEqual(pre[0], [1.5, 0.125])
        self.assertEqual(post[1], [1.5, 0.125])
        # q = [2*1.5 - 1*0.125 - 0.5, 0*1.5 + 3*0.125 + 1.0]
        self.assertEqual(net.forward([2.0, 0.5]), [2.375, 1.375])

    def test_hand_calculated_tanh_pass(self) -> None:
        net = ActionValueNetwork(NetworkSpec(1, 1, (1,), "tanh"))
        net.layers[0] = DenseLayer([[1.0]], [0.0])
        net.layers[1] = DenseLayer([[2.0]], [-1.0])
        # tanh(0) = 0 exactly, so q = 2*0 - 1 = -1.
        self.assertEqual(net.forward([0.0]), [-1.0])
        self.assertAlmostEqual(net.forward([1.0])[0],
                               2 * 0.7615941559557649 - 1.0)

    def test_outputs_are_finite_for_every_station_size(self) -> None:
        for n in SIZES:
            net = for_station(n, DIMS[n], seed=3)
            for row in ([0.0] * DIMS[n], [1.0] * DIMS[n],
                        [0.5] * DIMS[n]):
                values = net.forward(row)
                self.assertEqual(len(values), OUTPUTS[n])
                self.assertTrue(all(map(isfinite, values)))

    def test_outputs_can_be_negative(self) -> None:
        # Every return in this MDP is at most zero, so the head must be
        # able to represent negative values. A linear output can.
        net = for_station(1, 18, hidden=())
        net.layers[-1] = DenseLayer([[0.0] * 18 for _ in range(3)],
                                    [-120.0, -95.5, -0.25])
        self.assertEqual(net.forward([0.0] * 18), [-120.0, -95.5, -0.25])
        wide = for_station(2, 28, seed=11)
        values = [v for row in [[0.3] * 28, [0.9] * 28]
                  for v in wide.forward(row)]
        self.assertTrue(any(v < 0 for v in values))

    def test_batch_matches_row_by_row(self) -> None:
        net = for_station(2, 28, seed=5)
        batch = [[0.1] * 28, [0.9] * 28, [0.0] * 28]
        rows = net.forward_batch(batch)
        self.assertEqual(len(rows), 3)
        for row, expected in zip(rows, batch, strict=True):
            self.assertEqual(row, net.forward(expected))

    def test_rejects_invalid_shapes_and_nonfinite_inputs(self) -> None:
        net = for_station(1, 18)
        for bad in ([0.0] * 17, [0.0] * 19, [], "x" * 18, b"x" * 18,
                    ([0.0] * 17) + [float("nan")],
                    ([0.0] * 17) + [float("inf")],
                    ([0.0] * 17) + [True]):
            with self.assertRaises(ValueError, msg=repr(bad)[:40]):
                net.forward(bad)
        with self.assertRaises(ValueError):
            net.forward_batch([])


class GradientTests(unittest.TestCase):
    """Backpropagation agrees with hand arithmetic and finite differences."""

    def test_hand_calculated_backward_pass(self) -> None:
        grads = wired().backward([2.0, 0.5], [1.0, 0.0])
        # Output layer: dW = delta * a1^T with a1 = [1.5, 0.125].
        self.assertEqual(grads[1][0], [[1.5, 0.125], [0.0, 0.0]])
        self.assertEqual(grads[1][1], [1.0, 0.0])
        # Upstream = W2^T delta = [2, -1]; relu' = [1, 1] (both positive).
        self.assertEqual(grads[0][1], [2.0, -1.0])
        self.assertEqual(grads[0][0], [[4.0, 1.0], [-2.0, -0.5]])

    def test_only_the_taken_action_moves_its_output_row(self) -> None:
        # Lecture 8 p. 11: the other outputs are left alone.
        grads = wired().backward([2.0, 0.5], [0.0, 1.0])
        self.assertEqual(grads[1][0][0], [0.0, 0.0])
        self.assertNotEqual(grads[1][0][1], [0.0, 0.0])

    def test_relu_blocks_gradient_below_the_cutoff(self) -> None:
        grads = wired().backward([1.0, 2.0], [1.0, 0.0])
        self.assertEqual(grads[0][0], [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(grads[0][1], [0.0, 0.0])

    def test_gradients_match_finite_differences(self) -> None:
        net = ActionValueNetwork(NetworkSpec(4, 3, (5, 4), "tanh", seed=2))
        x = [0.2, -0.4, 0.9, 0.1]
        taken, eps = 1, 1e-6
        grads = net.backward(x, [1.0 if i == taken else 0.0
                                 for i in range(3)])
        for depth, layer in enumerate(net.layers):
            for o in range(layer.shape[0]):
                for i in range(layer.shape[1]):
                    original = layer.weights[o][i]
                    layer.weights[o][i] = original + eps
                    up = net.forward(x)[taken]
                    layer.weights[o][i] = original - eps
                    down = net.forward(x)[taken]
                    layer.weights[o][i] = original
                    self.assertAlmostEqual(
                        (up - down) / (2 * eps), grads[depth][0][o][i],
                        places=5, msg=f"layer {depth} w[{o}][{i}]",
                    )

    def test_gradient_reaches_every_layer(self) -> None:
        net = ActionValueNetwork(NetworkSpec(6, 4, (5, 5), "tanh", seed=1))
        grads = net.backward([0.5] * 6, [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(len(grads), 3)
        for depth, (weights, bias) in enumerate(grads):
            self.assertEqual(len(weights), net.layers[depth].shape[0])
            self.assertEqual(len(weights[0]), net.layers[depth].shape[1])
            self.assertTrue(any(any(r) for r in weights), f"layer {depth}")
            self.assertEqual(len(bias), net.layers[depth].shape[0])

    def test_backward_rejects_bad_gradients(self) -> None:
        net = for_station(1, 18)
        for bad in ([1.0, 0.0], [1.0] * 4, [float("nan"), 0.0, 0.0]):
            with self.assertRaises(ValueError):
                net.backward([0.0] * 18, bad)


class NumericalSafetyTests(unittest.TestCase):
    """Detect failures even when a cutoff would mask the bad value."""

    def test_corrupted_parameters_fail_in_both_directions(self) -> None:
        for activation in ("relu", "tanh"):
            for bad in (float("nan"), float("inf"), -float("inf")):
                for bias in (True, False):
                    spec = NetworkSpec(1, 1, (1,), activation)
                    net = ActionValueNetwork(spec)
                    layer = net.layers[0]
                    (layer.bias if bias else layer.weights[0])[0] = bad
                    with self.assertRaises(ValueError):
                        net.forward([1.0])
                    with self.assertRaises(ValueError):
                        net.backward([1.0], [1.0])

    def test_overflow_before_cutoff_and_at_prediction(self) -> None:
        for hidden in ((1,), ()):
            net = ActionValueNetwork(NetworkSpec(1, 1, hidden))
            net.layers[0].weights[0][0] = -1e308
            with self.assertRaises(ArithmeticError):
                net.forward([2.0])

    def test_nonfinite_activation_is_detected_at_source(self) -> None:
        with patch("ev_charging.agents.network._activate",
                   return_value=[float("nan"), 0.0]):
            with self.assertRaisesRegex(ArithmeticError, "activation"):
                wired().forward([1.0, 2.0])

    def test_finite_inputs_can_overflow_gradients(self) -> None:
        linear = ActionValueNetwork(NetworkSpec(1, 1, ()))
        linear.layers[0].weights[0][0] = 0.0
        with self.assertRaisesRegex(ArithmeticError, "weight gradient"):
            linear.backward([1e308], [2.0])
        deep = ActionValueNetwork(NetworkSpec(1, 1, (1,)))
        deep.layers[1].weights[0][0] = 1e308
        with self.assertRaisesRegex(ArithmeticError, "backpropagated"):
            deep.backward([0.0], [2.0])

    def test_losses_refuse_invalid_operands_and_overflow(self) -> None:
        for loss in (squared_error, huber):
            for bad in (True, None, "1", float("nan"), float("inf"),
                        -float("inf"), 10 ** 400):
                with self.assertRaises(ValueError):
                    loss(bad, 0.0)
                with self.assertRaises(ValueError):
                    loss(0.0, bad)
            with self.assertRaises(ArithmeticError):
                loss(1e308, -1e308)
        with self.assertRaises(ArithmeticError):
            squared_error(1e308, 0.0)
        with self.assertRaises(ArithmeticError):
            huber(1e308, 0.0, delta=10.0)
        with self.assertRaises(ValueError):
            huber(0.0, 0.0, delta=True)


class LossTests(unittest.TestCase):
    """Mean squared error and Huber, with their derivatives."""

    def test_squared_error(self) -> None:
        self.assertEqual(squared_error(2.0, 5.0), (4.5, -3.0))
        self.assertEqual(squared_error(5.0, 5.0), (0.0, 0.0))

    def test_huber_is_quadratic_inside_delta_and_linear_outside(self) -> None:
        self.assertEqual(huber(4.5, 5.0), (0.125, -0.5))
        self.assertEqual(huber(2.0, 5.0), (2.5, -1.0))
        self.assertEqual(huber(8.0, 5.0), (2.5, 1.0))
        # Huber caps the gradient; squared error does not.
        self.assertEqual(abs(huber(-95.0, 5.0)[1]), 1.0)
        self.assertEqual(abs(squared_error(-95.0, 5.0)[1]), 100.0)

    def test_huber_matches_squared_error_near_zero(self) -> None:
        for predicted in (4.6, 5.0, 5.4):
            self.assertAlmostEqual(huber(predicted, 5.0)[0],
                                   squared_error(predicted, 5.0)[0])

    def test_huber_rejects_bad_delta(self) -> None:
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                huber(1.0, 2.0, bad)


class SelectionTests(unittest.TestCase):
    """A mask, not a weight value, decides what can be chosen."""

    def test_infeasible_actions_with_high_scores_are_never_selected(
        self,
    ) -> None:
        net = for_station(2, 28, hidden=())
        mask = (False, False, True, False, False, False, False, False, True)
        # Give every infeasible command an overwhelming constant score.
        net.layers[-1] = DenseLayer(
            [[0.0] * 28 for _ in range(9)],
            [999.0 if not allowed else -999.0 for allowed in mask],
        )
        chosen = select(net, [0.0] * 28, mask)
        self.assertIn(chosen, (2, 8))
        self.assertTrue(mask[chosen])
        values = masked_values(net, [0.0] * 28, mask)
        for value, allowed in zip(values, mask, strict=True):
            self.assertEqual(value == float("-inf"), not allowed)

    def test_tie_breaking_is_reproducible_on_the_lowest_index(self) -> None:
        net = for_station(2, 28, hidden=())
        net.layers[-1] = DenseLayer([[0.0] * 28 for _ in range(9)],
                                    [1.0] * 9)
        mask = (False, True, True, True, False, False, False, False, False)
        for _ in range(5):
            self.assertEqual(select(net, [0.0] * 28, mask), 1)

    def test_terminal_selection_is_rejected(self) -> None:
        net = for_station(1, 18)
        with self.assertRaises(ValueError):
            select(net, [0.0] * 18, (False, False, False))

    def test_selection_rejects_invalid_masks(self) -> None:
        net = for_station(1, 18)
        for bad in ((True, True), (True,) * 4, (1, 0, 0), ("a", "b", "c")):
            with self.assertRaises(ValueError, msg=str(bad)):
                select(net, [0.0] * 18, bad)
        with self.assertRaises(ValueError):
            masked_values(net, [0.0] * 18, (True, True))
        with self.assertRaises(ValueError):
            masked_values(net, [0.0] * 18, (1, 0, 0))

    def test_batched_selection(self) -> None:
        net = for_station(2, 28, seed=4)
        batch = [[0.1] * 28, [0.5] * 28, [0.9] * 28]
        masks = [(True,) + (False,) * 8,
                 (False, True) + (False,) * 7,
                 (True,) * 9]
        chosen = select_batch(net, batch, masks)
        self.assertEqual(chosen[:2], [0, 1])
        self.assertTrue(masks[2][chosen[2]])
        for row, mask, index in zip(batch, masks, chosen, strict=True):
            self.assertEqual(index, select(net, row, mask))

    def test_batched_selection_rejects_mismatched_lengths(self) -> None:
        net = for_station(1, 18)
        with self.assertRaises(ValueError):
            select_batch(net, [[0.0] * 18], [(True, False, False)] * 2)
        with self.assertRaises(ValueError):
            select_batch(net, [], [])


class ReproducibilityTests(unittest.TestCase):
    """Same seed, same weights. Different instances stay independent."""

    def test_same_seed_gives_identical_parameters(self) -> None:
        a = for_station(3, 38, seed=42)
        b = for_station(3, 38, seed=42)
        self.assertEqual(a.parameters(), b.parameters())
        self.assertEqual(a.forward([0.3] * 38), b.forward([0.3] * 38))

    def test_different_seeds_give_different_parameters(self) -> None:
        a = for_station(3, 38, seed=1)
        b = for_station(3, 38, seed=2)
        self.assertNotEqual(a.parameters(), b.parameters())

    def test_instances_are_independent(self) -> None:
        a = for_station(1, 18, seed=7)
        b = for_station(1, 18, seed=7)
        before = b.parameters()
        a.layers[0].weights[0][0] += 5.0
        a.layers[-1].bias[0] -= 3.0
        self.assertEqual(b.parameters(), before)
        self.assertNotEqual(a.parameters(), before)

    def test_initial_biases_are_zero_and_weights_are_scaled(self) -> None:
        net = for_station(6, 68, hidden=(64,), seed=0)
        for layer in net.layers:
            self.assertEqual(set(layer.bias), {0.0})
        first = [w for row in net.layers[0].weights for w in row]
        self.assertTrue(all(abs(w) < 2.0 for w in first))
        self.assertTrue(any(w < 0 for w in first))
        self.assertTrue(any(w > 0 for w in first))


class IntegrationTests(unittest.TestCase):
    """The network runs beside the approved encoder and simulator."""

    def test_full_episode_with_masked_network_selection(self) -> None:
        for n in SIZES:
            env = episode(n)
            encoder = StationFeatureEncoder(env.public_info)
            net = for_station(n, encoder.dimension, hidden=(16,), seed=n)
            obs = env.reset()
            steps = 0
            while not env.terminated:
                mask = feasibility(obs, env.public_info).feasible
                self.assertEqual(mask, obs.action_mask)
                index = select(net, encoder.encode(obs), mask)
                self.assertTrue(obs.action_mask[index])
                obs, *_ = env.step_index(index)
                steps += 1
            self.assertEqual(steps, 96)
            # The terminal observation encodes, but admits no action.
            with self.assertRaises(ValueError):
                select(net, encoder.encode(obs),
                       feasibility(obs, env.public_info).feasible)

    def test_encoder_output_feeds_the_network_unchanged(self) -> None:
        env = episode(3)
        encoder = StationFeatureEncoder(env.public_info)
        net = for_station(3, encoder.dimension, hidden=(8,))
        features = encoder.encode(env.reset())
        self.assertEqual(len(features), net.inputs)
        self.assertEqual(len(net.forward(features)), net.outputs)

    def test_padded_layout_needs_its_own_network_width(self) -> None:
        env = episode(2)
        padded = StationFeatureEncoder(env.public_info, layout="padded")
        exact = for_station(2, 28)
        with self.assertRaises(ValueError):
            exact.forward(padded.encode(env.reset()))
        wide = for_station(2, padded.dimension)
        self.assertEqual(len(wide.forward(padded.encode(env.reset()))), 9)

    def test_encoder_and_catalogue_do_not_depend_on_the_network(self) -> None:
        """The required independence runs encoder-to-network, not back."""
        from ev_charging import provenance as pv
        for module in ("ev_charging.agents.features",
                       "ev_charging.environment.station"):
            self.assertNotIn("ev_charging.agents.network",
                             pv.closure((module,)), module)

    def test_network_declares_no_direct_environment_import(self) -> None:
        """network.py reuses only the masking helpers, nothing stateful."""
        import ast
        tree = ast.parse(Path("src/ev_charging/agents/network.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
        project = {m for m in imported if m.startswith("ev_charging")}
        self.assertEqual(project, {"ev_charging.agents.features"})

    def test_a_network_is_built_from_two_integers_alone(self) -> None:
        """No encoder, environment or catalogue object is required."""
        net = ActionValueNetwork(NetworkSpec(inputs=38, outputs=27))
        self.assertEqual((net.inputs, net.outputs), (38, 27))
        self.assertEqual(len(net.forward([0.0] * 38)), 27)


if __name__ == "__main__":
    unittest.main()
