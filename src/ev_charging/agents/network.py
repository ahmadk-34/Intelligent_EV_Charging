"""Action-out value networks for the multi-charger charging MDP.

Step 5.2 architecture only. A fully connected network maps one encoded
observation to one value per **permanent** joint command, following
Lecture 8 p. 11, and a mask drives infeasible commands out of selection.
No replay buffer, no target network and no training loop live here.

The implementation uses only the standard library. It is the project's
mathematical reference. Replay comparisons apply to a pinned runtime.
The affine maps take only numerical vectors. Selection helpers below
import masking utilities from the feature module.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, isfinite, sqrt
from random import Random

from ev_charging.agents.features import best_feasible_index, masked_scores

ACTIVATIONS = ("relu", "tanh")
Vector = list[float]
Matrix = list[list[float]]


def _finite(value: float) -> bool:
    """Reject booleans, non-numeric inputs and non-finite readings."""
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def _check_result(values: Sequence[float], name: str) -> None:
    """Stop at the failing stage before a cutoff can hide overflow."""
    if not all(map(isfinite, values)):
        raise ArithmeticError(f"Nonfinite {name}")


def _activate(name: str, values: Vector) -> Vector:
    """Apply the hidden non-linearity elementwise."""
    if name == "relu":
        return [v if v > 0 else 0.0 for v in values]
    return [(2.0 / (1.0 + exp(-2.0 * v)) - 1.0) if -350 < v < 350
            else (1.0 if v > 0 else -1.0) for v in values]


def _derivative(name: str, pre: Vector, post: Vector) -> Vector:
    """Elementwise derivative evaluated at the pre-activation values."""
    if name == "relu":
        return [1.0 if v > 0 else 0.0 for v in pre]
    return [1.0 - a * a for a in post]


@dataclass(frozen=True, slots=True)
class NetworkSpec:
    """A reproducible architecture description.

    ``hidden`` may be empty, which gives a purely linear action-value
    model. That is the Lecture 7 p. 23 linear case and is useful as a
    control: it isolates what the non-linearity actually contributes.
    """

    inputs: int
    outputs: int
    hidden: tuple[int, ...] = (128, 128)
    activation: str = "relu"
    seed: int = 0

    def __post_init__(self) -> None:
        """Reject shapes that cannot describe a usable network."""
        if type(self.inputs) is not int or self.inputs < 1:
            raise ValueError("inputs must be a positive integer")
        if type(self.outputs) is not int or self.outputs < 1:
            raise ValueError("outputs must be a positive integer")
        if type(self.hidden) is not tuple or any(
            type(h) is not int or h < 1 for h in self.hidden
        ):
            raise ValueError("hidden must be a tuple of positive integers")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")

    @property
    def widths(self) -> tuple[int, ...]:
        """Layer widths from input to output inclusive."""
        return (self.inputs, *self.hidden, self.outputs)

    @property
    def parameter_count(self) -> int:
        """Weights plus biases, summed over layers: sum(n_in*n_out + n_out)."""
        w = self.widths
        return sum(a * b + b for a, b in zip(w, w[1:], strict=False))


@dataclass(slots=True)
class DenseLayer:
    """One affine map ``z = W a + b`` with ``W`` stored row per output."""

    weights: Matrix
    bias: Vector

    @property
    def shape(self) -> tuple[int, int]:
        """(outputs, inputs)."""
        return len(self.weights), len(self.weights[0])

    def forward(self, values: Vector) -> Vector:
        """Affine part only; the non-linearity is applied by the network."""
        if (not all(map(_finite, self.bias))
                or not all(all(map(_finite, row)) for row in self.weights)):
            raise ValueError("Network parameters must be finite")
        z = [sum(w * v for w, v in zip(row, values, strict=True)) + b
             for row, b in zip(self.weights, self.bias, strict=True)]
        _check_result(z, "preactivation")
        return z


class ActionValueNetwork:
    """Fully connected network with one linear output per joint command.

    The output layer is deliberately affine with zero initial bias, so the
    network can represent the negative action values this MDP produces:
    reward is minus a bill minus a shortage penalty, so every return is at
    most zero.
    """

    def __init__(self, spec: NetworkSpec) -> None:
        """Initialize deterministically from ``spec.seed``."""
        self.spec = spec
        rng = Random(spec.seed)
        widths = spec.widths
        self.layers: list[DenseLayer] = []
        for depth, (fan_in, fan_out) in enumerate(
            zip(widths, widths[1:], strict=False)
        ):
            last = depth == len(widths) - 2
            # He scaling for hidden ReLUs, inverse fan-in variance otherwise.
            gain = 2.0 if (spec.activation == "relu" and not last) else 1.0
            sigma = sqrt(gain / fan_in)
            self.layers.append(DenseLayer(
                weights=[[rng.gauss(0.0, sigma) for _ in range(fan_in)]
                         for _ in range(fan_out)],
                bias=[0.0] * fan_out,
            ))

    # -------------------------------------------------------------- shape

    @property
    def inputs(self) -> int:
        """Expected feature width."""
        return self.spec.inputs

    @property
    def outputs(self) -> int:
        """Number of permanent joint commands scored."""
        return self.spec.outputs

    @property
    def parameter_count(self) -> int:
        """Counted from the materialized layers, not from the spec."""
        return sum(len(layer.bias) * (layer.shape[1] + 1)
                   for layer in self.layers)

    def parameters(self) -> list[float]:
        """Every weight then every bias, layer by layer, in a flat list."""
        flat: list[float] = []
        for layer in self.layers:
            for row in layer.weights:
                flat.extend(row)
            flat.extend(layer.bias)
        return flat

    # ------------------------------------------------------------ forward

    def _check(self, features: Sequence[float]) -> Vector:
        """Validate one observation vector before it enters the network."""
        if isinstance(features, (str, bytes)) or not isinstance(
            features, (list, tuple)
        ):
            raise ValueError("Expected a sequence of features")
        if len(features) != self.inputs:
            raise ValueError(
                f"Expected {self.inputs} features, received {len(features)}"
            )
        if not all(map(_finite, features)):
            raise ValueError("Features must all be finite numbers")
        return [float(v) for v in features]

    def activations(self, features: Sequence[float]) -> tuple[list, list]:
        """Return pre-activations and activations for every layer.

        Exposed so a forward pass can be checked by hand and so the
        backward sweep can reuse the stored values.
        """
        current = self._check(features)
        pre: list[Vector] = []
        post: list[Vector] = [current]
        for depth, layer in enumerate(self.layers):
            z = layer.forward(current)
            pre.append(z)
            last = depth == len(self.layers) - 1
            current = z if last else _activate(self.spec.activation, z)
            _check_result(current, "activation or prediction")
            post.append(current)
        return pre, post

    def forward(self, features: Sequence[float]) -> Vector:
        """Action values for one observation, one entry per command."""
        return self.activations(features)[1][-1]

    def forward_batch(self, batch: Sequence[Sequence[float]]) -> Matrix:
        """Action values for a batch of observations, row per observation."""
        rows = list(batch)
        if not rows:
            raise ValueError("Expected at least one observation")
        return [self.forward(row) for row in rows]

    # ----------------------------------------------------------- backward

    def backward(
        self, features: Sequence[float], output_gradient: Sequence[float],
    ) -> list[tuple[Matrix, Vector]]:
        """Gradients of a scalar loss with respect to every parameter.

        ``output_gradient`` is dL/dq for each output. Deep Q-learning
        passes zeros everywhere except the action taken (Lecture 8 p. 11),
        so only that output's row of the final layer receives a gradient
        on the step, while earlier layers still receive signal through it.
        """
        if len(output_gradient) != self.outputs:
            raise ValueError("Expected one gradient per output")
        if not all(map(_finite, output_gradient)):
            raise ValueError("Output gradients must be finite")
        pre, post = self.activations(features)
        delta: Vector = [float(g) for g in output_gradient]
        grads: list[tuple[Matrix, Vector]] = []
        for depth in reversed(range(len(self.layers))):
            layer = self.layers[depth]
            incoming = post[depth]
            weights = [[d * a for a in incoming] for d in delta]
            for row in weights:
                _check_result(row, "weight gradient")
            grads.append((weights, list(delta)))
            if depth:
                upstream = [
                    sum(layer.weights[o][i] * delta[o]
                        for o in range(len(delta)))
                    for i in range(layer.shape[1])
                ]
                _check_result(upstream, "backpropagated gradient")
                slope = _derivative(self.spec.activation,
                                    pre[depth - 1], post[depth])
                delta = [u * s for u, s in zip(upstream, slope, strict=True)]
                _check_result(delta, "hidden gradient")
        grads.reverse()
        return grads


# ---------------------------------------------------------------- losses


def _residual(predicted: float, target: float) -> float:
    """Validate both operands and their floating-point difference."""
    if not _finite(predicted) or not _finite(target):
        raise ValueError("Prediction and target must be finite numbers")
    error = float(predicted) - float(target)
    _check_result((error,), "residual")
    return error


def squared_error(predicted: float, target: float) -> tuple[float, float]:
    """Half-squared loss and derivative with respect to the prediction."""
    error = _residual(predicted, target)
    result = 0.5 * error * error, error
    _check_result(result, "squared loss or derivative")
    return result


def huber(
    predicted: float, target: float, delta: float = 1.0,
) -> tuple[float, float]:
    """Huber loss and its derivative, quadratic near zero, linear beyond.

    DQN targets contain large outliers when a departure penalty lands, so
    a quadratic loss would let one transition dominate a batch. Huber caps
    the gradient magnitude at ``delta``.
    """
    if not _finite(delta) or delta <= 0:
        raise ValueError("delta must be a positive finite number")
    error = _residual(predicted, target)
    if abs(error) <= delta:
        return squared_error(predicted, target)
    derivative = delta if error > 0 else -delta
    result = delta * (abs(error) - 0.5 * delta), derivative
    _check_result(result, "Huber loss or derivative")
    return result


# ------------------------------------------------------------- selection


def for_station(
    chargers: int, inputs: int, hidden: tuple[int, ...] = (128, 128),
    activation: str = "relu", seed: int = 0,
) -> ActionValueNetwork:
    """Build the per-size network for one approved station configuration.

    ``inputs`` comes from the caller's feature encoder, so this module
    needs no encoder instance. The output width is the permanent catalogue size
    ``3 ** chargers``.
    """
    if type(chargers) is not int or chargers not in (1, 2, 3, 6):
        raise ValueError("chargers must be one of 1, 2, 3 or 6")
    return ActionValueNetwork(NetworkSpec(
        inputs=inputs, outputs=3 ** chargers, hidden=hidden,
        activation=activation, seed=seed,
    ))


def select(
    network: ActionValueNetwork, features: Sequence[float],
    mask: Sequence[bool],
) -> int:
    """Greedy feasible command for one observation.

    The mask is applied to the network's outputs before any maximization,
    so no weight setting can select an infeasible command. A terminal
    observation has an all-false mask and is rejected rather than
    silently returning the idle command.
    """
    if len(mask) != network.outputs:
        raise ValueError(
            f"Expected a mask of {network.outputs} entries, got {len(mask)}"
        )
    if any(type(m) is not bool for m in mask):
        raise ValueError("Mask entries must be booleans")
    if not any(mask):
        raise ValueError("No feasible command; a terminal state has no action")
    return best_feasible_index(network.forward(features), tuple(mask))


def select_batch(
    network: ActionValueNetwork, batch: Sequence[Sequence[float]],
    masks: Sequence[Sequence[bool]],
) -> list[int]:
    """Greedy feasible commands for a batch of observations and masks."""
    rows, keys = list(batch), list(masks)
    if len(rows) != len(keys):
        raise ValueError("Expected one mask per observation")
    if not rows:
        raise ValueError("Expected at least one observation")
    return [select(network, row, mask)
            for row, mask in zip(rows, keys, strict=True)]


def masked_values(
    network: ActionValueNetwork, features: Sequence[float],
    mask: Sequence[bool],
) -> tuple[float, ...]:
    """Network outputs with infeasible commands driven to minus infinity."""
    if len(mask) != network.outputs:
        raise ValueError("Mask does not match the output width")
    return masked_scores(network.forward(features), tuple(mask))
