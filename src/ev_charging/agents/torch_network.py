"""Optional CPU float64 action-out network. No control or update rule."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import isfinite
from random import Random
from typing import Any

from ev_charging.agents.features import (
    CHARGER_WIDTH,
    FEATURE_VERSION,
    GLOBAL_WIDTH,
)
from ev_charging.agents.network import (
    ActionValueNetwork,
    DenseLayer,
    NetworkSpec,
    for_station,
)

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def _require_torch() -> None:
    """Keep importing the package possible in the standard environment."""
    if torch is None:
        raise RuntimeError("Run with .venv-torch/bin/python for PyTorch")


def _check_spec(spec: NetworkSpec) -> None:
    """Accept only the four exact station feature and catalogue pairs."""
    if not isinstance(spec, NetworkSpec) or not any(
        spec.inputs == GLOBAL_WIDTH + n * CHARGER_WIDTH
        and spec.outputs == 3 ** n for n in (1, 2, 3, 6)
    ):
        raise ValueError("Expected an exact station network specification")


def _finite(tensor: torch.Tensor) -> None:
    """Reject numerical failures before activation or masking can hide them."""
    if not torch.isfinite(tensor.detach()).all().item():
        raise ArithmeticError("Nonfinite tensor or gradient")


def _checked(tensor: torch.Tensor, dtype: torch.dtype,
             shape: tuple[int, ...]) -> None:
    """Verify dense CPU storage and exact shape without coercion."""
    if (not isinstance(tensor, torch.Tensor) or tensor.is_nested
            or tensor.layout != torch.strided or tensor.device.type != "cpu"
            or tensor.dtype != dtype or tensor.shape != shape):
        raise ValueError(f"Expected dense CPU {dtype} with shape {shape}")
    if dtype == torch.float64:
        _finite(tensor)


def _rows(values: torch.Tensor, width: int) -> None:
    """Require one vector or a nonempty matrix with the prescribed width."""
    if not isinstance(values, torch.Tensor) or values.is_nested:
        raise ValueError("Expected a dense tensor")
    if values.ndim == 1:
        shape = (width,)
    elif values.ndim == 2 and values.shape[0] > 0:
        shape = (values.shape[0], width)
    else:
        raise ValueError("Expected a vector or nonempty batch")
    _checked(values, torch.float64, shape)


def _guard(value: torch.Tensor) -> torch.Tensor:
    """Check the forward result and any reverse signal reaching this node."""
    _finite(value)
    if value.requires_grad:
        value.register_hook(_finite)
    return value


def _validate_vector(row: list[float], width: int) -> None:
    """Validate the Python binary64 boundary before tensor construction."""
    if (type(row) is not list or len(row) != width
            or any(type(x) is not float or not isfinite(x) for x in row)):
        raise ValueError("Expected a fixed-width list of finite Python floats")


def _metadata(spec: NetworkSpec) -> dict[str, Any]:
    """Bind the data-only format to its architecture and column convention."""
    return {
        "format": "ev-torch/1", "dtype": "float64",
        "features": FEATURE_VERSION,
        "layout": "exact", "catalogue": "product(0,5.5,11)/slot-order",
        "spec": {**asdict(spec), "hidden": list(spec.hidden)},
    }


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects instead of keeping the last duplicate."""
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate parameter record key")
    return dict(pairs)


@dataclass(frozen=True, slots=True)
class Decision:
    """One draw plus the exact and close-but-lower feasible action IDs."""

    action: int
    maximizers: tuple[int, ...]
    near_ties: tuple[int, ...]


class TorchActionValueNetwork:
    """Separate registered CPU parameters copied from the Python reference."""

    def __init__(self, reference: ActionValueNetwork) -> None:
        """Copy a validated layer at a time without using a global RNG."""
        _require_torch()
        if not isinstance(reference, ActionValueNetwork):
            raise ValueError("Expected the Python reference network")
        _check_spec(reference.spec)
        self.spec = reference.spec
        widths = self.spec.widths
        if len(reference.layers) != len(widths) - 1:
            raise ValueError("Layer count disagrees with specification")
        self._params = torch.nn.ParameterList()
        for layer, inputs, outputs in zip(
            reference.layers, widths[:-1], widths[1:], strict=True
        ):
            if (not isinstance(layer, DenseLayer)
                    or type(layer.weights) is not list
                    or len(layer.weights) != outputs):
                raise ValueError("Expected one weight row per output")
            for row in layer.weights:
                _validate_vector(row, inputs)
            _validate_vector(layer.bias, outputs)
            for data in (layer.weights, layer.bias):
                tensor = torch.tensor(data, dtype=torch.float64, device="cpu")
                param = torch.nn.Parameter(tensor)
                param.register_hook(_finite)
                self._params.append(param)

    @classmethod
    def for_station(
        cls, chargers: int, hidden: tuple[int, ...] = (128, 128),
        activation: str = "relu", seed: int = 0,
    ) -> TorchActionValueNetwork:
        """Use the reviewed seeded initializer once, then own the weights."""
        _require_torch()
        if type(chargers) is not int or chargers not in (1, 2, 3, 6):
            raise ValueError("Unsupported station size")
        width = GLOBAL_WIDTH + CHARGER_WIDTH * chargers
        return cls(for_station(chargers, width, hidden, activation, seed))

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        """Yield weight then bias for each layer, in forward order."""
        return self._params.parameters()

    def _layers(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Check live parameters as well as the original transfer."""
        widths = self.spec.widths
        for i, (p, q) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            w, b = self._params[2 * i], self._params[2 * i + 1]
            _checked(w, torch.float64, (q, p))
            _checked(b, torch.float64, (q,))
            yield w, b

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map [d] or [B,d] to unmasked [m] or [B,m] action values."""
        _rows(features, self.spec.inputs)
        if torch.is_autocast_enabled("cpu"):
            raise ValueError("Autocast is outside the float64 contract")
        h = features
        activation = (torch.relu if self.spec.activation == "relu"
                      else torch.tanh)
        for depth, (w, b) in enumerate(self._layers()):
            h = _guard(torch.nn.functional.linear(h, w, b))
            if depth < len(self.spec.hidden):
                h = _guard(activation(h))
        return h

    def to_reference(self) -> ActionValueNetwork:
        """Export an independent Python network without tensor aliases."""
        result = ActionValueNetwork(self.spec)
        result.layers = [DenseLayer(w.detach().tolist(), b.detach().tolist())
                         for w, b in self._layers()]
        return result

    def to_json(self) -> str:
        """Serialize finite parameters only, with versioned metadata."""
        layers = [{"weights": w.detach().tolist(), "bias": b.detach().tolist()}
                  for w, b in self._layers()]
        return json.dumps({"metadata": _metadata(self.spec), "layers": layers},
                          allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_json(
        cls, text: str, expected: NetworkSpec,
    ) -> TorchActionValueNetwork:
        """Require a trusted expected shape before parsing untrusted JSON."""
        _require_torch()
        _check_spec(expected)
        limit = 4096 + 64 * expected.parameter_count
        if type(text) is not str or len(text) > limit:
            raise ValueError("Expected bounded parameter JSON text")
        try:
            data = json.loads(text, object_pairs_hook=_unique)
        except RecursionError as exc:
            raise ValueError("Excessive JSON nesting") from exc
        if type(data) is not dict or set(data) != {"metadata", "layers"}:
            raise ValueError("Unexpected parameter record")
        # Comparing serialized metadata keeps booleans distinct from integers.
        if json.dumps(data["metadata"], sort_keys=True) != json.dumps(
            _metadata(expected), sort_keys=True
        ):
            raise ValueError("Parameter metadata mismatch")
        layers = data["layers"]
        if (type(layers) is not list or len(layers) != len(expected.hidden) + 1
                or any(type(x) is not dict or set(x) != {"weights", "bias"}
                       for x in layers)):
            raise ValueError("Invalid layer records")
        ref = ActionValueNetwork(expected)
        ref.layers = [DenseLayer(**layer) for layer in layers]
        return cls(ref)

    def masked(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mask a copy of raw predictions, rejecting any terminal row."""
        _rows(values, self.spec.outputs)
        _checked(mask, torch.bool, tuple(values.shape))
        if not mask.any(dim=-1).all().item():
            raise ValueError("A terminal mask has no selectable action")
        return values.masked_fill(~mask, -torch.inf)

    def select(self, features: torch.Tensor, mask: torch.Tensor,
               rng: Random) -> Decision:
        """Apply the exact seeded policy and expose near ties for review."""
        if not isinstance(rng, Random):
            raise ValueError("Expected a private random.Random stream")
        _checked(features, torch.float64, (self.spec.inputs,))
        with torch.no_grad():
            scores = self.masked(self.forward(features), mask)
            best = scores.max()
            exact = scores == best
            close = torch.isclose(scores, best, rtol=2e-12, atol=2e-12)
            winners = tuple(torch.where(exact)[0].tolist())
            near = tuple(torch.where(mask & close & ~exact)[0].tolist())
            action = winners[0] if len(winners) == 1 else rng.choice(winners)
            return Decision(action, winners, near)

    def action_loss(
        self, values: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor,
        targets: torch.Tensor, *, huber_delta: float | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Gather one feasible column per row and apply a fixed-target loss."""
        _rows(values, self.spec.outputs)
        if values.ndim != 2 or reduction not in ("mean", "none"):
            raise ValueError("Expected batched values and mean or none")
        batch = values.shape[0]
        _checked(mask, torch.bool, tuple(values.shape))
        _checked(actions, torch.int64, (batch,))
        _checked(targets, torch.float64, (batch,))
        if targets.requires_grad:
            raise ValueError("Expected fixed targets without gradients")
        if ((actions < 0) | (actions >= self.spec.outputs)).any().item():
            raise ValueError("Action outside catalogue")
        indices = actions[:, None]
        if not mask.gather(1, indices).all().item():
            raise ValueError("Infeasible selected action")
        error = _guard(values.gather(1, indices).squeeze(1) - targets)
        if huber_delta is None:
            losses = 0.5 * error * error
        else:
            if (type(huber_delta) not in (float, int)
                    or not 0 < huber_delta <= sys.float_info.max):
                raise ValueError("Expected a positive finite Huber threshold")
            losses = torch.nn.functional.huber_loss(
                error, torch.zeros_like(error), reduction="none",
                delta=float(huber_delta),
            )
        _guard(losses)
        return _guard(losses.mean()) if reduction == "mean" else losses
