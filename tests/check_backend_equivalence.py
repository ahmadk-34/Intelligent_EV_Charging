"""Independent Step 5.4D checks. No training, optimizer or held-out days."""

from __future__ import annotations

import json
import math
from random import Random
from statistics import median
from time import perf_counter
from typing import Callable

from ev_charging.agents.features import StationFeatureEncoder
from ev_charging.agents.network import (
    ActionValueNetwork, for_station, huber, squared_error,
)
from ev_charging.agents.network_policy import maximizers, select_uniform
from ev_charging.agents.torch_network import TorchActionValueNetwork
from tests.check_torch_environment import configure, torch, verified_manifest
from tests.test_features import episode

SHAPES = (((), "relu"), ((7,), "relu"), ((5, 4), "tanh"),
          ((128, 128), "relu"))


def close(actual: float, expected: float) -> float:
    """Enforce the original mixed tolerance including near zero."""
    error = abs(actual - expected)
    if not math.isfinite(error) or error > 1e-12 * (1 + abs(expected)):
        raise AssertionError((actual, expected))
    return error


def gradient_check(ref: ActionValueNetwork, robust: bool) -> dict:
    """Independent per-coordinate scalar sums and two-sided perturbations."""
    rng = Random(5404)
    rows = [[rng.uniform(-0.4, 0.4) for _ in range(ref.inputs)]
            for _ in range(3)]
    # Idle is always feasible. Include a nonzero permanent ID, too.
    actions = [0, 1, 0]
    masks = [[True, True] + [False] * (ref.outputs - 2)] * 3
    loss = huber if robust else squared_error
    targets = [0.2, -2.5, -0.3]
    net = TorchActionValueNetwork(ref)
    values = net.forward(torch.tensor(rows, dtype=torch.float64))
    args = (values, torch.tensor(masks), torch.tensor(actions),
            torch.tensor(targets, dtype=torch.float64))
    delta = 1.0 if robust else None
    terms = net.action_loss(*args, reduction="none", huber_delta=delta)
    mean = net.action_loss(*args, huber_delta=delta)
    auto = torch.autograd.grad(mean, tuple(net.parameters()))
    analytic, losses = [], []
    for row, a, t in zip(rows, actions, targets, strict=True):
        value, derivative = loss(ref.forward(row)[a], t)
        losses.append(value)
        signal = [0.0] * ref.outputs
        signal[a] = derivative
        parts = []
        for dw, db in ref.backward(row, signal):
            parts.extend(([v for w in dw for v in w], db))
        analytic.append(parts)
    term_error = max(close(a, b) for a, b in zip(
        terms.tolist(), losses, strict=True))
    mean_error = close(mean.item(), math.fsum(losses) / len(rows))

    def objective() -> tuple[float, list[bool]]:
        """Evaluate only scalar forward arithmetic, recording ReLU regions."""
        terms, region = [], []
        for row, a, t in zip(rows, actions, targets, strict=True):
            pre, post = ref.activations(row)
            if ref.spec.activation == "relu":
                region.extend(z > 0 for layer in pre[:-1] for z in layer)
            terms.append(loss(post[-1][a], t)[0])
        return math.fsum(terms) / len(rows), region

    worst, relative, numerical = 0.0, 0.0, 0.0
    for i, grad in enumerate(auto):
        refs = [math.fsum(v) / len(rows) for v in zip(
            *(sample[i] for sample in analytic), strict=True)]
        for x, r in zip(grad.flatten().tolist(), refs, strict=True):
            err = close(x, r)
            worst = max(worst, err)
            if r:
                relative = max(relative, err / abs(r))
        j = max(range(len(refs)), key=lambda k: abs(refs[k]))
        layer = ref.layers[i // 2]
        if i % 2:
            vector, index = layer.bias, j
        else:
            out, index = divmod(j, layer.shape[1])
            vector = layer.weights[out]
        original, h = vector[index], 1e-5
        try:
            vector[index] = original + h
            plus, left = objective()
            vector[index] = original - h
            minus, right = objective()
        finally:
            vector[index] = original
        diff = abs((plus - minus) / (2 * h) - refs[j])
        if left != right or not diff <= 1e-7 * (1 + abs(refs[j])):
            raise AssertionError(("finite difference", i, j, diff, left != right))
        numerical = max(numerical, diff)
    return dict(gradient=worst, relative=relative, finite_difference=numerical,
                terms=term_error, mean=mean_error, coordinates=len(auto))


def trajectory(ref: ActionValueNetwork, n: int, day: int) -> dict:
    """Advance one shared station only after predictions and draws agree."""
    env = episode(n, day, 3.0)
    encoder = StationFeatureEncoder(env.public_info)
    net = TorchActionValueNetwork(ref)
    clone = net.from_json(net.to_json(), ref.spec)
    if clone.to_json() != net.to_json() or (
        clone.to_reference().parameters() != ref.parameters()
    ):
        raise AssertionError("Serialization disagreement")
    a, b = Random(777), Random(777)
    rows, scores, masks = [], [], []
    ties = near = 0
    worst = 0.0
    obs = env.reset()
    with torch.no_grad():
        while not env.terminated:
            row, mask = encoder.encode(obs), obs.action_mask
            x = torch.tensor(row, dtype=torch.float64)
            y = ref.forward(row)
            actual = net.forward(x).tolist()
            worst = max(worst, max(close(v, r) for v, r in
                                   zip(actual, y, strict=True)))
            decision = net.select(x, torch.tensor(mask), b)
            action = select_uniform(ref, row, mask, a)
            if (decision.maximizers != maximizers(y, mask)
                    or decision.action != action or not mask[action]
                    or a.getstate() != b.getstate()):
                raise AssertionError((n, day, obs.step, decision, action))
            ties += len(decision.maximizers) > 1
            near += bool(decision.near_ties)
            rows.append(row)
            scores.append(y)
            masks.append(mask)
            obs, _, _, _ = env.step_index(action)
        if len(rows) != 96 or any(obs.action_mask):
            raise AssertionError("Incomplete episode")
        try:
            net.select(torch.tensor(encoder.encode(obs), dtype=torch.float64),
                       torch.tensor(obs.action_mask), b)
        except ValueError:
            pass
        else:
            raise AssertionError("Terminal selection")
        batch = clone.forward(torch.tensor(rows, dtype=torch.float64))
        for out, y, mask in zip(batch.tolist(), scores, masks, strict=True):
            if maximizers(out, mask) != maximizers(y, mask):
                raise AssertionError("Batch ranking changed")
            worst = max(worst, max(close(v, r) for v, r in
                                   zip(out, y, strict=True)))
    return dict(days=1, decisions=len(rows), ties=ties, near=near, score=worst)


def timings(call: Callable) -> list[float]:
    """One warm-up and five resident-input forward times in milliseconds."""
    call()
    samples = []
    for _ in range(5):
        start = perf_counter()
        call()
        samples.append(1000 * (perf_counter() - start))
    return samples


def benchmark(n: int, batch: int) -> dict:
    """Compare the two validated paths on identical float64 parameters."""
    ref = for_station(n, 8 + 10*n, seed=41)
    net = TorchActionValueNetwork(ref)
    rng = Random(42)
    rows = [[rng.random() for _ in range(ref.inputs)] for _ in range(batch)]
    x = torch.tensor(rows, dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(net.forward(x), torch.tensor(
            ref.forward_batch(rows), dtype=torch.float64), atol=1e-12, rtol=1e-12)
        py = timings(lambda: ref.forward_batch(rows))
        pt = timings(lambda: net.forward(x))
    return dict(n=n, batch=batch, python_ms=py, tensor_ms=pt,
                ratio=median(py) / median(pt))


def audit(n: int, seed: int, day: int, hidden: tuple, activation: str) -> dict:
    """One station/architecture/seed case with deliberately nonzero biases."""
    ref = for_station(n, 8 + 10*n, hidden, activation, seed)
    rng = Random(seed + 1000)
    for layer in ref.layers:
        layer.bias = [rng.uniform(-0.1, 0.1) for _ in layer.bias]
    return dict(n=n, seed=seed, day=day, hidden=hidden, activation=activation,
                square=gradient_check(ref, False), huber=gradient_check(ref, True),
                episode=trajectory(ref, n, day))


def main() -> None:
    """Emit reproducible scientific checks and separate raw timings."""
    configure()
    manifest = verified_manifest("tests.check_backend_equivalence")
    cases = [audit(n, seed, day, hidden, activation)
             for n in (1, 2, 3, 6) for hidden, activation in SHAPES
             for seed, day in ((41, 42), (73, 117))]
    times = [benchmark(n, b) for n in (1, 2, 3, 6) for b in (1, 32)]
    print(json.dumps(dict(provenance=manifest, cases=cases, timings=times),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
