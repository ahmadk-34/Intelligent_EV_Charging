"""Step 5.4C initial comparisons on hand-built public observations."""

from __future__ import annotations

import json
from random import Random
from typing import Any

from ev_charging.agents.features import StationFeatureEncoder
from ev_charging.agents.network import (
    ActionValueNetwork,
    for_station,
    huber,
    squared_error,
)
from ev_charging.agents.network_policy import maximizers, select_uniform
from ev_charging.agents.torch_network import TorchActionValueNetwork
from ev_charging.provenance import phase5_seeds
from tests import check_torch_environment as probe
from tests.test_features import snapshot, vehicle

torch = probe.torch
TOL = 1e-12
MASTER = 5403


def examples(n: int) -> tuple[list[tuple[float, ...]], list[tuple[bool, ...]]]:
    """Three synthetic snapshots without any arrival or scenario generator."""
    rows, masks = [], []
    for step, slots in enumerate((
        [None] * n,
        [vehicle(limit=5.5)] + [None] * (n - 1),
        [vehicle()] * n,
    )):
        obs, info = snapshot(n, step, slots)
        rows.append(StationFeatureEncoder(info).encode(obs))
        masks.append(obs.action_mask)
    return rows, masks


def tensor(data: Any) -> torch.Tensor:
    """Materialize binary64 reference data explicitly."""
    return torch.tensor(data, dtype=torch.float64, device="cpu")


def errors(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Report absolute and relative errors, handling zero separately."""
    torch.testing.assert_close(actual, reference, atol=TOL, rtol=TOL)
    diff = (actual.detach() - reference).abs()
    nonzero = reference != 0
    return {
        "absolute": diff.max().item(),
        "relative": (diff[nonzero] / reference[nonzero].abs()).max().item()
        if nonzero.any() else 0.0,
        "at_zero": diff[~nonzero].max().item() if (~nonzero).any() else 0.0,
    }


def flat(parts: Any) -> torch.Tensor:
    """Concatenate weight rows then biases for every layer."""
    return torch.cat([p.detach().reshape(-1) for p in parts])


def reference_gradient(
    ref: ActionValueNetwork, rows: list[tuple[float, ...]],
    signals: list[list[float]],
) -> torch.Tensor:
    """Sum the independent Python backward sweeps with supplied signals."""
    gradients = []
    for row, signal in zip(rows, signals, strict=True):
        layers = ref.backward(row, signal)
        parts = (tensor(part) for pair in layers for part in pair)
        gradients.append(flat(parts))
    return torch.stack(gradients).sum(0)


def compare(n: int, kind: str, run: int) -> dict[str, Any]:
    """Measure transfer, predictions, loss reductions and exact choices."""
    seeds = phase5_seeds(MASTER, run)
    rows, masks = examples(n)
    hidden = () if kind == "linear" else (128, 128)
    activation = "tanh" if kind == "tanh" else "relu"
    ref = for_station(n, len(rows[0]), hidden, activation,
                      seeds["initialization"])
    net = TorchActionValueNetwork(ref)
    restored = net.from_json(net.to_json(), ref.spec)
    original = tensor(ref.parameters()).view(torch.uint8)
    for params in (flat(net.parameters()), flat(restored.parameters()),
                   tensor(restored.to_reference().parameters())):
        if not torch.equal(params.view(torch.uint8), original):
            raise AssertionError("Parameter bytes changed")
    x = tensor(rows)
    mask = torch.tensor(masks, dtype=torch.bool)
    expected = ref.forward_batch(rows)
    singles = torch.stack([net.forward(row) for row in x])
    batch = net.forward(x)
    if not torch.equal(batch.detach().view(torch.uint8),
                       restored.forward(x).detach().view(torch.uint8)):
        raise AssertionError("Restored batch changed")
    result = {
        "n": n, "kind": kind, "run": run, "parameters": ref.parameter_count,
        "single": errors(singles, tensor(expected)),
        "batch": errors(batch, tensor(expected)),
        "decisions": [],
    }
    reference_rng = Random(seeds["ties"])
    accelerated_rng = Random(seeds["ties"])
    for i, row in enumerate(rows):
        best = maximizers(expected[i], masks[i])
        chosen = select_uniform(ref, row, masks[i], reference_rng)
        decision = net.select(x[i], mask[i], accelerated_rng)
        batched = maximizers(batch[i].detach().tolist(), masks[i])
        result["decisions"].append({
            "reference": best, "single": decision.maximizers,
            "batch": batched, "near": decision.near_ties,
            "match": best == decision.maximizers == batched
            and chosen == decision.action,
        })
    params = tuple(net.parameters())
    fixed = [[1.0] + [0.0] * (ref.outputs - 1) for _ in rows]
    grads = torch.autograd.grad(batch, params, tensor(fixed),
                                retain_graph=True)
    result["fixed"] = errors(flat(grads), reference_gradient(ref, rows, fixed))
    ids = [max(i for i, ok in enumerate(m) if ok) for m in masks]
    actions = torch.tensor(ids, dtype=torch.int64)
    targets = (-0.25, -2.0, -5.0)
    for label, loss, delta in (("square", squared_error, None),
                               ("huber", huber, 1.0)):
        wanted, signals = [], []
        for y, a, t in zip(expected, ids, targets, strict=True):
            value, derivative = loss(y[a], t)
            wanted.append(value)
            signal = [0.0] * ref.outputs
            signal[a] = derivative / len(rows)
            signals.append(signal)
        args = batch, mask, actions, tensor(targets)
        losses = net.action_loss(*args, huber_delta=delta, reduction="none")
        mean = net.action_loss(*args, huber_delta=delta)
        grads = torch.autograd.grad(mean, params, retain_graph=True)
        analytical = reference_gradient(ref, rows, signals)
        result[label] = {
            "individual": errors(losses, tensor(wanted)),
            "mean": errors(mean, tensor(sum(wanted) / len(rows))),
            "gradient": errors(flat(grads), analytical),
        }
    return result


def main() -> None:
    """Print a provenance-backed record and fail on a policy disagreement."""
    probe.configure()
    manifest = probe.verified_manifest("tests.check_torch_network")
    cases = [compare(n, kind, i * 3 + j)
             for i, n in enumerate((1, 2, 3, 6))
             for j, kind in enumerate(("linear", "relu", "tanh"))]
    print(json.dumps({
        "provenance": manifest, "master": MASTER, "atol": TOL, "rtol": TOL,
        "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cases": cases,
    }, indent=2, allow_nan=False))
    if not all(d["match"] for c in cases for d in c["decisions"]):
        raise SystemExit("Inspect maximizer or seeded selection discrepancies")


if __name__ == "__main__":
    main()
