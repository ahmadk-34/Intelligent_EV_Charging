"""Step 5.4B numerical checks on synthetic inputs only. Run from the root."""

from __future__ import annotations

import io
import json
import math
import platform
from pathlib import Path
from typing import Any

from ev_charging import provenance

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

LOCK = Path(
    "requirements-torch-linux-x86_64.txt"
    if platform.system() == "Linux" and platform.machine() == "x86_64"
    else "requirements-torch-macos-arm64.txt"
)
SEED = 5402
CPU64 = 1e-12
FLOAT32 = 1e-5


def require_torch() -> None:
    """Explain how to run the optional checks without changing the core."""
    if torch is None:
        raise RuntimeError("PyTorch is absent. Run with .venv-torch/bin/python")


def configure() -> None:
    """Set process-wide controls once in a fresh diagnostic process."""
    require_torch()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)


def verified_manifest(entry: str) -> dict[str, Any]:
    """Pin declared wheels and diagnostic sources and verify installed versions."""
    packages = dict(
        line.split()[0].split("==") for line in LOCK.read_text().splitlines()
        if line and not line.startswith("#")
    )
    record = provenance.record(
        (entry,), configs=(LOCK, "pyproject.toml"), packages=packages,
    ).to_dict()
    provenance.verify(record)
    return record


def check(actual: torch.Tensor, expected: Any, device: str,
          dtype: torch.dtype, *, exact: bool = False) -> None:
    """Require shape, placement, precision, finiteness and expected values."""
    if actual.device.type != device or actual.dtype != dtype:
        raise AssertionError("Wrong tensor placement or precision")
    host = actual.detach().cpu()
    if not torch.isfinite(host).all().item():
        raise ArithmeticError("Nonfinite diagnostic result")
    tol = 0.0 if exact else (CPU64 if dtype == torch.float64 else FLOAT32)
    torch.testing.assert_close(
        host, torch.tensor(expected, dtype=dtype), atol=tol, rtol=tol,
    )


def arithmetic() -> dict[str, float]:
    """Check CPU elementwise arithmetic, broadcasting, batches and rounding."""
    dtype = torch.float64
    x = torch.tensor([[1, 2], [3, 4]], dtype=dtype)
    w = torch.tensor([[2, -1], [1, 3]], dtype=dtype)
    batch = torch.stack([x, 2 * x])
    for result, wanted in (
        (x, [[1, 2], [3, 4]]),
        (x.square(), [[1, 4], [9, 16]]),
        (x + torch.tensor([10, 20]), [[11, 22], [13, 24]]),
        (x @ w.T, [[0, 7], [2, 15]]),
        (batch @ w.T, [[[0, 7], [2, 15]], [[0, 14], [4, 30]]]),
    ):
        check(result, wanted, "cpu", dtype, exact=True)
    mask = torch.isfinite(torch.tensor([1, math.inf, math.nan]))
    if mask.tolist() != [True, False, False]:
        raise AssertionError("Finite-value classification failed")
    rounding = {}
    for kind, expected in ((torch.float32, 0), (torch.float64, 1)):
        base = torch.tensor(2**24, dtype=kind)
        difference = (base + 1) - base
        check(difference, expected, "cpu", kind, exact=True)
        rounding[str(kind)] = difference.item()
    return rounding


def scalar_graph() -> dict[str, Any]:
    """Verify fresh graphs, accumulation, reset and two ways to stop gradients."""
    x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    gradients = []
    for iteration, expected in enumerate((14, 28, 14)):
        if iteration == 2:
            x.grad = None
        value = 3 * x.square() + 2 * x + 1
        check(value, 17, "cpu", x.dtype, exact=True)
        value.backward()
        check(x.grad, expected, "cpu", x.dtype, exact=True)
        gradients.append(x.grad.item())
    with torch.no_grad():
        frozen = 2 * x
    detached = value.detach()
    if any(t.requires_grad or t.grad_fn is not None for t in (frozen, detached)):
        raise AssertionError("Target is still attached")
    x.grad = None
    (x * detached + frozen).backward()
    check(x.grad, 17, "cpu", x.dtype, exact=True)
    return {"value": value.item(), "gradients": gradients,
            "stopped_path_gradient": x.grad.item()}


def matrix_graph(device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Check a two-row affine map, all leaf gradients and activation slopes."""
    def leaf(data: list) -> torch.Tensor:
        return torch.tensor(data, dtype=dtype, device=device, requires_grad=True)

    x, w, b = leaf([[1, 2], [3, 4]]), leaf([[2, -1], [1, 3]]), leaf([1, -1])
    y = x @ w.T + b
    total = y.sum()
    total.backward()
    values = {"y": y, "sum": total, "dx": x.grad, "dw": w.grad, "db": b.grad}
    expected = {
        "y": [[1, 6], [3, 14]], "sum": 24, "dx": [[3, 2], [3, 2]],
        "dw": [[4, 6], [4, 6]], "db": [2, 2],
    }
    for name, wanted in expected.items():
        check(values[name], wanted, device, dtype, exact=True)
    t = math.tanh(1)
    for name, function, outputs, slopes in (
        ("relu", torch.relu, [0, 0, 1], [0, 0, 1]),
        ("tanh", torch.tanh, [-t, 0, t], [1 - t*t, 1, 1 - t*t]),
    ):
        z = leaf([-1, 0, 1])
        out = function(z)
        out.sum().backward()
        check(out, outputs, device, dtype)
        check(z.grad, slopes, device, dtype)
        values[name], values["d" + name] = out, z.grad
    return {key: val.detach().cpu() for key, val in values.items()}


def optimizers(device: str, dtype: torch.dtype) -> dict[str, float]:
    """Take one independent scalar step with each optimizer."""
    results = {}
    for method, expected in ((torch.optim.SGD, 1.2),
                             (torch.optim.Adam, 1 + 0.2 / (2 + 1e-8))):
        w = torch.nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))
        optimizer = method([w], lr=0.1)
        (0.5 * (w - 3).square()).backward()
        check(w.grad, -2, device, dtype, exact=True)
        optimizer.step()
        check(w, expected, device, dtype)
        if method is torch.optim.Adam and optimizer.state[w]["step"].item() != 1:
            raise AssertionError("Missing Adam step")
        optimizer.zero_grad(set_to_none=True)
        if w.grad is not None:
            raise AssertionError("Gradient reset failed")
        results[method.__name__] = w.item()
    return results


def repeatability() -> dict[str, bool]:
    """Compare raw CPU bytes twice and restore a trusted in-memory state dict."""
    def identical(a: torch.Tensor, b: torch.Tensor) -> bool:
        return a.shape == b.shape and torch.equal(
            a.detach().contiguous().view(torch.uint8),
            b.detach().contiguous().view(torch.uint8),
        )

    def trial(extra_draws: int) -> list[torch.Tensor]:
        torch.manual_seed(SEED)
        model = torch.nn.Linear(3, 2, dtype=torch.float64)
        generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
        torch.rand(extra_draws)
        inputs = torch.randn(4, 3, generator=generator, dtype=torch.float64)
        y = model(inputs)
        y.square().sum().backward()
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = torch.nn.Linear(3, 2, dtype=torch.float64)
        restored.load_state_dict(torch.load(stream, weights_only=True))
        for a, b in zip(model.parameters(), restored.parameters(), strict=True):
            if not identical(a, b):
                raise AssertionError("Parameter restoration mismatch")
        if not identical(y, restored(inputs)):
            raise AssertionError("Restored forward mismatch")
        return [model.weight, model.bias, inputs, y,
                model.weight.grad, model.bias.grad]

    names = ("weights", "bias", "inputs", "forward", "dW", "db")
    checks = {key: identical(a, b)
              for key, a, b in zip(names, trial(0), trial(23), strict=True)}
    if not all(checks.values()):
        raise AssertionError(checks)
    return dict(checks, restored=True)


def mps_smoke() -> dict[str, Any]:
    """Cross-check small device graphs and optimizer updates against CPU."""
    built = torch.backends.mps.is_built()
    available = torch.backends.mps.is_available()
    report = {"built": built, "available": available}
    if not available:
        return report
    cpu = matrix_graph("cpu", torch.float32)
    gpu = matrix_graph("mps", torch.float32)
    ref = optimizers("cpu", torch.float32)
    actual = optimizers("mps", torch.float32)
    torch.mps.synchronize()
    for key in cpu:
        torch.testing.assert_close(cpu[key], gpu[key], atol=FLOAT32, rtol=FLOAT32)
    differences = [(cpu[k] - gpu[k]).abs().max().item() for k in cpu]
    for name in ref:
        if not math.isclose(ref[name], actual[name],
                            abs_tol=FLOAT32, rel_tol=FLOAT32):
            raise AssertionError(name)
        differences.append(abs(ref[name] - actual[name]))
    return dict(report, max_abs_difference=max(differences), updates=actual)


def main() -> None:
    """Emit a JSON verification record with settings and source hashes."""
    configure()
    manifest = verified_manifest("tests.check_torch_environment")
    values = matrix_graph("cpu", torch.float64)
    print(json.dumps({
        "provenance": manifest, "seed": SEED,
        "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "rounding": arithmetic(), "scalar": scalar_graph(),
        "matrix": {k: v.tolist() for k, v in values.items()},
        "cpu_updates": optimizers("cpu", torch.float64),
        "exact": repeatability(), "mps": mps_smoke(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    if torch is None:
        raise SystemExit("PyTorch is absent. Run with .venv-torch/bin/python")
    main()
