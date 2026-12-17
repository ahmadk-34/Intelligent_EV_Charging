"""Bounded synthetic Step 5.4B timings. Run with -m tests.benchmark_torch."""

from __future__ import annotations

import json
from collections.abc import Callable
from random import Random
from statistics import median
from time import perf_counter_ns
from typing import Any

from tests import check_torch_environment as probe

torch = probe.torch
WIDTHS = {1: 18, 2: 28, 3: 38, 6: 68}
BATCHES = (1, 32, 64, 128)
WARMUP, WINDOWS, CALLS = 5, 7, 10


def measure(operation: Callable[[], Any], device: str) -> list[float]:
    """Mean microseconds per completed call for each timed window."""
    def run(count: int) -> None:
        for _ in range(count):
            operation()
            if device == "mps":
                torch.mps.synchronize()

    run(WARMUP)
    samples = []
    for _ in range(WINDOWS):
        start = perf_counter_ns()
        run(CALLS)
        samples.append((perf_counter_ns() - start) / CALLS / 1000)
    return samples


def case(n: int, rows: list[list[float]], device: str,
         dtype: torch.dtype) -> dict[str, Any]:
    """Time disposable layers and measure their persistent tensor payload."""
    torch.manual_seed(probe.SEED)
    batch, outputs = len(rows), 3 ** n
    nn = torch.nn
    layers = nn.Sequential(
        nn.Linear(WIDTHS[n], 128, dtype=dtype), nn.ReLU(),
        nn.Linear(128, 128, dtype=dtype), nn.ReLU(),
        nn.Linear(128, outputs, dtype=dtype),
    ).to(device)
    x = torch.tensor(rows, device=device, dtype=dtype)
    upstream = torch.zeros(batch, outputs, device=device, dtype=dtype)
    upstream[:, 0] = 1
    optimizer = torch.optim.Adam(layers.parameters(), lr=0.001, foreach=False)

    def differentiate() -> None:
        layers.zero_grad(set_to_none=True)
        layers(x).backward(upstream)

    with torch.no_grad():
        if layers(x).shape != upstream.shape:
            raise AssertionError("Unexpected output dimensions")
        forward = measure(lambda: layers(x), device)
    combined = measure(differentiate, device)
    # Reuse the final synthetic gradient to isolate optimizer overhead.
    update = measure(optimizer.step, device)
    params = list(layers.parameters())
    grads = [p.grad for p in params]
    state = [v for row in optimizer.state.values() for v in row.values()
             if torch.is_tensor(v)]
    for value in [layers(x), *params, *grads, *state]:
        if value is None or not torch.isfinite(value.detach().cpu()).all():
            raise ArithmeticError("Invalid benchmark tensor")
    timings = {"forward": forward, "forward_backward": combined, "adam": update}
    medians = {key: median(values) for key, values in timings.items()}
    return {
        "device": device, "dtype": str(dtype), "threads": torch.get_num_threads(),
        "chargers": n, "batch": batch, "inputs": WIDTHS[n], "outputs": outputs,
        "windows_us": timings, "median_us": medians,
        "batches_per_second": {k: 1e6 / v for k, v in medians.items()},
        "bytes": {"parameters": sum(p.nbytes for p in params),
                  "gradients": sum(g.nbytes for g in grads),
                  "adam": sum(t.nbytes for t in state)},
    }


def main() -> None:
    """Record all sizes and precisions with one shared inter-op thread."""
    probe.configure()
    manifest = probe.verified_manifest("tests.benchmark_torch")
    modes = [("cpu", torch.float64, 1), ("cpu", torch.float64, 4),
             ("cpu", torch.float32, 1)]
    if torch.backends.mps.is_available():
        modes.append(("mps", torch.float32, 1))
    cases = []
    for device, dtype, threads in modes:
        torch.set_num_threads(threads)
        for n, width in WIDTHS.items():
            rng = Random(n)
            for batch in BATCHES:
                rows = [[rng.random() for _ in range(width)]
                        for _ in range(batch)]
                cases.append(case(n, rows, device, dtype))
    print(json.dumps({
        "provenance": manifest, "seed": probe.SEED,
        "interop": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "warmup": WARMUP, "windows": WINDOWS, "calls": CALLS, "cases": cases,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    if torch is None:
        raise SystemExit("PyTorch is absent. Run with .venv-torch/bin/python")
    main()
