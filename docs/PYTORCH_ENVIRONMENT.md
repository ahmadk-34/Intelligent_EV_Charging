# Step 5.4B · Isolated PyTorch environment

This is a computational verification exercise. It uses synthetic numbers
and disposable layers only. It does not load scenarios, learn a policy,
or establish equivalence with the mathematical reference.

## Theory and engineering choices

PyTorch represents arrays as tensors with shape, numerical type and device.
For a batch X with B rows and d columns, a linear layer computes
$Y=XW^T+b$, with W of shape (m,d), b of length m and Y of shape (B,m).
Broadcasting adds the same bias to each row. The Bdm multiply–accumulates
are still needed. Compiled kernels can reuse blocks of memory, exploit
vector instructions and process rows in parallel with fewer Python calls.
Dispatch, synchronization and transfers can dominate small computations.

Local course references use one-based PDF pages including the title.
Lecture 7, *Function Approximation*, pp. 14 and 23–24 motivates SGD
and action-out value prediction. Lecture 8, *Deep Reinforcement Learning*,
pp. 7 and 9–11 explains nonlinear layers, computational graphs, automatic
differentiation and stopped targets. Page 10 illustrates JAX. Our choice
of PyTorch, hardware, test values, tolerances and timing design are team
engineering decisions. Lecture 8 pp. 18–19 motivates checking that a
future frozen target has no gradient path into the online optimization.

The CPU executes host operations. CUDA targets NVIDIA GPUs. MPS uses the
Apple GPU through Metal. The initial reference uses one CPU thread and
float64 to match Python's usual binary64 arithmetic and limit parallel
reduction differences. Float32 has 24 significant binary digits versus
53 for float64, with four versus eight bytes per element. Lower precision
saves storage but can alter results near a tie. One process, build and
device cannot establish universal repeatability.

## Hand calculations before running the checks

1. **Shapes and elementwise arithmetic.** With X = [[1,2],[3,4]],
   X squared elementwise is [[1,4],[9,16]]. Adding [10,20] to each row
   gives [[11,22],[13,24]]. With W = [[2,-1],[1,3]], X times W transpose
   gives [[0,7],[2,15]]. Stacking X and 2X gives a (2,2,2) batch whose
   products are that matrix and twice that matrix. A finite-value mask on
   [1, infinity, NaN] is [true,false,false].
2. **Precision.** At $2^{24}$ the spacing to the next larger binary32
   number is two. Round-to-nearest-even makes $(2^{24}+1)-2^{24}$ zero
   in float32, whereas float64 retains one.
3. **Scalar differentiation.** For $f(x)=3x^2+2x+1$, $f(2)=17$ and
   $f'(2)=6(2)+2=14$. Backward traverses recorded operations in reverse
   using the chain rule. Two fresh graphs with the same leaf add 14 twice
   into its gradient, producing 28. Clearing it gives 14 on the next pass.
   Detaching cuts a tensor's gradient history while sharing its storage.
   A no-grad context omits recording ordinary operations within its scope.
   A future fixed bootstrap target must remain constant during the update.
4. **Matrix graph.** Let $L=\sum_{ij}(XW^T+b)_{ij}$ with b = [1,-1].
   The output is [[1,6],[3,14]], with sum 24. Every output contributes
   a unit upstream derivative. Each row of the X gradient is the sum
   of the rows of W, [3,2]. Each row of the W gradient is the sum of
   the rows of X, [4,6]. Each bias is used twice, so its gradient is [2,2].
5. **Nonlinearities.** At [-1,0,1], ReLU yields [0,0,1]. Its derivative
   is undefined at zero and PyTorch chooses zero. The summed output has
   gradient [0,0,1]. For tanh, write $t=\tanh(1)$. Values are [-t,0,t]
   and derivatives are [$1-t^2$,1,$1-t^2$], from $1-\tanh^2(x)$.
6. **Optimizers.** Minimize $L(w)=(w-3)^2/2$ at w = 1. Its gradient is
   -2. Plain SGD with learning rate 0.1 gives $1-0.1(-2)=1.2$.
   A fresh Adam instance keeps running first and second moments. After
   bias correction at its first step they are -2 and 4. With step size
   0.1 and epsilon $10^{-8}$, expect $1+0.2/(2+10^{-8})$. Reset gradients
   separately from optimizer state. Neither example selects an RL optimizer.
7. **Repeatability.** Recreate a seeded linear layer, inputs, forward
   values and parameter gradients twice. A dedicated input generator should
   give the same draws despite unrelated default-generator use. An in-memory
   parameter round trip into another layer should preserve its predictions.
   Exact byte checks apply to these repeated CPU computations alone.
8. **Device comparison.** Repeat the small matrix, nonlinear and scalar
   optimizer checks in float32. Compare CPU and MPS to the hand results
   and to each other. No accelerator-specific training choice follows.

For these small examples, use absolute plus relative tolerance
$10^{-12}+10^{-12}|y|$ in float64 and $10^{-5}+10^{-5}|y|$ in float32.
These allow small rounding and elementary-function differences across
a few operations, with an absolute floor near zero. Shapes, device,
dtype, flags, integer-valued examples and repeated CPU bytes have exact
checks. These tolerances do not establish production backend equivalence.

## Installation and isolation

On this Mac, the original Homebrew CPython 3.12.13 environment was
created without pip. Both environments have system packages disabled.
The host runs macOS 26.5.2 (25F84), arm64, Apple M3 Pro with 11 CPU
cores (5 performance), 14 GPU cores, Metal 4 and 18 GiB unified memory
(total physical capacity, shared with the GPU). About 150 GiB was free
on the 460 GiB volume before installation and 149 GiB afterwards.
The isolated environment occupies about 753 MiB.

The [PyTorch installation guide](https://pytorch.org/get-started/locally/)
describes macOS installation. The [PyPI release index](https://pypi.org/pypi/torch/json)
listed stable CPython 3.12 macOS arm64 wheels in the 2.2–2.16 series
at inspection. Wheel presence is a compatibility screen. Only
[torch 2.15.0](https://pypi.org/project/torch/2.15.0/) was tested here.
It has a non-yanked CPython 3.12 arm64 wheel targeting macOS 14+,
accepts Python 3.12 and has versioned documentation. We chose this
release over adopting the newly listed 2.16.0 during verification.
The tensor library supplies compiled linear algebra, differentiation
and optimizers for the controlled comparisons. The core still declares
zero runtime dependencies. The optional torch extra pins just the
direct requirement. Use the [wheel lock](../requirements-torch-macos-arm64.txt)
for the exact environment on this platform.

| Installed distribution | Version | Role |
| --- | --- | --- |
| torch | 2.15.0 | Explicit optional dependency |
| filelock | 4.6.1 | Resolved dependency |
| fsspec | 2026.9.0 | Resolved dependency |
| Jinja2 | 3.1.6 | Resolved dependency |
| MarkupSafe | 3.0.4 | Resolved dependency |
| mpmath | 1.3.0 | Resolved dependency |
| networkx | 3.7 | Resolved dependency |
| setuptools | 84.2.1 | Resolved dependency |
| sympy | 1.14.0 | Resolved dependency |
| typing_extensions | 4.16.0 | Resolved dependency |
| pip | 26.1 | Bundled environment installer, outside the runtime lock |

For a **fresh** environment at the repository root, use the existing
3.12.13 interpreter. Skip creation and installation on this verified
checkout. No activation, project installation or global pip is required.

```sh
.venv/bin/python -I -B --version
.venv/bin/python -I -B -m venv .venv-torch
PIP_CONFIG_FILE=/dev/null .venv-torch/bin/python -I -B -m pip \
  --isolated --require-virtualenv --disable-pip-version-check --no-cache-dir \
  install --index-url https://pypi.org/simple --only-binary=:all: \
  --require-hashes --report .venv-torch/installed.json \
  -r requirements-torch-macos-arm64.txt
.venv-torch/bin/python -I -B -m pip --isolated --disable-pip-version-check check
```

For the initial lock only, a dry run with the same isolated pip and
index options used `--dry-run --report .venv-torch/resolve.json 'torch==2.15.0'`
in place of the hash, report and requirements options. The lock pins
one SHA-256 per selected PyPI wheel. Installation checked those hashes
and pip reported no broken requirements. Native tensor tests passed
despite a warning about missing optional NumPy. NumPy interoperability
is untested. No optional vision, audio, gym or RL frameworks were added.

## Reproduce the checks

Run from the root. The diagnostic commands print JSON to stdout. To
retain another run, redirect into a fresh ignored output directory.
This run used `results/demonstrations/torch_step54b/` with
`verification.json` and `benchmark.json`. Warnings go to stderr.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv-torch/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv-torch/bin/python -B -m tests.check_torch_environment
PYTHONPATH=src .venv-torch/bin/python -B -m tests.benchmark_torch
```

[The numerical diagnostic](../tests/check_torch_environment.py) keeps
imports optional. `require_torch` explains the missing dependency.
`configure` runs once per fresh process, sets seed 5402, one intra-op
thread and one inter-op thread (initial defaults 5 and 11), and requests
deterministic algorithms with errors enabled. The benchmark varies
intra-op threads only. `verified_manifest` records the local import
closure, metadata and lock digests, Python, platform, Git revision and
all ten locked versions through the existing provenance API. It verifies
the versions against the active interpreter before emitting results.
Both stored records passed a second verification. A changed checkout
can keep its HEAD while files differ, so the module digests matter.

`check` rejects wrong shape, dtype, device, nonfinite values and
out-of-tolerance results. `arithmetic`, `scalar_graph`, `matrix_graph`
and `optimizers` implement cases 1–6. `repeatability` uses a 3-to-2
float64 layer with four inputs of length three and a sum-of-squares
objective. Each trial resets the global seed before initialization.
A separate CPU generator seeded 5403 supplies inputs after zero or 23
unrelated default draws. The comparison uses contiguous byte views.
Only a trusted in-memory parameter dictionary is loaded with
`weights_only=True`. It tests restoration of model parameters and
predictions. Resuming an optimizer or an experiment is outside scope.
`mps_smoke` compares float32 device results. `main` assembles the record.

### Numerical results

- CPU shape, placement, elementwise, broadcasting, multiplication,
  stacked batch and finite classification checks passed. The spacing
  example yielded 0 in float32 and 1 in float64.
- The scalar returned 17 and gradients 14, 28, 14. With the recorded
  value detached and $2x$ computed under no-grad, the final expression
  is $17x+4$ for differentiation, giving exactly 17. This demonstrates
  the semi-gradient principle. If a future target were connected to
  the loss, backpropagation could also change the target side.
- Matrix sum 24, both rows of each input and weight derivative and
  both bias derivatives matched exactly. ReLU slopes were [0,0,1].
  CPU float64 tanh at 1 was 0.7615941559557649, slope 0.41997434161402614.
- A learning rate scales the displacement along the negative gradient.
  SGD returned 1.2. Adam returned 1.0999999995 and recorded step 1.
  Clearing gradients removed the accumulated derivative for the next
  step while leaving Adam's moment history separate.
- CPU weights, biases, inputs, predictions and both parameter gradients
  matched byte for byte across trials. Parameters and predictions also
  survived restoration. See the PyTorch notes on
  [autograd](https://docs.pytorch.org/docs/2.15/notes/autograd.html)
  and [repeatability limits](https://docs.pytorch.org/docs/2.15/notes/randomness.html).
- [Apple MPS](https://developer.apple.com/metal/pytorch/) was built and
  available. CUDA was unavailable. MPS float32 allocation, affine
  forward and backward, nonlinearities, SGD (1.2000000476837158) and
  Adam (1.100000023841858) passed. Maximum absolute difference from
  CPU float32 over the smoke checks was $8.94\times10^{-8}$.
  A separate float64 allocation probe raised TypeError because this
  MPS backend does not support float64. No fallback was needed for
  the float32 checks. Larger network agreement remains untested.

## Synthetic timing study

**Question.** How much time do these network shapes take on this host,
and does using more CPU threads or MPS help latency at these sizes?

**Hypothesis.** Batching should amortize call overhead. Small layers can
be too small to offset parallel dispatch and synchronization costs.

[The benchmark](../tests/benchmark_torch.py) uses disposable dense layers
with two 128-unit ReLU hidden layers and a linear output. The input and
output sizes are 18→3, 28→9, 38→27 and 68→729. For each mode, `main`
replays the standard-library diagnostic's uniform rows from Random(N)
in batch order 1, 32, 64, 128. `case` reseeds the layer initialization
with 5402 for each case, creates the tensors once and checks dimensions
and finiteness outside the timed loop. Inputs and parameters remain on
device. Equal seeds need not produce equivalent weights across dtypes.

- F measures a forward pass under no-grad.
- FB clears gradients to None, runs a fresh forward and differentiates
  the sum of the first output column. Each row receives upstream
  derivative [1,0,…,0]. FB already includes its own forward.
- Adam measures just a step with fixed synthetic gradients, learning
  rate 0.001 and foreach disabled. Warm-up creates its moment buffers.
  This isolates update cost without training a predictor.
- For each operation `measure` warms up five calls and uses a monotonic
  nanosecond timer over seven windows of ten calls each. Every MPS call
  ends with [synchronization](https://docs.pytorch.org/docs/2.15/generated/torch.mps.synchronize.html),
  including the last warm-up. This includes the wait for completion
  and prevents overlap. Results are medians of window means in µs per
  call. Throughput is $10^6/t$ batches per second or B times that in
  rows per second. The local record retains every window.

### Measured results

N counts chargers and B counts rows. Rates below are batches per second.
The thread column in each heading refers to host intra-op threads.

#### CPU float64 · 1 host thread

| N | B | F µs | FB µs | Adam µs | F batches/s | FB batches/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 12.25 | 68.32 | 75.79 | 81633 | 14637 |
| 1 | 32 | 24.88 | 89.56 | 75.70 | 40187 | 11166 |
| 1 | 64 | 33.37 | 110.74 | 75.88 | 29970 | 9030 |
| 1 | 128 | 47.23 | 136.92 | 75.33 | 21171 | 7303 |
| 2 | 1 | 12.92 | 68.83 | 79.06 | 77419 | 14529 |
| 2 | 32 | 25.39 | 89.38 | 79.39 | 39383 | 11188 |
| 2 | 64 | 34.35 | 112.51 | 78.06 | 29116 | 8888 |
| 2 | 128 | 50.68 | 148.81 | 78.09 | 19730 | 6720 |
| 3 | 1 | 13.44 | 69.69 | 84.56 | 74395 | 14349 |
| 3 | 32 | 27.14 | 94.12 | 84.01 | 36849 | 10624 |
| 3 | 64 | 36.67 | 114.97 | 83.61 | 27270 | 8698 |
| 3 | 128 | 52.81 | 154.07 | 84.00 | 18936 | 6491 |
| 6 | 1 | 18.97 | 79.83 | 215.16 | 52713 | 12527 |
| 6 | 32 | 60.95 | 169.59 | 215.24 | 16408 | 5897 |
| 6 | 64 | 94.08 | 249.60 | 216.35 | 10629 | 4006 |
| 6 | 128 | 165.03 | 405.57 | 217.19 | 6060 | 2466 |

#### CPU float64 · 4 host threads

| N | B | F µs | FB µs | Adam µs | F batches/s | FB batches/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 12.26 | 67.63 | 115.35 | 81549 | 14786 |
| 1 | 32 | 24.92 | 89.00 | 115.20 | 40134 | 11235 |
| 1 | 64 | 32.59 | 110.55 | 112.78 | 30687 | 9046 |
| 1 | 128 | 47.17 | 145.83 | 110.72 | 21201 | 6857 |
| 2 | 1 | 12.87 | 68.75 | 116.11 | 77695 | 14545 |
| 2 | 32 | 25.50 | 90.55 | 114.40 | 39216 | 11044 |
| 2 | 64 | 34.59 | 112.67 | 114.46 | 28912 | 8876 |
| 2 | 128 | 50.90 | 149.32 | 115.66 | 19646 | 6697 |
| 3 | 1 | 13.50 | 69.81 | 136.76 | 74074 | 14324 |
| 3 | 32 | 27.32 | 93.56 | 135.36 | 36597 | 10689 |
| 3 | 64 | 36.61 | 115.22 | 132.43 | 27316 | 8679 |
| 3 | 128 | 53.33 | 154.10 | 133.29 | 18751 | 6489 |
| 6 | 1 | 18.99 | 78.64 | 278.93 | 52655 | 12716 |
| 6 | 32 | 61.19 | 170.16 | 278.97 | 16343 | 5877 |
| 6 | 64 | 103.38 | 269.90 | 285.88 | 9673 | 3705 |
| 6 | 128 | 169.31 | 414.55 | 277.50 | 5906 | 2412 |

#### CPU float32 · 1 host thread

| N | B | F µs | FB µs | Adam µs | F batches/s | FB batches/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 11.80 | 62.27 | 68.65 | 84776 | 16058 |
| 1 | 32 | 23.89 | 87.70 | 69.06 | 41856 | 11403 |
| 1 | 64 | 35.24 | 102.40 | 68.66 | 28376 | 9765 |
| 1 | 128 | 29.12 | 96.69 | 68.78 | 34335 | 10343 |
| 2 | 1 | 11.59 | 62.04 | 70.69 | 86300 | 16118 |
| 2 | 32 | 18.46 | 79.81 | 70.03 | 54176 | 12530 |
| 2 | 64 | 23.14 | 86.12 | 69.94 | 43212 | 11612 |
| 2 | 128 | 29.27 | 99.05 | 70.18 | 34169 | 10095 |
| 3 | 1 | 11.94 | 63.07 | 72.92 | 83741 | 15856 |
| 3 | 32 | 18.86 | 80.65 | 72.93 | 53015 | 12399 |
| 3 | 64 | 23.82 | 87.08 | 72.88 | 41980 | 11484 |
| 3 | 128 | 30.43 | 102.91 | 72.94 | 32868 | 9717 |
| 6 | 1 | 15.87 | 90.29 | 135.98 | 63008 | 11075 |
| 6 | 32 | 34.30 | 105.34 | 135.62 | 29151 | 9493 |
| 6 | 64 | 47.83 | 139.64 | 136.03 | 20906 | 7161 |
| 6 | 128 | 72.62 | 189.77 | 135.89 | 13769 | 5270 |

#### MPS float32 · 1 host thread

| N | B | F µs | FB µs | Adam µs | F batches/s | FB batches/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 178.47 | 352.54 | 385.21 | 5603 | 2837 |
| 1 | 32 | 288.98 | 624.86 | 310.12 | 3461 | 1600 |
| 1 | 64 | 223.26 | 487.90 | 307.14 | 4479 | 2050 |
| 1 | 128 | 311.51 | 472.09 | 319.64 | 3210 | 2118 |
| 2 | 1 | 161.94 | 462.79 | 316.51 | 6175 | 2161 |
| 2 | 32 | 294.29 | 484.71 | 320.42 | 3398 | 2063 |
| 2 | 64 | 228.17 | 466.36 | 315.67 | 4383 | 2144 |
| 2 | 128 | 232.62 | 481.59 | 314.99 | 4299 | 2076 |
| 3 | 1 | 158.82 | 412.47 | 366.20 | 6296 | 2424 |
| 3 | 32 | 210.67 | 526.41 | 333.94 | 4747 | 1900 |
| 3 | 64 | 229.18 | 462.00 | 320.76 | 4363 | 2164 |
| 3 | 128 | 228.94 | 471.37 | 312.98 | 4368 | 2121 |
| 6 | 1 | 159.84 | 432.51 | 358.69 | 6256 | 2312 |
| 6 | 32 | 227.37 | 408.03 | 350.99 | 4398 | 2451 |
| 6 | 64 | 221.29 | 442.98 | 370.73 | 4519 | 2257 |
| 6 | 128 | 344.20 | 409.79 | 347.38 | 2905 | 2440 |

### Interpretation, memory and uncertainty

For six chargers and B = 32 on one float64 CPU thread, the seven
window means ranged from 60.79 to 61.12 µs for F, 168.78 to 170.52 µs
for FB and 206.60 to 220.50 µs for Adam. The corresponding MPS float32
FB range was 383.93–692.47 µs. On the reference CPU the FB throughput
at this size is about 188,688 rows/s (5,896.5 batches/s times 32).
At B = 1 it is about 12,500 rows/s. Four host threads gave similar
forward time at B = 32 and increased the Adam median by about 30%.
Synchronized MPS took longer than single-thread float32 CPU in every
matched timing here. Host dispatch and synchronization are plausible
contributors. The study does not isolate their causes or test pipelining.

Payloads below sum tensor byte counts after Adam initialization. In
float64, parameters and gradients each cost 8P bytes, and Adam has two
moment tensors per parameter tensor plus six scalar step counters.
The six-charger float32 measurements were 477,540 bytes each for
parameters and gradients, plus 955,104 for Adam.

| Chargers | Parameters P | Float64 weight and bias bytes | Gradient bytes | Adam state bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19,331 | 154,648 | 154,648 | 309,320 |
| 2 | 21,385 | 171,080 | 171,080 | 342,184 |
| 3 | 24,987 | 199,896 | 199,896 | 399,816 |
| 6 | 119,385 | 955,080 | 955,080 | 1,910,184 |

These are persistent tensor sizes. Temporary activations, workspaces,
allocator caches, Python objects, inputs, replay and target copies are
excluded. Peak process and unified GPU memory were not measured.

The closest historical comparison is the batch-32 float64 forward
pass from [Step 5.4A, §17](DEEP_RL_FOUNDATIONS.md). Both use the same
shape, ReLU layers and generated rows. Divide the earlier milliseconds
times 1,000 by the current unrounded single-thread microseconds.

| Chargers | Python reference ms | Tensor F µs | Approximate latency ratio |
| ---: | ---: | ---: | ---: |
| 1 | 44.857 | 24.88 | 1,803× |
| 2 | 51.037 | 25.39 | 2,010× |
| 3 | 59.895 | 27.14 | 2,207× |
| 6 | 277.686 | 60.95 | 4,556× |

These descriptive ratios compare different runs and implementations.
They include differences in input representation, validation, weights,
and per-element safeguards. The reference computes separate gradients
per row with forward recomputation. The tensor graph aggregates a batch.
No backward or optimizer speedup is inferred. The windows share one
process and a fixed mode order. Scheduling, thermal state and load are
uncontrolled. There is no independent-run confidence interval. Excluding
simulation, feature construction, masks, data movement, replay, target
calculation, validation and logging prevents a reliable training cost
estimate. The older 59.21-hour projection applies only to the checked
Python reference. No model quality or convergence evidence was collected.

## Regression and historical evidence

[IsolationTests and TensorTests](../tests/test_torch_environment.py)
check the optional pin, actionable error, all core imports without
site packages, arithmetic, invalid results, gradient paths, optimizer
steps, seeded restoration in a fresh process, package drift and MPS.
Deliberately wrong torch and filelock versions were each rejected in
memory. The original environment's diagnostic exits with instructions
to use the isolated interpreter.

| Run | Discovered | Passed | Failed or errored | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Before installation, original | 471 | 471 | 0 | 0 |
| Expanded, original | 482 | 474 | 0 | 8 optional tensor tests |
| Expanded, isolated | 482 | 482 | 0 | 0 |

The HEAD at verification was `e608d87327748ba2b75296dc16c2eff491143c43`
on main with the ongoing Phase 5 edits. Step 4.5, 4.6 and verified 4.7
source manifests matched 42/42, 45/45 and 48/48 entries. Both 4.7 output
hash sets matched 3/3. The original 4.7 source manifest remains 47/48
because of the [documented Step 4.8 runner fixes](PHASE4_SUMMARY.md).
The current runner matches HEAD. All ten policy digests matched
[the model lock](../configs/comparison_models.json). The
[comparison protocol](COMPARISON_PROTOCOL.md) retained SHA-256
`3aca3bf26a46495c332cb8101b759c9f3a0a11eb2be9b9253327cad00b614ce7`.
No held-out scenarios are needed for these checks.

## Proposed review gate for Step 5.4C

After approval, start with one CPU thread and float64. Transfer explicit
weights and biases from the independent reference, check matrix
orientation, test all four sizes, both activations and single and batched
inputs. Compare preactivations, values, parameter derivatives and the
chosen batch reduction. Define scale-sensitive tolerances before measuring.
Include ReLU zero, saturated tanh, invalid values, near ties, exact ties,
infeasible maxima, terminal masks and repeated seeded execution. Verify
that the reference and accelerated path agree on masked decisions with
identical tie-breaking draws. Preserve the standard-library implementation.
Evaluate lower precision and devices separately after numerical review.
