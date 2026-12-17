# Step 5.4D · Independent CPU equivalence audit

## Acceptance protocol written before execution

**Question.** Can the tensor path replace Python arithmetic in bounded
deep control checks? Expect agreement on smooth derivatives and ordinary
development trajectories. There is no universal action equivalence
claim. See [Section 20](DEEP_RL_FOUNDATIONS.md) for the known tanh split.

Read both implementations directly. Python stores rows by output, computes
dot products with scalar sums and propagates deltas through transposed
weights. The backend copies these rows, applies functional linear layers
with broadcast bias, gathers only executed IDs and differentiates by
reverse mode. ReLU slopes agree at zero. The exponential tanh formula
and native kernel can round differently. Python explicitly checks each
stage. Tensor checks also run before activations and through gradient
hooks. Both mask outside the predictor. Neither uses future information.

1. Use the pinned CPU float64 build with deterministic operations and
   one thread of each type. Compare every element by
   $|x-r|\le 10^{-12}+10^{-12}|r|$, with r the Python value. Require
   finite values, exact transfer and restored bytes including nonzero
   biases. Exercise invalid shapes, serialization, overflow and terminal
   masks through regression tests. Repeat deterministic checks.
2. Cross 1, 2, 3 and 6 chargers with linear, ReLU (7), tanh (5,4) and
   ReLU (128,128), and initialization seeds 41 and 73. Use development
   days 42 and 117 respectively at 3× intensity, one entire day per
   model. Compare raw scores in single and batch form, exact masked
   maximizers, chosen IDs and both streams after each decision. Require
   zero discrepancies, no illegal command and terminal rejection.
   Count close lower scores separately. Test forced exact and near ties.
3. Independently aggregate the Python sweeps with math.fsum for each
   parameter. Check all gradients and individual and mean losses for
   fixed feasible actions under half-square and Huber (threshold 1).
   Use separate synthetic inputs and nonzero biases. Check the strongest
   coordinate of every weight and bias tensor against central differences
   of the Python objective, including zero derivatives. Use
   $[L(w+h)-L(w-h)]/(2h)$ with $h=10^{-5}$. This estimator has
   $O(h^2)$ smooth truncation and $O(\epsilon/h)$ roundoff, so require
   $10^{-7}(1+|g|)$ for this independent estimator only. Reject a
   crossed ReLU kink. Keep the original analytical/autograd tolerance.
4. Benchmark checked forward calls on the same parameters and resident
   inputs for all station sizes with (128,128) ReLU, batch 1 and 32.
   One warm-up, five timed calls per case, report median wall time.
   Exclude setup and conversion. Timing is descriptive, never an
   acceptance shortcut. Stop on failed mathematical or regression gates.

For a unique feasible winner j, if every gap $r_j-r_k$ exceeds the
sum of the two per-score error allowances, the ordering against every
competitor survives by the triangle inequality. Equal sets and identical
incoming RNG state give equal seeded draws in catalogue order. Exact ties
have no positive margin. Even a rounded tie split can change whether a
draw occurs and move all later tie draws. Keep the Step 5.4C adversarial
case as an explicit exception to universal equivalence. Do not redefine
equality. Theory uses Lecture 7 pp. 23–24 and Lecture 8 pp. 7, 9–11.

## Observations and interpretation

All 32 cases passed. The 3,072 decisions shared 2 underlying days across
sizes and networks. All single and batch maximizing sets, selected IDs
and post-draw RNG states matched, with no terminal selections, exact ties
or flagged near ties on these trajectories. Maximum score error across
both ranks was 1.7764e−15. Every round trip preserved parameters.
The forced tie tests still demonstrate the known exception. These are
paired checks, not independent samples for a statistical generalization.

| Maximum error | Half-square | Huber |
| --- | ---: | ---: |
| Individual loss | 1.3323e−15 | 4.4409e−16 |
| Batch mean | 4.4409e−16 | 2.2204e−16 |
| Analytical vs autograd absolute | 5.5512e−16 | 1.9429e−16 |
| Relative on nonzero analytical entries | 1.5878e−10 | 6.9894e−12 |
| Analytical vs central difference, 144 coordinates each | 8.0165e−11 | 2.2238e−11 |

All analytical checks passed the mixed tolerance including the small
denominators. The extra zero-bias regression initially failed because
a perturbation changed a ReLU region (discrepancy 0.03007). A central
difference there samples both sides of a kink. The regression now checks
that this case raises, plus a separate smooth fixture with biases 0.125.
No prespecified case or tolerance changed. The isolated suite passed
507/507 including the earlier corruption, stability and masking tests.

### Median resident forward latency on the M3 Pro

| N | B | Python ms | Tensor ms | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1.354 | 0.0842 | 16.1 |
| 1 | 32 | 45.594 | 0.1169 | 390.1 |
| 2 | 1 | 1.564 | 0.0875 | 17.9 |
| 2 | 32 | 50.043 | 0.1200 | 417.0 |
| 3 | 1 | 1.803 | 0.0877 | 20.5 |
| 3 | 32 | 57.827 | 0.1251 | 462.3 |
| 6 | 1 | 8.423 | 0.1772 | 47.5 |
| 6 | 32 | 278.985 | 0.2510 | 1111.5 |

The six-charger single-row ratio is much smaller than the batch ratio.
Neither measures training. Five repeats on one machine cannot establish
a portable throughput bound. Inference uses no-grad and each benchmark
uses initialization 41, default zero biases and input seed 42.

Run `PYTHONPATH=src .venv-torch/bin/python -B -m tests.check_backend_equivalence`.
[The runner](../tests/check_backend_equivalence.py) uses close for
elementwise checks, gradient_check for Python sums and reversible
perturbations, trajectory for the shared station, audit for each seeded
model and timings/benchmark for latency. main emits versioned provenance,
raw repeats and per-case maxima. [AuditTests](../tests/test_backend_equivalence.py)
cover the tolerance, kink, safe margin and RNG split. The local record
is `results/demonstrations/torch_step54d/audit.json`. The bounded gate
passed. Saturated or ill-conditioned learned models remain outside it.
