# Intelligent Electric Vehicle Charging

Reinforcement Learning final project · Dr. Teddy Lazebnik · Four-student team

Development interpreter: CPython 3.12.13 on Apple Silicon.

Delaying a charge until electricity is cheaper can help one driver but leave
too little grid capacity for another vehicle before departure. We investigate
whether a learned station scheduler can reduce electricity cost while
delivering the requested energy by each departure and respecting the grid limit.

## Proposed methodology

1. Formulate the decision problem and document which prices, deadlines, and
   vehicle demands a scheduler can observe at each decision.
2. Build a configurable simulator and check energy accounting, charging limits,
   and departure handling against small hand-calculated cases.
3. Compare traditional strategies, such as earliest-departure-first, with
   candidate agents such as tabular Q-learning or SARSA. Consider DQN if the
   size of the state representation warrants function approximation.
4. Tune on validation scenarios, freeze the settings, then compare policies on
   the same held-out scenarios. Report energy cost alongside unmet energy at
   departure and grid-limit violations. A lower bill alone could reflect less
   energy delivered.

## Development status

Phases 0–4 are complete and committed. The [Phase 5 checkpoint](docs/PHASE5_SUMMARY.md)
is ready for scientific, technical and Safari review. The fixed DQN versus
Double DQN comparison remains unresolved because of numerical failures.
[Results and limitations](docs/DEEP_RESULTS.md) cover the full study.
The simulator implements the [approved mathematical formulation](docs/MDP_FORMULATION.md)
and supports synthetic inputs, a policy interface, recording and offline reports.

All ten Phase 3 steps are approved. The [six online policies](docs/BASELINE_POLICIES.md)
and [offline optimization package](docs/OFFLINE_OPTIMIZATION.md) passed
final technical verification. All 199 automated tests passed. The project
owner gave visual acceptance for Phase 3. Four runs of the
[exploratory baseline benchmark](docs/BASELINE_BENCHMARK.md) reproduced
the same deterministic results across 240 development scenarios.
The Phase 6 scenario pool is reserved. The final comparison protocol
and service thresholds remain open.

Step 4.1 is approved as a provisional [one-charger representation](docs/TABULAR_REPRESENTATION.md).
Step 4.2 is approved. Its [sparse table and masked policy](docs/TABULAR_REPRESENTATION.md#step-42-action-values-and-masked-selection)
support action selection without learning.
[Step 4.3](docs/TABULAR_REPRESENTATION.md#step-43-masked-q-learning)
is approved for one-step masked Q-learning.
[Step 4.4](docs/TABULAR_REPRESENTATION.md#step-44-masked-sarsa) is
approved for masked SARSA. [Step 4.5](docs/TRAINING.md) is approved for
shared training, frozen evaluation and JSON policy export. Both agents'
frozen returns declined across the three development checks.

[Step 4.6](docs/TABULAR_RESULTS.md) passed scientific review and the
project owner's Safari inspection. The [one-charger study](docs/TABULAR_STUDY.md)
found partial recovery with longer training. Both selected settings
use coarser states. They served about 40% of offered energy on nominal
confirmation days. The final test remains unused. Open the local
`results/demonstrations/tabular_step46/report.html` after generation
to inspect every configuration and its saved fits.

[Step 4.7 results and reproduction instructions](docs/COMPARISON_RESULTS.md)
were reviewed and accepted. On 288 new matched one-charger days **neither
frozen learner outperformed any deterministic baseline at any load**.
Both beat uniform Random. Their lower bills relative to Price-Aware
coincided with materially lower service. All six pairings of Immediate,
FCFS, EDF and LST met the service margin at each load because those
policies acted identically. No pair met both the service and lower-bill
criteria. See the [locked protocol](docs/COMPARISON_PROTOCOL.md) and local
`results/demonstrations/tabular_step47_verified/report.html`.

Step 4.8 completed the final Phase 4 verification. All 307 tests pass,
the 288-day replay is byte-identical, all 48 manifest source digests and
10 frozen policy digests match, and the five scenario pools are pairwise
disjoint. The 256 project-wide final-test IDs remain unused and are
reserved for Phase 6. The ±2 point comparable-service margin is kept as
the historical Phase 4 value and must be calibrated before, never after,
the final held-out evaluation. Read the
[Phase 4 summary](docs/PHASE4_SUMMARY.md) first: it collects the
achievements, the negative results and the eight limitations that bound every
number, including that one charger leaves little economic headroom and
that the 0.5× and 3× conditions are off-distribution transfer.

[Step 5.1](docs/DEEP_RL_FOUNDATIONS.md) explains
why the tabular family stops here — the six-point table bound is
361.15 EiB — and implements a deterministic multi-charger feature encoder
for 1, 2, 3 and 6 points, with verified joint action counts of 3, 9, 27
and 729 and maximum feasible counts of 3, 6, 17 and 435. At that checkpoint 344 tests
passed. The encoder required no neural-network dependency or training.

[Step 5.2](docs/DEEP_RL_FOUNDATIONS.md#step-52--provenance-network-mathematics-and-architecture)
adds the action-out value networks (3, 9, 27 and 729 linear outputs),
masked selection, and a dependency-closure provenance manifest that
distinguishes an unrelated added file from a real dependency change. At that checkpoint
404 tests passed. PyTorch installation was deferred. The standard-library
network remains the reference and the core has zero runtime dependencies.

[Step 5.3](docs/DEEP_RL_FOUNDATIONS.md#step-53--experience-replay-infrastructure)
adds the experience replay infrastructure: validated immutable
transitions, bit-packed masks that cut a six-point mask from 5,928 to
200 bytes, a bounded circular buffer with uniform sampling without
replacement, and Phase 4's seeded uniform tie-breaking. At that checkpoint
449 tests passed.

**Step 5.4A is approved.** The [mathematical foundations](docs/DEEP_RL_FOUNDATIONS.md)
describe discrete charging urgency, public snapshot validation, atomic
replay writes, numerical safeguards and version checks. The approved
networks use separate exact inputs and action heads per station size.
Padded inputs alone cannot distinguish every station. The Phase 4
confirmation fits visited 642 distinct coarse states in total.

The original timing projection of about 140 days assumed 120 full
2,000-day fits. The mixed Phase 4 study used 115,000 experimental days.
With numerical checks enabled the six-point reference projects to 59.21
hours per 2,000-day fit. This is a computational estimate. Sections 17–19
of the foundations cover timing assumptions and the 471 passing tests.

**Step 5.4B is approved.** The [PyTorch environment guide](docs/PYTORCH_ENVIRONMENT.md)
covers the isolated installation, exact wheel hashes, hand calculations,
CPU and MPS checks and all 64 synthetic benchmark cases. The original
environment passed 474 tests and skipped eight optional checks. With
PyTorch 2.15.0 in `.venv-torch`, all 482 passed at that checkpoint.

**Step 5.4C is approved.** The [optional CPU float64 network](src/ev_charging/agents/torch_network.py)
supports all four exact station sizes. [Section 20](docs/DEEP_RL_FOUNDATIONS.md#20--step-54c--cpu-tensor-implementation)
derives the batch loss and records initial comparisons. All 36 sampled
decisions matched. A separate tiny tanh example split an exact tie, so
the audit must preserve this limitation. At Step 5.4C, 502 tests passed
in the isolated environment. The original passed 475 with 27 optional skips.

**[Step 5.4D — Independent backend audit](docs/BACKEND_EQUIVALENCE.md)**
All 3,072 decisions on 32 development episodes matched. Both loss
gradients passed analytical and central difference checks. The exact
tie limitation remains. The isolated suite passed 507 tests.

**[Step 5.4E — Masked DQN](docs/DEEP_CONTROL.md)**
The masked target, fixed gradients, replay clocks and optimizer fixtures
passed. The isolated regression suite passed 517 tests.

**[Step 5.4F — Station integration](docs/DEEP_CONTROL.md)**
All sizes completed three short development days each. There were
1,152 feasible decisions and 260 updates. Service remained poor.
All 523 isolated tests passed.

**[Step 5.5 — Masked Double DQN](docs/DEEP_CONTROL.md)**
The shared DQN learner now supports separate online selection and
target evaluation with its own bootstrap tie stream. The hand fixture
gave −3 and −7. All 530 isolated tests passed.

**[Step 5.6 — Reproducible deep pilots](docs/DEEP_TRAINING.md)**
Both agents reproduced their checkpoints, scientific curves and HTML
reports exactly across repeated runs. Both completed zero validation
sessions after four training days. All 543 tests passed with PyTorch.
The core passed 482 tests and skipped 61 optional checks.

**[Step 5.7A — Development diagnosis and calibration](docs/DEEP_DIAGNOSTICS.md)**
Both agents learned the known terminal action. Longer two-charger fits
recovered some service, with reversals and two all-idle endpoints under
slower target synchronization. One initialization and eight reused
development days cannot establish a preferred setting. The diagnostic
guide includes the local learning curves and reproduction commands.
At that checkpoint both suites discovered 548 tests. Core
passed 484 with 64 optional skips. PyTorch passed all 548.

**Steps 5.7B and 5.8 — Amended balanced study and confirmation.**
The [original stop](docs/DEEP_STUDY_STOP.md), [forensic evidence](docs/DEEP_STABILITY.md)
and [approved post-observation amendment](docs/DEEP_AMENDMENT_APPROVAL.md)
are preserved separately. Both searches selected C01. Of 228 assigned
fits, 217 completed and 11 crossed numerical limits. Neither selected agent
showed lower bills at comparable service under the historical rule.
Open `results/demonstrations/deep_amended/report.html` locally for the
interactive study. The [verification guide](docs/PHASE5_SUMMARY.md)
explains how to check the retained evidence. Phase 6 has not started.
All 256 reserved scenarios remain sealed.

See the [phase plan and verification results](docs/PROJECT_PLAN.md),
[course requirements](docs/REQUIREMENTS.md) and [decision record](docs/DECISIONS.md).

## Local setup

Run the commands from the repository root in zsh or bash. On a fresh checkout,
verify that the interpreter reports 3.12.13, then create the local environment:

```sh
python3.12 --version
python3.12 -m venv --without-pip .venv
```

For an existing environment, start here. The import check uses the source
directory for this command only and prints the package file being loaded:

```sh
source .venv/bin/activate
python --version
PYTHONPATH=src python -c "import ev_charging; print(ev_charging.__file__)"
deactivate
```

The simulator uses the standard library. Keep the lecturer's reference PDFs
local under `references/`. The working rules are in [AGENTS.md](AGENTS.md).

## Reproduce the tabular development check

Use a fresh output name under the ignored `results/demonstrations/`
directory. The [training guide](docs/TRAINING.md) explains the settings,
metrics, diagnostic curves and saved policy format.

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -B tests/check_training.py --name tabular_step45_replay
```

## Reproduce a simulator demonstration

Use a new or empty output directory. Open the resulting `report.html`
directly in a browser. These commands use synthetic inputs and random
feasible actions to verify the simulator.

```sh
PYTHONPATH=src .venv/bin/python -B -m ev_charging.demonstrate \
  --chargers 6 --seed 42 --demand-multiplier 1 --action-seed 7 \
  --output results/demonstrations/six_chargers_seed42
```

See the [demonstration guide](docs/SIMULATION_DEMONSTRATION.md) for all
three scenarios, file schemas and interpretation. The [environment API](docs/ENVIRONMENT_INTERFACE.md)
and [verification commands](tests/README.md) describe the underlying checks.
