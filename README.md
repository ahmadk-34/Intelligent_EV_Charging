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

Phases 0–3 are complete. Phase 4 is complete and awaiting the
project owner's checkpoint approval. Phase 5 has not started.
The simulator implements the [approved mathematical formulation](docs/MDP_FORMULATION.md)
and supports synthetic inputs, a policy interface, recording and offline reports.

All ten Phase 3 steps are approved. The [six online policies](docs/BASELINE_POLICIES.md)
and [offline optimization package](docs/OFFLINE_OPTIMIZATION.md) passed
final technical verification. All 199 automated tests passed. The project
owner gave visual acceptance for Phase 3. Four runs of the
[exploratory baseline benchmark](docs/BASELINE_BENCHMARK.md) reproduced
the same deterministic results across 240 development scenarios.
Final research scenarios and comparable-service criteria remain open.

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
are ready for review. On 288 new matched one-charger days **neither
frozen learner outperformed any deterministic baseline at any load**.
Both beat uniform Random. Their lower bills relative to Price-Aware
coincided with materially lower service, and no pair met the service
margin. See the [locked protocol](docs/COMPARISON_PROTOCOL.md) and local
`results/demonstrations/tabular_step47_verified/report.html`.

Step 4.8 completed the final Phase 4 verification. All 307 tests pass,
the 288-day replay is byte-identical, all 48 manifest source digests and
10 frozen policy digests match, and the five scenario pools are pairwise
disjoint. The 256 project-wide final-test IDs remain unused and are
reserved for Phase 6. The ±2 point comparable-service margin is kept as
the historical Phase 4 value and must be calibrated before, never after,
the final held-out evaluation. Read the
[Phase 4 summary](docs/PHASE4_SUMMARY.md) first: it collects the
achievements, the negative results and the six caveats that bound every
number, including that one charger leaves little economic headroom and
that the 0.5× and 3× conditions are off-distribution transfer.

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
