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

Phases 0–3 are complete. Phase 4 has not started.
The simulator implements the [approved mathematical formulation](docs/MDP_FORMULATION.md)
and supports synthetic inputs, a policy interface, recording and offline reports.

All ten Phase 3 steps are approved. The [six online policies](docs/BASELINE_POLICIES.md)
and [offline optimization package](docs/OFFLINE_OPTIMIZATION.md) passed
final technical verification. All 199 automated tests passed. The project
owner gave visual acceptance for Phase 3. Four runs of the
[exploratory baseline benchmark](docs/BASELINE_BENCHMARK.md) reproduced
the same deterministic results across 240 development scenarios.
Final research scenarios and comparable-service criteria remain open.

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
