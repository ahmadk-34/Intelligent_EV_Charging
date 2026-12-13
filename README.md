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

Phases 0 and 1 are complete. The [approved mathematical formulation](docs/MDP_FORMULATION.md)
defines the daily scheduling objective, energy accounting, capacity constraints,
and departure rules. Phase 2, implementation of the charging station simulator,
is next. The tariff profile and session distributions remain open.
See the [phase plan](docs/PROJECT_PLAN.md), [course requirements](docs/REQUIREMENTS.md),
and [decision record](docs/DECISIONS.md).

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

The scaffold uses the standard library. Keep the lecturer's reference PDFs
local under `references/`. The working rules are in [AGENTS.md](AGENTS.md).
