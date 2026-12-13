# Architectural decisions and research assumptions

| Adopted decision | Alternative considered | Justification |
| --- | --- | --- |
| Keep importable code in `src/ev_charging/` and tests outside the package. | Put the package directly at the repository root. | The source layout makes the import path explicit and keeps study files outside package discovery. |
| Declare project metadata and setuptools package discovery in `pyproject.toml`. Use a command-local source path for development checks. | Install the project in editable mode now. | The initial import uses only Python's standard library. The build backend is a build-time declaration for future packaging. |
| Target the Python 3.12 series and record CPython 3.12.13 as the development interpreter. | Promise compatibility across multiple minor versions. | The four students can reproduce the verified environment. Broader interpreter support can follow compatibility testing. |
| Keep configs, experiment protocols, tests, and docs in separate top-level directories. Add implementation modules when their behavior is approved. | Create all anticipated components up front. | Configuration files describe inputs, experiment records describe comparisons, and tests check correctness. Each can evolve independently. |

## Boundaries for later implementation

The simulator will own physical transitions and charging constraints. Baselines
and RL agents will choose actions using the available observations. Training
will update agents, and evaluation will measure frozen policies on shared
scenarios. Scientific plots and the GUI will consume recorded trajectories
and metrics so that a displayed electricity bill agrees with the evaluation.

## Open scientific decisions

- In phase 1, agree on the time step, price information available at decision
  time, arrival and departure assumptions, and how to assess unmet demand.
- In phase 2, document the source or generation process for prices and vehicle
  requests, including parameter units and how runs are seeded.
- In phases 3–5, justify baseline and agent choices, the search budget, and
  the split between training, validation, and final test scenarios.
- In phase 6, define the statistical unit and uncertainty estimates before
  interpreting test outcomes. Whether RL reduces cost at comparable service
  and grid feasibility remains an open question.

For future decisions, record the phase, decision status, alternatives,
rationale, and any evidence that would prompt reconsideration.
