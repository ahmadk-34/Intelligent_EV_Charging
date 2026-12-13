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

- Phase 2 will specify the synthetic tariff profile and the distributions of
  arrivals, parking durations, battery capacities and energy demands.
- The learning and tuning phases will choose state discretization and
  aggregation, hyperparameter search ranges, and search budgets.
- Comparable-service thresholds and final experimental protocols remain open,
  including scenario splits, statistical units, and uncertainty estimates.

For future decisions, record the phase, decision status, alternatives,
rationale, and any evidence that would prompt reconsideration.

## Approved Phase 1 mathematical decisions

The team approved the following decisions at the Phase 1 checkpoint. The
[mathematical formulation](MDP_FORMULATION.md) gives their equations and boundary cases.

| Approved initial model | Justification |
| --- | --- |
| For 1, 2, 3 and 6 points use grid caps of 11, 11, 16.5 and 33 kW, respectively. | One point isolates vehicle physics. Larger stations expose allocation decisions under a binding shared limit. |
| Retain discrete feasible-action constraints, action masking, and independent validation against requested power. Retain the target-capped grid-energy, battery-energy, SoC and remaining-demand equations. | Reserving requested power respects the grid cap. Billing actual grid input and counting battery gain separately accounts for losses. |
| Deliver constant requested power until target or interval end. Record both instantaneous peak and interval-average draw. | A short top-up can draw the full command while averaging much less over a quarter-hour. |
| Generate only within-day deadlines, allow delivery throughout the last eligible interval, and assess each departure shortage once after delivery. | The day closes with every admitted session accounted for, including departures at the terminal boundary. |
| Retain the finite-horizon expected-return objective and reward of negative electricity cost minus weighted departure shortage. Start with configurable γ = 1.0 and λ = 5 CU per unfulfilled battery kWh. | Equal daily weighting preserves the total-cost interpretation. The shortage weight makes the service trade-off explicit. |

## Supporting design proposals

| Proposal | Alternative considered | Rationale |
| --- | --- | --- |
| Process departures before new arrivals, hold points until declared departure, and admit in an exogenous order. | Queue arrivals or release satisfied vehicles early. | Identical offer streams then give identical admissions across policies. Report rejected requests in all-offer metrics. |
| Give all online policies the exact current station and known tariff schedule. | Expose the pre-sampled day or assume bins are Markov. | Realized future offers remain private. Aggregation can merge states with different feasible actions or rewards. |
| Compare small cases to a discrete offline minimum-shortage schedule. | Treat all unmet demand as algorithm error. | Deadlines and capacity can make some demand impossible. A hindsight optimum measures attainable service with extra information. |
