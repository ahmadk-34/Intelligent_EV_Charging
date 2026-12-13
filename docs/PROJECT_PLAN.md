# Development phases

Phases 0 and 1 are complete. The [approved Phase 1 formulation](MDP_FORMULATION.md)
and its worked cases provide the specification for Phase 2, charging station
simulation. Phases 2–8 are planned work.

| Phase | Work | Evidence for review |
| --- | --- | --- |
| 0. Project initialization | Review course materials, agree on scientific standards, verify Python, and establish the repository. | Working setup instructions, package import check, course requirements map, and decision record. |
| 1. Problem formulation and mathematical foundations | Specify observations, state, feasible actions, transitions, reward, objective, and horizon. Distinguish future information from forecasts available at decision time. | Reviewed mathematical formulation, explicit assumptions, units, and a worked scheduling example. |
| 2. Charging station simulation | Implement the approved dynamics and configurable inputs. Define behavior when available energy cannot satisfy all requests. | Seeded replay and tests for energy balance, grid capacity, arrivals, departures, and infeasible demand. |
| 3. Traditional baseline strategies | Select and justify non-learning schedulers that use the same observations and feasible actions as the agents. | Tested reference schedules and hand-calculated examples, including deadline conflicts. |
| 4. Reinforcement learning agents | Derive the update rules and assess representation size before choosing methods. Q-learning, SARSA, and, conditionally, DQN are candidates. | Justified selection grounded in course material and research, tested updates, and small-instance sanity checks. |
| 5. Training and hyperparameter optimization | Separate training and validation scenarios, define the search space, budget, and selection criterion, and log trials. | Reproducible search record and frozen policies and settings for final evaluation. |
| 6. Scientific experiments and statistical evaluation | Prespecify hypotheses, paired test scenarios, independent training seeds, metrics, and uncertainty analysis. | Reproduction instructions, tables and figures, qualitative traces, failures, and interpretation of cost alongside service and feasibility. |
| 7. Interactive graphical user interface | Display approved scenarios, schedules, and evaluation measures through the same simulation and evaluation interfaces used in experiments. | A reproducible example whose displayed values agree with recorded metrics. |
| 8. Final report and presentation | Synthesize methods, evidence, comparisons to existing work, contributions, and limitations. | Formatted report, reproduction instructions, and a rehearsed 15-minute presentation. |
