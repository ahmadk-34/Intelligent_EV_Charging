# Intelligent EV Charging: Permanent Project Standards

## Project scope

This repository develops a scientifically rigorous reinforcement learning (RL)
system for intelligent electric-vehicle charging under dynamic electricity
prices, limited grid capacity, heterogeneous vehicle demands, and departure
deadlines.

Work incrementally. Implement only the current approved step. Do not initialize
the full project architecture, simulation, agents, GUI, or experiments unless
that work is explicitly approved in a later step.

## Academic requirements from the lecturer

The following requirements are taken from `references/final_project.pdf` and
are mandatory project requirements, not implementation preferences:

- Propose a distinctive, relevant, challenging, and feasible RL project.
  The lecturer encourages original ideas or novel approaches to existing problems.
- Define the RL problem clearly: states, actions, rewards, environment
  dynamics, and objective.
- Ensure real-world data is available and accessible when used; if simulation
  is needed, create or use an environment with sufficient challenge.
- Justify the selected RL algorithm or algorithms based on the problem and
  relevant research.
- Conduct a thorough hyperparameter exploration.
- Define appropriate evaluation metrics and compare approaches.
- Deliver a written report covering the project overview, problem
  formulation, methodology and tuning, quantitative and qualitative results,
  discussion including comparison and limitations, and conclusions.
- Deliver clean, organized, readable code with reproducibility instructions
  and version-control usage.
- Give a clear 15-minute presentation. The team chooses whether and how to
  use visual aids.
- Follow academic-integrity requirements: no plagiarism or collusion, and all
  group members must contribute. Groups may contain up to four students.
- Target a report length of 8–20 pages excluding the reference list, with 1.5
  line spacing, Arial 12-point font, and one-inch margins.

The repository must not claim that an item is mandatory when the guidelines
only encourage it. The project should demonstrate its potential practical
impact. Innovative techniques are encouraged, theoretical contributions are
optional where applicable, and the team chooses its visual aids.

## Proposed engineering decisions

The following are working decisions for this repository and may be revised by
explicit agreement:

- Use a configurable simulated charging-station environment as the initial
  experimental platform.
- Keep simulation, MDP/environment definitions, agents, training, evaluation,
  experiments, analysis, visualization, and GUI concerns separate.
- Implement fundamental algorithms from scratch where practical for learning
  value, while avoiding unnecessary dependencies and overengineering.
- Start with meaningful non-learning charging baselines and only add more
  advanced RL methods when the problem scale and evidence justify them.
- Run controlled-seed experiments with documented configurations, separate
  hyperparameter selection from final evaluation, and report uncertainty and
  unsuccessful outcomes honestly.
- Design for execution on a personal MacBook without specialized hardware.

These decisions are hypotheses about a good project design, not academic
requirements and not evidence that RL will outperform a traditional strategy.

## Scientific standards

- Every experiment must state a research question, hypothesis, methodology,
  controlled variables, evaluation metrics, results, and interpretation.
- Do not fabricate, manipulate, selectively hide, or overstate results.
- Report limitations, failed or unstable runs, unexpected behavior, and
  uncertainty.
- Keep training, hyperparameter selection, and final evaluation distinct.
- Compare RL agents with meaningful traditional baselines under matched
  scenarios and evaluation budgets.
- Make all stochasticity explicit through controlled random seeds and record
  configurations, software versions, and relevant environment settings.
- State mathematical assumptions, units, time resolution, reward conventions,
  constraints, termination conditions, and feasibility rules explicitly.
- Treat the lecturer's PDFs as academic reference material only. Do not upload,
  redistribute, or commit them.

## Implementation standards

- Use clean, modular Python following PEP 8, meaningful names, type hints, and
  appropriate docstrings.
- Explain the theoretical and mathematical foundation before implementing an
  algorithm.
- Explain the purpose of every new file, class, function, and important
  variable in documentation or review notes.
- Prefer small, testable units and automated tests for correctness, including
  environment transitions, constraints, reward calculations, and algorithmic
  updates.
- Prefer configuration over unnecessary hardcoded values.
- Keep dependencies minimal. Never install a dependency without explicit user
  approval.
- Do not add a GUI or large framework before the underlying environment and
  evaluation behavior are validated.

## Repository and change-control rules

- Preserve existing files and unrelated user changes.
- Never commit, push, delete existing files, or install dependencies without
  explicit user approval.
- Do not upload or commit `references/` or any lecturer reference PDF.
- Keep macOS-generated files such as `.DS_Store` out of version control.
- Before changing files, inspect the current worktree and avoid overwriting
  unrelated edits.
- After changes, report exactly which files were created or modified and which
  checks were performed.

## Reference hierarchy

1. The user's explicit instructions for the current step.
2. The lecturer's final-project guidelines for academic requirements.
3. The RL lecture materials for theoretical grounding.
4. This file for persistent project and engineering standards.
5. Proposed implementation choices, which remain revisable.

When sources do not specify a detail, label the decision as an assumption or
proposal and ask for approval when it materially affects the project scope,
scientific validity, or external commitments.
