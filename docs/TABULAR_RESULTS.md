# Step 4.6 · Why did frozen charging returns decline?

**Status.** The study passed report-based scientific review. The project
owner inspected and accepted the interactive report in Safari.
The [protocol](TABULAR_STUDY.md)
preceded the study. The [original diagnostic](TRAINING.md#development-diagnostic-results)
and all its unfavorable results remain available. The simulator, reward,
agents and encoder defaults are unchanged.

**Finding.** Longer training partly reversed the decline. In the fixed
budget investigation both methods still trailed uniform feasible action
selection after 5,000 days. Under a separate bounded search both coarse
settings advanced for each algorithm. The resulting candidates improved
on their matched untrained reference on validation B while spending
more on electricity. They served only about 40% of offered energy at
nominal load. These findings do not establish acceptable service,
convergence or a ranking against traditional schedulers.

## Reproduction and evidence

From the repository root on CPython 3.12.13, use the existing environment.
The first command creates the required development reference only on a
fresh checkout. Preserve any existing directory. Use a new run name
for each study and match it in both commands.

```sh
if [ ! -d results/demonstrations/tabular_step45 ]; then
  PYTHONPATH=src .venv/bin/python -B tests/check_training.py --name tabular_step45
fi
PYTHONPATH=src .venv/bin/python -B -m experiments.run_tabular_study --name tabular_step46 --workers 4
PYTHONPATH=src .venv/bin/python -B -m experiments.tabular_report --name tabular_step46 --replay
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -v
```

Open `results/demonstrations/tabular_step46/report.html` locally with
JavaScript enabled. The report embeds every fit group's statistics.
Use the algorithm and metric selectors, load selector, and fit and
probe menus. Links to individual files require the surrounding run
directory. On an existing complete run the report command audits the
inputs and outputs again and refuses to replace different content.
The optional `--replay` flag also reloads every model to reproduce the
frozen probes. The scientific results are seeded. Timings, gzip metadata and machine
details can differ.

The ignored study directory contains the following records.

- `manifest.json` records the command, platform, schedules, simulator,
  tariff, arrival model, seed rules and input SHA-256 hashes.
  `partitions.json` records all disjoint IDs. No reserved day was built.
- Each stage has an ordered `*_plan.json` and a ranked `*_scores.json`
  with every block score and wall time. `complete.json` records completion.
- Each `fit_NNN/` has a summary, `training.jsonl.gz`, frozen daily
  records per checkpoint and load, and `policy_K.json` for each saved
  episode count K. Every daily record includes the seed, actions and
  metrics. Policy snapshots include visits. All fits were retained.
- `analysis.json` aggregates 40 algorithm-by-stage settings, including
  unsuccessful ones. It contains all block means, curves, probe counts,
  service metrics, dispersion and paired differences used in the HTML.

## Development replay

The four-day greedy returns after 8, 16 and 24 training days exactly
reproduced the Step 4.5 decline. The zero-day reference was −136.74 CU.
Daily returns below use the same four probe days. Exploratory probes
keep weights frozen and use the last ε of the block. They isolate action
selection from learning on new scenarios.

| Method | Greedy 8 | Greedy 16 | Greedy 24 | Exploratory 24, ε = 0.1 | Last 8 training days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q-learning | −136.63 | −142.79 | −152.82 | −149.06 | −230.04 |
| SARSA | −136.63 | −141.22 | −151.29 | −149.06 | −226.47 |

The last training block used different days and a changing policy.
At 24 days, all 286 idle-only probe choices were familiar. On 98
multiple-ID decisions, Q-learning encountered 72 unseen states and
selected 85 unseen pairs. SARSA encountered 71 and selected 86.
There were 238 and 236 unseen columns respectively out of 294 legal
columns, yet just six and seven strict unseen preferences. Those counts
exclude all-unseen ties. Both completed one of six admitted sessions.

Changing only the initial estimate to −25 CU reproduced the same
training and probe actions in these development trajectories. The
[prior-shift calculation](TABULAR_REPRESENTATION.md#step-46-interpreting-coverage-and-prior-shifts)
helps explain why this intervention may have little immediate effect.
The replay cannot determine the dominant cause.

## Budget curves on validation A

Each column uses the same constant ε = 0.3, α = 0.2, current bins
and zero prior over three 5,000-day fits per method. All 48 validation
days, including three empty days, are retained. The shared zero-day
policy breaks ties uniformly. Reward and bill are CU/day, shortage is
unmet admitted battery kWh/day. The last column counts charging commands
among multiple-ID decisions pooled across fits.

| Method | Episodes | Reward | Bill | Shortage | Charge / opportunities |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0 | −122.97 | 24.20 | 19.75 | 2349 / 3510 |
| Q-learning | 100 | −168.25 | 15.48 | 30.55 | 1521 / 3953 |
| Q-learning | 500 | −215.46 | 6.00 | 41.89 | 642 / 4078 |
| Q-learning | 2,000 | −189.32 | 10.50 | 35.76 | 1120 / 4167 |
| Q-learning | 5,000 | −144.78 | 18.99 | 25.16 | 1830 / 4167 |
| SARSA | 100 | −165.52 | 16.01 | 29.90 | 1571 / 3965 |
| SARSA | 500 | −210.23 | 6.74 | 40.70 | 757 / 4095 |
| SARSA | 2,000 | −181.53 | 11.82 | 33.94 | 1248 / 4162 |
| SARSA | 5,000 | −141.12 | 19.82 | 24.26 | 1908 / 4149 |

Paired changes from 100 to 5,000 episodes were +23.47 CU/day
[−0.73, 47.66] and +24.40 [12.36, 36.43] respectively. Both curves
bottomed out at the 500-day **observed checkpoint**. At that point:

- Only 25/9,746 and 19/9,729 idle-only pairs were unseen. The
  corresponding multiple-ID counts were 512/4,078 and 552/4,095.
  Strict preferences accounted for 224 and 278 decisions. At 5,000,
  unseen selected pairs fell to 23/4,167 and 27/4,149 on active decisions.
- Q-learning charged on 72/1,650 can-wait and 64/219 must-charge
  decisions. SARSA charged on 124/1,704 and 67/209. At 5,000,
  must-charge counts rose to 617/691 and 462/542. At 500 all positive
  shortage was recorded at departures already classed as infeasible
  at the start of that interval. Earlier choices can create this condition.
  It does not identify unavoidable shortage at arrival.
- In the training block ending at 500, returns were −193.48 and −191.50,
  with mean absolute TD errors 2.09 and 2.15 CU. By 5,000 errors were
  2.61 and 2.76. Average distinct training pairs grew from 5,817 and
  5,863 to 10,460 and 10,639. Across fits, the mean median state visit
  count rose from three to 12.33 and 12.67 respectively. At 5,000 the
  most visited key still averaged 4,966 visits in each method.

Immediate energy expense and delayed departure penalties could favor
early inaction until penalties propagate. Sparse coverage and optimistic
values are plausible contributors. Continued weak service with few
unseen pairs argues against taking coverage alone as an explanation.
Visitation, urgency and episode returns depend on earlier policy choices.

## Sequential screens on validation A

Every entry below averages three independent fits on matched training
blocks with distinct behavior streams. Score is nominal greedy reward
after 500 episodes. The HTML includes individual fit scores, uncertainty
and secondary measures for every entry.

| Method | α | Constant | Linear | Exponential |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0.05 | −217.45 | −218.01 | −222.03 |
| Q-learning | 0.2 | −217.55 | −213.97 | −215.48 |
| Q-learning | 0.5 | −213.17 | **−212.10** | −213.49 |
| SARSA | 0.05 | −217.43 | −218.46 | −219.39 |
| SARSA | 0.2 | −211.11 | −211.20 | −212.26 |
| SARSA | 0.5 | **−195.38** | −199.38 | −203.98 |

Each schedule's strongest mean used α = 0.5. Every cell fell below
the uniform reference. Exploration amount and timing varied together.
Screen B fixed the best rate and schedule per method and used fresh
behavior streams, so even repeated control cells can move.

| Method | Prior CU | Current | Coarse | Fine |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0 | −213.89 | −118.65 | −156.18 |
| Q-learning | −25 | −212.86 | −105.14 | −156.63 |
| SARSA | 0 | −192.91 | −123.79 | −150.99 |
| SARSA | −25 | −197.59 | −120.97 | −149.36 |

For zero-prior Q-learning, coarse keys left 81/4,165 selected active
pairs unseen versus 540/4,105 current and 2,307/3,790 fine. Coarse
keys pooled multiple exact remaining times in 168 of 191 repeated keys
per probe on average, with a 7.07 kWh mean demand span. Fine keys had
zero deadline mixing and a 5.07 kWh span. Fine still outscored current
despite greater sparsity. Coarse changes clock, demand and deadline
jointly. Results support testing pooling under this budget, without
isolating any one bin boundary or establishing Markov sufficiency.

## Confirmation and recommendations

Both finalists per method used coarse bins. For each, five fresh fits
used 2,000 nominal days each. All saw the same 96 validation B days,
including four empty days. Each batch had 298 offered sessions, 178
admitted and 120 rejected. Counts repeat across fits. Rates pool
numerators and denominators. All commands were feasible, peak power
was 11 kW and capacity violations were zero.

| Method | Prior | Mean reward ± fit SD | 95% interval | Bill | Shortage | Energy admitted / offered | Complete admitted / offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | any | −146.30 | — | 25.39 | 24.18 | 57.4% / 33.8% | 28.1% / 16.8% |
| Q-learning | 0 | **−119.06 ± 3.09** | [−122.89, −115.22] | 28.39 | 18.13 | 68.1% / 40.1% | 40.1% / 24.0% |
| Q-learning | −25 | −119.39 ± 1.53 | [−121.29, −117.49] | 28.67 | 18.14 | 68.0% / 40.1% | 42.1% / 25.2% |
| SARSA | 0 | −125.90 ± 3.36 | [−130.08, −121.73] | 27.72 | 19.64 | 65.4% / 38.5% | 31.9% / 19.1% |
| SARSA | −25 | **−119.94 ± 7.50** | [−129.25, −110.63] | 29.24 | 18.14 | 68.0% / 40.1% | 39.2% / 23.4% |

- **Q-learning, fits 105–109.** Use α = 0.5, linear ε from 0.6 to
  0.1 over 2,000 days and initial value 0. Paired mean advantage over
  −25 was 0.34 CU/day [−4.36, 5.03]. The alternative completed more
  sessions. The prespecified reward criterion favors zero. Change
  versus uniform was +27.24 [23.41, 31.08].
- **SARSA, fits 110–114.** Use α = 0.5, constant ε = 0.3 and initial
  value −25. Paired mean advantage over zero was 5.96 [−5.62, 17.54].
  Change versus uniform was +26.36 [17.05, 35.67].
- Both use hourly clock bins, energy edges 2.6125, 10.45, 20.9 kWh,
  remaining-interval edges 1, 4, 16, unchanged exact urgency calculation
  before binning, live feasibility, γ = 1 and penalty 5 CU/kWh.
  Recommendations concern settings. No individual fit was selected.

**Robustness only.** At 0.5× traffic the selected Q-learning and SARSA
means were −86.03 and −85.47 CU/day with 50.8% and 51.4% of offered
energy served. At 3× the means fell to −230.04 and −228.63 with 22.8%
and 23.0% served. Light traffic included 22 empty days and heavy
traffic none. Changing intensity also changes offered energy and the
scale of returns. No alternate load entered selection.

**Inference limits.** The descriptive 95% t intervals use three or five
fit means or matched block differences. They condition on shared days
and tie streams. They omit validation sampling uncertainty, selection
bias and multiplicity. Both prior contrasts include zero. The uniform
reference is shared across repetitions. Validation B selected the
recommendations, so even these intervals cannot support a held-out
performance claim. The staged design can miss interactions and the
linear schedule stretches at confirmation. Single-point synthetic
scenarios do not capture multi-point competition or external validity.
No final test, formal baseline comparison or convergence claim follows.

## Computation and verification

A 100-day development pilot took 0.270 s, projecting about 311 serial
seconds before overhead. On the local arm64 Mac, four workers finished
the study in 110.62 s wall time. Training clocks summed to 347.68 s
across workers, including day recording and excluding probes and model
serialization. Wall times include these operations. The local results
occupy about 120 MiB.

| Stage | Fits | Training days | Wall seconds |
| --- | ---: | ---: | ---: |
| Development replay | 4 | 96 | 0.31 |
| Fixed budget | 6 | 30,000 | 32.50 |
| Rate and schedule | 54 | 27,000 | 23.42 |
| Resolution and prior | 36 | 18,000 | 15.26 |
| Confirmation | 20 | 40,000 | 39.09 |

The 115,000 experimental training days produced **11,040,000 learning
updates** (96 per day). The 96 development replay days added **9,216**
updates outside the experimental sample. Together these total 11,049,216
updates across the 120 fits, excluding the separate timing pilot.
Frozen probes performed zero updates.
All 176 saved snapshots passed round trips. Raw action counts,
scenario order, rewards, coverage, metrics, model hashes and rankings
were checked. A separate reload and replay of all 17,408 frozen days
reproduced actions, metrics and diagnostics in 46.53 s including audit.
This includes repeated references and explanatory probes. These days
are not independent samples. The 256 final IDs were allocated only.
The initial development check exposed a JSON difference between integer
and floating-point discount values. The runner now takes the simulator's
configured discount directly. Both original policy hashes matched
before proceeding with the search.

All 286 prior and nine new tests passed. Local Chrome exercised 96
group and checkpoint combinations per viewport at 500 and 1,366 px,
including both algorithms, with separate metric and load control checks.

## Implementation guide

- [Design](../experiments/tabular_design.py) fixes stage budgets, loads,
  schedules and tie seeds. `partitions` allocates IDs. `Candidate`
  validates settings and supplies a stable name and encoder. `Trial`
  validates assignments and supplies policy seed, checkpoints and days.
  `candidates` defines advancement, `rank` orders complete finite scores,
  and `interval` summarizes fit variation.
- [Runner](../experiments/run_tabular_study.py) uses `execute` for
  bounded parallel stages, `run_trial` for one continuous policy stream,
  `check_replay` for Step 4.5 equality and `nominal` for the sole score.
  `digest`, `write` and `raw_days` hash files and create exclusive JSON
  and compressed records. The nested `scientific` excludes timings.
  The runner reuses the internal Step 4.5 `_learn_day` update sequence.
- [Measurement](../experiments/tabular_measure.py) uses `visits` for
  training reuse, `probe` for read-only evaluation, `diagnose` for
  coverage, urgency and physical ranges, `aggregate` and its `total`
  helper for all-day statistics and `ratio` for undefined denominators.
  The multi and single counters separate active and idle-only choices.
  State and pair suffixes count unseen occurrences. Strict counts
  exclude wholly unseen rows. The alias measurements use repeated
  active keys within one frozen batch.
- [Analysis](../experiments/tabular_analysis.py) uses `read`,
  `verify_rows` and `audit` to reconcile manifests, raw records and
  rankings. `replay_probes` independently regenerates saved probe days
  and compares actions and metrics. `combine` pools service totals.
  `summarize_cell` aligns
  repetitions, `paired` subtracts matched means and `analyze` constructs
  the report data. The `winner_minus_zero` field compares with episode
  zero, regardless of the initial value.
- [Publisher](../experiments/tabular_report.py) uses `render` to escape
  embedded data and `publish` to protect existing files. In the
  [HTML template](../experiments/tabular_report.html), `overview`,
  `budget`, `replay`, `screens` and `confirmation` render the study
  sections. `update`, `choose` and `inspect` connect filters to raw fits.
  `group` and `last` select ordered settings and nominal endpoints.
  The other helpers format numbers, ratios, intervals, labels, links,
  tables and SVG curves. No remote assets or services are used.
- [Tests](../tests/test_tabular_study.py) exercise allocation,
  advancement, configuration rejection and nominal selection in
  `DesignTests`. `AnalysisTests` checks paired arithmetic, pooled
  metrics, a temporary development replay, corrupt records, escaping
  and output preservation. No archived results are needed to run them.
