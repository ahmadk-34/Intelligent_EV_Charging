# Phase 7 — Interactive graphical interface

Status: implementation and baseline/data-contract checks complete; full frozen-model smoke run and owner browser acceptance pending.

## Workflow
Run from the project's root, using the same WSL virtual environment that passed Phase 6.

```bash
python -P phase7_gui/test_gui.py
python -P phase7_gui/build_gui.py
```

Open the new HTML file printed by the second command in a local browser. Under WSL, the Windows path is also printed. The files are written only into `phase7_gui/output/` using unique names; no historical result is overwritten. HTML works offline and requires neither a server nor an additional package. The builder computes a finite set of actual simulator recordings once; the browser replays them rather than implementing or training a new controller. Playback controls permit both controllers to advance together, single-step backwards/forwards, reset, pause, and scrub. The matched pair can be exported as JSON by the user.

## Supported scenarios and models
- Station sizes 1, 2, 3, and 6; approved capacities 11, 11, 16.5, and 33 kW.
- Explicit development scenarios: seeds 108 and 109 at nominal load (the same development seeds used for the Phase 6 dry run) and seed 42 at three times nominal demand (the historical stress demonstration setting). No user-supplied seed and no reserved days.
- Six historical baselines: Immediate, FCFS, EDF, LST, Price-Aware, Random. For 2/3/6 points, DQN C01 block 0 and Double DQN C01 block 0, chosen by fixed block index, not by inspecting held-out scores. Only baseline controllers are offered for 1 point because the matched Phase 6 C01 catalogue does not include this size.
- The six frozen model entries are copied from the approved Phase 6 lock. The builder verifies the lock digest, model manifest digest, exact checkpoint digest, matching config and evaluation seed, and restores the existing `FrozenPolicy` inference network. Its parameters must remain unchanged and frozen after every replay. No optimizer or replay-training buffer is created. The stable, separate random streams are identified in the code.
- The full builder generates 90 policy-days: three scenarios times (six baselines at one point plus eight policies at each of three shared sizes). An explicitly requested `--baselines-only` mode generates 72 baseline policy-days and visibly labels the limitation. Never silently substitute a missing model.

## What is displayed
The UI uses the same station, public policy interface and recording API as historical experiments. For each interval it shows occupants at the start, commands, feasible action IDs, tariff, departure deadlines, remaining battery demand, actual gain and interval-end events. Requested grid kW, instantaneous peak kW and average meter kW are displayed separately. The timeline shows past power values and the published 24-hour price sequence. Cumulative metrics at the right boundary include new arrivals and rejections; pending occupants are not classified as failed. Final figures include all-offer shortage and incomplete/rejected sessions. Zero denominators are N/A, not zero. Rejected offers and delivered energy use battery-side kWh, while grid tariff and actual grid draw use grid-side kWh. Comparison uses the same scenario and size, and station totals (not per-charger values).

This is a development demonstration, not an additional experiment on the final test data. Results must not replace or be pooled with Phase 6. A single block is illustrative rather than an estimate across training repeats.

## Files
- `phase7_gui/build_gui.py`: allowlisted scenario generation, baseline and frozen-policy inference, recorded-data verification and standalone rendering.
- `phase7_gui/catalogue.json`: six fixed checkpoint metadata entries from the approved Phase 6 lock.
- `phase7_gui/dashboard.html`: offline GUI template, not a generated report; do not open it before the builder inserts recordings.
- `phase7_gui/test_gui.py`: eight deterministic unit/data fixtures (invalid inputs, empty station, contention and rejection, early completion with continued occupancy, final-interval departure, reproducibility/action masks, missing lock, JSON embedding).
- `phase7_gui/check_replay.js`: optional Node-based DOM-harness test of the generated HTML's interactions and exported metric. It is not a project runtime dependency or real-browser visual test.
- `docs/PHASE7_GUI.md`: scope, reproduction and acceptance record.

## Verification and acceptance
In the independent workspace, 8/8 fixture tests passed on the uploaded original simulator/policy source; 72/72 baseline development policy-days (6,912 decisions) passed the original recorder checks and matched admission/rejection identity checks. UI JavaScript and interactions (step, play/pause, reset, switches, final totals and JSON export) passed a Node simulated-DOM harness. Full PyTorch mode was not executed in that workspace because PyTorch was unavailable there; the real project environment is required. Headless Chromium was unavailable, so actual browser rendering and visual acceptance remain pending. On the user's machine, run the two commands above, confirm all 90 policy-days and inspect desktop layout, controller switching, playback, chart, final service table and export. Only then mark Phase 7 complete. No dependencies were installed and no existing source or historical evidence files were modified by this delivery.

Sources: `HANDOVER.md` Phase 7; `docs/ENVIRONMENT_INTERFACE.md`; `docs/SIMULATION_DEMONSTRATION.md`; `docs/PHASE6_SUMMARY.md`; approved Phase 6 model metadata.
