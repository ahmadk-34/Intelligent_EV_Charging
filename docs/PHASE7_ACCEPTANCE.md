# Phase 7 — acceptance verification

19 December 2026. This record supersedes the pending-run wording in PHASE7_GUI.md.

The owner successfully generated the full GUI in the tested Linux/WSL CPython 3.12.13 / CPU PyTorch 2.15.0 environment. All 90 development policy-days passed the original simulator recorder checks (8,640 decisions). Screenshots demonstrate initial rendering, the comparison controller panels, power and tariff graphics, and successful playback to 96/96 with the final measurements and service records. The owner exported the matched Double DQN C01 block 0 vs LST, 3 points, nominal seed 108 replay.

## Independent verification of the exported example

- Both exported 96-action traces were replayed independently through the original simulator; 19,076 scalar/output comparisons matched (integer/string exact; floating point tolerance 1e-12). LST independently chose all 96 matching actions.
- The frozen Double DQN checkpoint was recovered from the previously uploaded Phase 5 archive and SHA-256 verified against the approved Phase 6 lock. An independent NumPy float64 forward pass on the original public feature encoder produced the same masked greedy decision at all 96 intervals. At the 54 intervals with multiple legal actions, the minimum difference between the two best Q-values was 50.0713 CU, confirming the idle choice is not a numerical tie. A separate standard-library forward-pass verifier also matched all 96 decisions.
- The all-zero charging profile is a genuine behavior of the frozen illustrative checkpoint in this one development day: 96 idle actions, 54 opportunities for a non-idle action. No model, input scenario or metric was changed in response to the result.
- There were zero capacity violations for either controller. Total offered battery demand was 126.21480626418874 kWh across four vehicles. All entered and departed the station; none were rejected.

| Station-day metric | Double DQN | LST |
|---|---:|---:|
| Electricity bill (CU) | 0.00 | 85.20 |
| Return (CU) | -631.07 | -159.35 |
| Delivered (battery kWh) | 0.00 | 111.38 |
| All-offer shortage (battery kWh) | 126.21 | 14.83 |
| Completed sessions | 0 | 2 |
| Offered fulfillment (%) | 0.0 | 88.25 |

This is an illustrative development scenario, not Phase 6 held-out performance. The first frozen block is fixed by index, not selected using test scores.

## Reproducibility correction

The original JSON export serialized the 64-bit evaluation seed as a JavaScript numeric value; the browser rounded it from 8263685543340879165 to 8263685543340879000. This does not affect the Python policy or any action, meter, or summary (the browser only plays the recorded trace). The builder now serializes the evaluation seed as a decimal string so a regenerated GUI and its exports retain the exact seed. Nine deterministic GUI tests passed. The portable `verify_export.py` verifies either an old or corrected export, deriving exact checkpoint metadata from the approved lock. It never trains and never accesses reserved days. Prior generated files can remain intact.

Run from the project root:
```bash
python -P phase7_gui/test_gui.py
python -P phase7_gui/build_gui.py
```
Use the newest generated HTML. Optional independent check of the old export:
```bash
python -P phase7_gui/verify_export.py /path/to/phase7_development_replay.json
```

The UI/control logic passed the earlier simulated-DOM harness and actual owner browser playback/export. Different viewport widths, every controller switch and every browser were not manually inspected. The full 90-day generation verifies all recordings, but the independent full transition and Q-value audit covers the exported matched example only. Phase 7's functional demonstration and visual review are complete; use the corrected builder for reproducibility. Phase 8 remains report, presentation and reviewed submission packaging.

Sources: uploaded Phase 7 screenshots, exported `phase7_development_replay.json`, original model archive, approved Phase 6 lock, PHASE7_GUI.md and HANDOVER.md.
