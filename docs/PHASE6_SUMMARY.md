# Phase 6 · Final held-out evaluation

19 December 2026 — final execution complete; independent archive audit PASS; owner review pending.

The approved lock was 8306a5a7bbe2e9378ff540f3cd2dce9529218fb692128d52e8bbe2f84e220884. The frozen evaluator completed all 15,360 planned policy-days (256 unique reserved scenario IDs × three shared-grid sizes × 20 assigned policies/streams) in 613.4116 seconds. No training, model selection or tuning was performed on the held-out days. The 120 development policy-day parity runs passed before final access. No recorded capacity violation occurred.

Read the [final evaluation report](../results/demonstrations/phase6_final/phase6_report.html), [full method metrics](../results/demonstrations/phase6_final/phase6_metrics.csv), [paired contrasts](../results/demonstrations/phase6_final/phase6_paired_contrasts.csv) and [independent audit](../results/demonstrations/phase6_final/independent_audit.json).

## Primary result
Double DQN C01 minus Least Slack Time (LST), equal weighting across station sizes 2, 3 and 6, scenario days and five paired training blocks.

| Metric (per charger-day) | Difference | 95% paired interval |
|---|---:|---:|
| Return (CU) | -59.866 | [-76.777, -43.000] |
| Electricity bill (CU) | -11.390 | [-14.942, -7.931] |
| All-offer energy shortage (kWh) | +14.251 | [+10.182, +18.347] |
| Uncompleted offers (sessions) | +0.310 | [+0.197, +0.426] |

Lower electricity expenditure did not establish comparable service. The prespecified zero-extra-loss conditions on unserved offered energy and uncompleted offered sessions both fail. The simultaneous one-sided upper bounds are -7.762 CU, +18.629 kWh and +0.435 sessions per charger-day, respectively, for expenditure, energy shortage and missed sessions. The primary return deficit persists on unseen days.

DQN C01 also has lower bills and worse service relative to LST. Double DQN C01 averages 20.304 CU more return per charger-day than DQN C01, but the paired 95% interval [-0.088, 44.984] includes zero; a general algorithm-ranking claim is not supported. LST has the highest descriptive mean return among all tested controllers at each shared-grid size.

## Scope and interpretation
The final protocol is nominal only, with two, three and six charging points. It uses the 30 frozen confirmation C01 policies, six historical baselines (five deterministic and Random with five streams), and no fresh training. The original fixed C00 comparison remains unresolved; the incomplete single-charger DQN confirmation and historical shifted-demand and tabular results remain separate Phase 4/5 evidence. The zero-loss service gate is conservative and not the historical ±2 percentage-point sensitivity margin. The chosen question concerns synthetic arrivals and tariff, not a real-world deployment recommendation.

## Technical verification
The uploaded five-file final evidence archive retains the approved lock, execution start, raw episodes, original analysis, and completion. Independent recomputation matched every count and all 24 method/size summaries, all 12 paired confidence intervals (10,000 resamples; same day and block clusters), checked all daily energy/session/reward identities, matched exogenous input fingerprints and action ID ranges, and confirmed the source evaluator's byte hash against the lock. This is a daily ledger audit, not a fresh interval-by-interval simulation replay; source closure on the user's current machine was not independently re-read. The original five files must remain unchanged.

| Evidence | SHA-256 |
|---|---|
| Approved lock | `8306a5a7bbe2e9378ff540f3cd2dce9529218fb692128d52e8bbe2f84e220884` |
| Episodes ledger | `15e1c5cee91749e4c6d8cd7e4d49473d3fbec8953932c3c04a50b57f7fa0362a` |
| Original analysis | `3519ebc1aa70cfb18d8a7350459aa1ba6e234fbd1fa7da1ca10f2d962fa22b74` |
| Evaluator | `30726b1442ec96d5497c909f8b0843c1dac72b270254180c5e5bfa008a423e2e` |

The independent auditor uses NumPy or the already installed CPU PyTorch, without changing project code. Archived evaluator and audit scripts are in `phase6_tools/`, outside the historical source closure. Do not run final evaluation again merely to regenerate reports.

## Sources
HANDOVER.md; docs/TABULAR_STUDY.md; docs/DEEP_RESULTS.md; docs/PHASE5_SUMMARY.md; approved final lock and uploaded final ledger. All numeric conclusions refer to the final held-out ledger unless identified as earlier evidence.
