# Phase 5 · Scientific and technical checkpoint

17 December 2026 · Step 5.8 complete for review. Owner approval and
Safari visual inspection pending. Phase 6 has not started.

Read the [scientific results](DEEP_RESULTS.md) for selection, failure
trajectories, individual block returns, all six baseline comparisons,
uncertainty, load shifts, timing, contention and offline certificates.
Open `results/demonstrations/deep_amended/report.html` locally.
The fixed C00 comparison is unresolved. Neither selected setting
established cheaper charging at comparable service.

## What was preserved

[Representation, network and replay](DEEP_RL_FOUNDATIONS.md),
[optional environment](PYTORCH_ENVIRONMENT.md),
[backend equivalence](BACKEND_EQUIVALENCE.md),
[masked control](DEEP_CONTROL.md), [training](DEEP_TRAINING.md)
and [development diagnosis](DEEP_DIAGNOSTICS.md) precede the
[locked study](DEEP_RL_STUDY.md). The [stop](DEEP_STUDY_STOP.md),
[one forensic replay](DEEP_STABILITY.md) and [proposed amendment](DEEP_RL_AMENDMENT.md)
are historical snapshots. The [owner approval](DEEP_AMENDMENT_APPROVAL.md)
records the prospective continuation conditions after the first failure.

No production update, simulator, reward, baseline, historical policy or
dependency changed in the continuation. The old balanced tree retained
its canonical digest before and after execution. The original source
closure, 119 successful manifests and 476 referenced artifacts, the
original failure and the three forensic files were checked. A separate
sorted path and SHA-256 inventory of unchanged source, experiments, tests,
configs, environments, local references and earlier demonstrations
matched its prior value
`61c110f80ee4409816cd7984c4f2db1a6b02f3a3fc12185d61afcb8686c05d37`.
That inventory excludes the balanced, stability and continuation code and
outputs, which have separate provenance checks. Local digests establish
consistency with the recorded values. They are not external signatures.

### SHA-256 register

| Artifact | Digest |
| --- | --- |
| Original protocol | `aa1ac96cb449b08d0a8804ca22bed9af03d5600b2cd11fca93a06947957609ac` |
| Original study tree | `5b428fc4c6316e1c44246d96605085991ee0e35e0a5672c4a31038b4eda56aa6` |
| Approved amendment | `fdeed68bdffda4b799178bd27f5277bdcbb33e436535873c3a820b87664a358a` |
| Continuation | `3507b5c0ea94ad19713f4d2c8c146d9cbe2285c3e46d33be1243e8f33afdb434` |
| Selection | `323a8a6744e8d92b6e8059fd2b01cd8812bbfe5c72dc437f7f6cde3459cb3b0a` |
| Confirmation assignments | `58fcd2fd3d2ee82b2c03a7e2f48fe466296fbf6150d1b7c8eb4431a2c0d05587` |
| Confirmation outcomes | `faa8b9c5b7fad7759693d8e5ef2188cb5f5cb898dd89d8f2f673692bac3f49ce` |
| Analysis JSON | `edadadee5bb9fbaa7eaf482703a3a3612355bad4c69f1d2a0111ccda273594b3` |
| Report HTML | `962d3c9740d34d1372c0b80bb50d7dc809c56ef4b9a6c9b5e459e3d6d0caffb2` |

## Execution and limits

The serial study used CPython 3.12.13 and PyTorch 2.15.0, CPU float64
on macOS arm64 with one training worker. Retained timing includes
synchronous diagnostics. No new installations. The optional environment
continues to warn about absent NumPy. These paths use native tensors.

| Stage | Statistical attempts | Complete | Stopped | Actual training days |
| --- | ---: | ---: | ---: | ---: |
| Screen | 112 | 112 | 0 | 21,504 |
| Finalist | 36 | 34 | 2 | 18,327 |
| Confirmation | 80 | 71 | 9 | 60,369 |
| Total | 228 | 217 | 11 | 100,200 |

Statistical caps were 228 starts and 101,376 days. One already completed
forensic run adds 418 days and one physical start, giving **229 starts
and 100,618 days** under the approved physical ceiling of 101,700 days.
No rerun or replacement occurred. Its 23.803 s and 17,219,096 bytes
are included below. The new 108 fits account for 74,694 training days
and 1,791,780 optimizer updates. The 2,374,251 statistical updates
in retained full daily records omit the original failed prefix, whose
forensic reconstruction logged 10,025 updates. The original failure
lacks the full trajectory. Original totals must not silently substitute
the reconstructed trace.

* Original clock logs total 1,221.57 s. The prior charge reserves another
  600 s for the investigation including the forensic replay and 120 s
  for continuation preflight. Twelve closed sessions add 8,901.68 s
  for execution, scoring, verification, reporting, inspection and tests.
  The recorded charge is 10,843.25 s. Allow another 120 s conservatively
  for interpreter startups, auxiliary checks and documentation rendering,
  giving 10,963.25 s (3 h 02 min 43 s) against 25,200 s. This allowance
  is an estimate. The meter excludes human review and writing time.
* The three evidence roots total **1,483,604,457 bytes** at this
  checkpoint against 5,000,000,000. Original 147,716,482 bytes, forensic
  17,219,096 and amended 1,318,668,879, including 1,005,685,717 bytes
  of compressed traces. HTML is 3,232,068 bytes. Rechecking adds small
  clock records. These are file lengths, excluding filesystem overhead.
* Highest observed amended training process RSS was 344,162,304 bytes,
  analysis 754,073,600 bytes against 4 GiB. These process high-water
  marks do not measure system or aggregate browser memory. Elapsed
  guards run through the fit loop, including scoring, with a hard timer,
  byte scans at fit boundaries and roughly 10 seconds during work.
  Storage and RSS checks are sampled. There was no study resource stop.

## Audit findings

* The original first eight finalist slots were excluded from dispatch.
  All six finalist pairs faced the same complete-evidence gate. Only
  Double C06 failed. The selection lock precedes the assignment lock
  and all new confirmation inputs. Ordered seed ranges were checked
  against the earlier ledger. All training prefixes matched their
  assignments. Input hashes match across methods at each size and load.
  The five confirmation blocks are independent across repetitions,
  deliberately paired across methods and sizes. No Phase 6 input was
  generated, read or scored.
* Before continuation the compressed observer and the unobserved
  learners matched development actions, metrics, updates and internal
  identities. Lossless gzip was checked against raw journal bytes,
  also with the 17,218,652-byte forensic stream. The journal uses a
  rolling SHA-256, flush and fsync after each event. All 108 new streams
  decompressed with correct byte digest, chain and day/update order.
  Each new stop matched the first violating day and its failure marker.
  Partial records cannot be promoted. No interruption recovery was
  necessary. Frozen weights cannot resume optimizer or replay state.
* Daily checks reconcile admissions, grid balance, battery gain, unmet
  demand, conversion loss, reward and capacity. There were no recorded
  violations. The original successful fits and new completed days
  were checked against the stored metrics. The original failed prefix
  is limited to the original evidence and forensic checks. Full frozen
  panels were compared at save time against independent reloads.
  The analysis restored 238 original successful checkpoint files and
  206 new ones, replaying the first day of each retained scoring panel
  and the final recorded training commands for each available history.
  All 217 complete final model hashes differ from initialization.
* 20,000 retained frozen day records include midpoint data from ten
  failed new fits. The original failed assignment has no retained
  scored panel. Only 19,392 records belong to complete fits. The
  5,120 baseline episodes are separate. Reload checks add no samples.
  Identity, conservation, solver bounds and paired fixtures passed.
* A separate Python calculation reconstructed raw ranking scores,
  3,400 metric point estimates and 287 complete directional contrasts.
  It confirmed withholding of 161 incomplete contrasts and the primary.
  Direct scalar resampling matched the tensor implementation for both
  complete nominal C00 pairs and 84 selected-versus-LST intervals
  across loads (return, bill, admitted energy and completion).
* Both suites discovered 571 tests. Core passed 499 with 72 optional
  skips. The isolated environment passed 571. Zero failures or errors.
  In development, a synthetic test counted two action occurrences
  instead of four across two blocks. A separate clock check initially
  assumed the default warm-up for every fit. Correct counting and the
  assigned per-fit warm-up resolved both checks without any experiment
  changes.
* The published HTML matched the embedded analysis and its hash.
  Local Chrome checks at 1440 and 500 CSS pixels and a 390-pixel frame
  exercised all 48 method/size/load combinations, 25 metrics, the 11
  selectors, incomplete inference, the day-418 failure, candidate and
  training curves, SVG rendering and page width. Desktop screenshot
  inspected. The initial scanner flagged the explanatory word
  “undefined” in prose. The rerun checked data fields for invalid
  values. Safari acceptance is outstanding.

## Recheck from the repository root

The ignored evidence must be present. A source-only clone does not
contain the raw records. The verification entry points below do not
start fits. The amended routines append resource-accounting records.
Keep the original environments and recorded source versions.

```sh
export PYTHONPATH=src
.venv/bin/python -B -m unittest discover -s tests -v
.venv-torch/bin/python -B -m unittest discover -s tests -v
.venv-torch/bin/python -B -m experiments.verify_stability
.venv-torch/bin/python -B -m experiments.verify_phase5
shasum -a 256 results/demonstrations/deep_amended/report.html
open -a Safari results/demonstrations/deep_amended/report.html
```

To reconstruct summary statistics, replay the audit samples and check
rendering against the existing locks, the publication commands were
`PYTHONPATH=src .venv-torch/bin/python -B -m experiments.amended_analysis`
and `PYTHONPATH=src .venv-torch/bin/python -B -m experiments.amended_report`.
They verify existing publications and refuse changed content.
The historical dispatcher was `experiments.amended_run`. No further
dispatch or forensic reproduction is authorized.

## Continuation component guide

* `experiments/amended_evidence.py` sets OUT, the separate evidence
  root, and pins approval, original tree and prior charges. fingerprint
  hashes canonical data, locked verifies a sidecar, seal publishes once,
  legacy checks original evidence and usage totals the three roots.
  Meter maintains elapsed, bytes and RSS checks. session locks a writer,
  sets a timer and closes the clock. Compressed.emit persists each event
  and its exit closes gzip. inspect_trace checks the decompressed record.
* `experiments/amended_run.py` maps algorithms to existing observation
  wrappers. dispatch selects unstarted slots. eligibility rejects
  incomplete pairs and applies the original advance rule. checkpoint
  saves and compares detached scoring. fit records a single trajectory.
  verified reconciles each manifest. execute enforces counters and
  matching. baseline_panels scores public reference policies. main
  binds selection and confirmation in the required order.
* `experiments/amended_analysis.py` uses title for labels, forensic for
  daily instability curves, replay_sample for rechecks and collect to
  reconcile assignments. cell_stats keeps block IDs and withholds
  incomplete inference. analyze shares resampled weights within load,
  forms paired metrics and bounds and guards primary completeness.
* `experiments/amended_report.py` renders and seals the standalone page.
  `experiments/amended_report.js` fills the comparison, transfer, search,
  runtime, failure and trajectory views. Labels and differences use
  displayed units. Missing panels are never filled in.
* `experiments/verify_phase5.py` reads raw records, checks numerical
  agreement, recomputes ratios, selection and ordered quantiles,
  verifies paired comparisons and conducts independent scalar resampling.
  `tests/test_amended.py` covers dispatch, universal exclusions,
  incomplete panels, compression and observer neutrality.
  `tests/test_amended_analysis.py` covers missing blocks, survivor-only
  data and safe offline embedding.
* The three new documents are the approval, this checkpoint and the
  results. README, the decision log and project plan link the historical
  pause to the amended outcome. All newly generated study files are
  confined to `results/demonstrations/deep_amended/` inside the project.
