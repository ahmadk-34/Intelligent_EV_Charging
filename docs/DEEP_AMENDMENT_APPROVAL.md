# Balanced study · Approved post-observation amendment 1

Approved by the project owner on 17 December 2026 before any continuation.
This binds the [original protocol](DEEP_RL_STUDY.md), SHA-256
`aa1ac96cb449b08d0a8804ca22bed9af03d5600b2cd11fca93a06947957609ac`,
and [reviewed proposal](DEEP_RL_AMENDMENT.md), SHA-256
`fdf986c7d846c4b84a3d115a9e1815e040c5ffc93874c7dce02f3bf2306951aa`.
The following approval conditions supersede any conflicting draft text.
[Original stop](DEEP_STUDY_STOP.md) and [forensics](DEEP_STABILITY.md)
remain separate. The original training implementations are frozen.

1. The approval followed the observed Double DQN C06 failure. Exclude
   that pair permanently from recommendation. Execute the 28 unstarted
   jobs in their original order, including four C06 stability observations.
   No substitution, tuning or retry of any failed seed. Reuse the seven
   verified successes. Count the original failure once.
2. For every fit use the same strict daily greater-than 100000 guards
   on raw absolute Q, absolute TD error and global gradient norm. Stop
   that fit on a breach. Preserve a failure record and partial trajectory.
   Disqualify any affected finalist pair across sizes. Continue other
   assignments after isolated numerical failures. Halt globally for
   systemic defects, physical violations, leakage, resource exhaustion,
   provenance errors or ambiguous failures. No automatic restart of
   incomplete fits.
3. Require three valid successes per finalist size (2 and 3), verified
   restoration, full validation panels, finite measurements, zero
   violations and positive aggregate battery delivery per size. Use the
   original final per-point reward score, pooled admitted fulfillment
   tie-break, then ascending ID. No partial scores enter ranking. Halt
   if either algorithm lacks an eligible finalist. Publish the selection
   and configuration hashes before generating confirmation inputs.
4. Authorize confirmation and comparative evaluation after selection.
   Retain five blocks, separate models for 1/2/3/6, unchanged nominal
   training and frozen panels, both C00 anchors, deduplicated selected
   settings and all six online baselines. Apply the same local failure
   rule in confirmation. No retuning. Report the planned denominator,
   full-fit successes and failures by cell. Keep failed prefixes out of
   full-budget summaries. Describe available successes separately with
   their block IDs. Withhold any incomplete planned paired comparison,
   including the primary contrast if any required block is missing.
   Use the preregistered 10000 crossed draws on complete contrasts only.
   No imputation or independent count for reused deterministic policies.
5. This change conditions selection on observed stability. Survivor
   means may be optimistic. Unequal candidate counts, shared training
   blocks, adaptive selection, synthetic arrivals and repeated comparisons
   limit inference. No causal claim about batch size follows. Retain
   the historical service rule and defer any final margin calibration.
6. Count at most 228 statistical starts and 101376 training days. The
   single prior 418-day forensic reconstruction counts separately, with
   its actual cost and bytes included. Maximum 229 physical starts and
   101700 days on the larger path. No further reproduction. Retain a
   conservative prior time debit of 1821.57 seconds including that cost,
   plus preflight and subsequent sessions. Aggregate original, forensic
   and continuation evidence under 5 GB, seven hours and 4 GiB RSS.
   Use one CPU worker, original seeds and lossless compressed diagnostic
   records. Verify hashes, ordered blocks, absence of leakage, failure
   handling and observer neutrality before continuation. The reserved
   256 Phase 6 scenarios remain sealed.
