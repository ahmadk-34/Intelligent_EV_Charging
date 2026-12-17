# Deep control under shared grid limits · Balanced study

17 December 2026 · Steps 5.7B and 5.8 · Internal confirmation, pending review

**The fixed algorithm comparison is unresolved.** Two-charger C00 failures
break the required paired panel. The selected settings each used C01.
Under nominal shared capacity they delivered less energy and earned worse
return than Least Slack Time (LST). None of the comparisons supported
cheaper charging at comparable service under the historical rule.

See the [checkpoint and reproducibility record](PHASE5_SUMMARY.md),
[original protocol](DEEP_RL_STUDY.md), [post-observation approval](DEEP_AMENDMENT_APPROVAL.md)
and [initial stop](DEEP_STUDY_STOP.md). Open the self-contained local file
`results/demonstrations/deep_amended/report.html` for all 25 measures,
individual training curves, block lists, worst days, method intervals,
paired differences, transfer results and first-day profiles. The local
evidence is intentionally ignored by Git.

## Questions and estimands

Does decoupling online action choice and frozen evaluation improve return
at fixed C00? Could tuning or more training help? Can learned schedules
lower the bill and maintain service when demand and station size change?
Double DQN might reduce maximization bias, yet noisy approximation,
target lag, sparse shortages and off-policy bootstrapping could overwhelm
that effect. The shared nominal primary estimand was the equal mean of
Double C00 minus DQN C00 daily returns **per charger** at 2, 3 and 6.
No survivor-only aggregate or substitute C01 primary has been calculated.

Each day contains 96 quarter hours. With grid kWh g, admitted unmet
battery kWh U, and price c in CU per grid kWh, the station earns
G = −Σ(c g) − 5U. Efficiency is 0.95 and γ = 1. With fixed admitted
demand D, G = −5D + Σ(4.75 − c)g. Prices peak at 1.20. Serving
additional energy can therefore outweigh the bill increase. Rejected
vehicles affect offered service but incur no reward penalty. Matching
uses the same offers, prices and constraints within a station and load.
Admission holds a slot through departure. All policies observe only
public information. Each size has separate weights.

### Selection before independent confirmation

The [screen ledger](DEEP_STUDY_STOP.md) preserves all 14 candidates per
algorithm. Screening used 2 blocks × 2 sizes × 192 days and 16 validation
days per checkpoint. The six finalists received three new blocks at each
of two and three chargers, 512 days per fit and 32 validation days. Score
is the arithmetic mean final return per charger per day, equal weight to
sizes and blocks. SD is across the three size-averaged blocks. Pooled
admitted fulfillment and then lower ID resolve exact ties. Require every
assigned result, finite accounting, no violations, checkpoint restoration
and positive aggregate delivered energy at each size. An isolated breach of
absolute Q, absolute TD error or gradient norm strictly above 100,000
ends the fit on that day and disqualifies that finalist pair across sizes.

| Agent | Setting | Complete | Score | SD | Energy % | Status |
| --- | --- | --- | --- | --- | --- | --- |
| DQN | C01 | 6/6 | -160.939 | 9.308 | 64.59 | Selected |
| DQN | C08 | 6/6 | -199.177 | 55.377 | 55.31 | Eligible |
| DQN | C05 | 6/6 | -224.540 | 37.457 | 48.02 | Eligible |
| Double | C01 | 6/6 | -158.318 | 6.889 | 65.19 | Selected |
| Double | C00 | 6/6 | -193.963 | 5.436 | 55.34 | Eligible |
| Double | C06 | 4/6 | — | — | — | Disqualified |

The owner approved the amendment **after** the first C06 failure.
All four unstarted C06 repetitions ran for stability evidence. The new
two-charger failure and three successful three-charger repetitions leave
C06 ineligible. No replacement or retry. Survivor selection can favor
apparently stable settings and leaves unequal candidate counts. The
independent confirmation estimates are conditional on that selection.

Both locks chose a smaller Adam step (0.0003 versus 0.001). C00 and
C01 otherwise use two 128-unit ReLU layers, Huber threshold 1, batch 16,
512 replay slots, 32 warm-up decisions, an update every 4 decisions, a
target copy every 8 updates and linear ε from 0.8 to 0.1 over 192 decisions.
Five disjoint 768-day training blocks used master 5707, runs 200–204.
Initializations match within size, architecture and block. Frozen greedy
policies used 64 nominal days halfway and at the end, then 32 distinct
days at each shifted load at the end. No checkpoints were selected by
confirmation performance. Fixed baselines ran once per day and Random
used five separate streams. No additional evidence was counted for reuse.

## Numerical failures

Screening completed 112/112. Finalists completed 34/36. Confirmation
completed 71/80. Each cell below counts failures among five assignments.
The final column uses 20 assigned fits per setting.

| Setting | 1 | 2 | 3 | 6 | Failure % |
| --- | --- | --- | --- | --- | --- |
| DQN C00 | 2 | 2 | 0 | 0 | 20 |
| Double C00 | 2 | 2 | 0 | 0 | 20 |
| DQN C01 | 1 | 0 | 0 | 0 | 5 |
| Double C01 | 0 | 0 | 0 | 0 | 0 |

Job suffixes are zero-based training blocks. First is the earliest
violating update. End is the last update on that day. Values are absolute
daily maxima. The first row uses the single forensic trace to supply
update indices and preserves the original failure as one statistical event.

| Assignment | Seed | Day | First | End | Q | TD | Norm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| finalist-double_dqn-C06-2-1 | 61629 | 418 | 10017 | 10025 | 100282.44 | 61876.65 | 3210.80 |
| finalist-double_dqn-C06-2-2 | 62224 | 501 | 12006 | 12017 | 101501.13 | 67125.63 | 3229.03 |
| confirm-dqn-C01-1-1 | 64391 | 746 | 17876 | 17897 | 77983.19 | 100457.61 | 2668.64 |
| confirm-dqn-C00-1-2 | 64991 | 450 | 10777 | 10793 | 96684.90 | 100667.61 | 3846.58 |
| confirm-double_dqn-C00-1-2 | 64977 | 436 | 10437 | 10457 | 96463.44 | 102336.81 | 3968.41 |
| confirm-dqn-C00-1-3 | 66157 | 720 | 17269 | 17273 | 100537.82 | 71627.82 | 5500.79 |
| confirm-double_dqn-C00-1-3 | 66162 | 725 | 17388 | 17393 | 97251.24 | 100625.92 | 5455.49 |
| confirm-dqn-C00-2-0 | 63486 | 737 | 17672 | 17681 | 101884.96 | 90817.88 | 4188.50 |
| confirm-double_dqn-C00-2-0 | 63431 | 682 | 16340 | 16361 | 67612.16 | 100039.42 | 3808.02 |
| confirm-double_dqn-C00-2-2 | 65263 | 722 | 17300 | 17321 | 100990.37 | 81414.19 | 3796.56 |
| confirm-dqn-C00-2-4 | 66956 | 623 | 14922 | 14945 | 69308.91 | 109481.87 | 2818.22 |

The [forensic trajectory](DEEP_STABILITY.md) matched the original
midpoint bytes and daily extrema. Feasible positive idle predictions
crossed the limit at updates 10017, 10021 and 10024. The peak of
+100282.44 at 10021 paired with a +100229.45 target and a TD error
of only −52.99. A small residual can coincide with a very inaccurate
prediction. The true feasible two-charger return is in [−16800, 0].
For this generator at most 24 sessions per point can each request at
most 70 kWh. Unavailable actions lack this return interpretation.

| Day | Feasible max Q | Infeasible max Q | Online L2 | Mean absolute TD |
| --- | --- | --- | --- | --- |
| 1 | 0.84 | 0.86 | 22.94 | 9.31 |
| 96 | 110.60 | 174.10 | 32.63 | 9.08 |
| 192 | 1959.12 | 2300.17 | 44.17 | 103.44 |
| 256 | 6325.00 | 6936.18 | 60.92 | 398.97 |
| 320 | 20925.92 | 15851.84 | 84.38 | 660.25 |
| 384 | 67635.48 | 27584.45 | 108.09 | 3528.47 |
| 418 | 100282.44 | 51871.09 | 120.49 | 3276.94 |

The forensic buffer sampled 1,106 of 1,108 shortage insertions
at least once. Even a saturated Huber derivative multiplies the network
Jacobian. Repeated bootstrapping can propagate inflated values despite
exposure to shortages. The observations cannot isolate a cause or a
batch-size effect. Several successful fits also reached large magnitudes.
The guard is a stop rule, never a certificate of value accuracy.

## Paired uncertainty and learning

Bootstrap draws resample five training blocks and the load's day indices
independently with replacement, blocks first. The same 10,000 draws
apply to both sides and matched sizes. Python Random(570709) runs in
nominal, low, high order. Endpoints use sorted ranks 250 and 9750.
Ratios divide resampled totals. An undefined draw withholds the interval.
Of 448 directional comparisons including reverse directions, 287 were
complete and 161 withheld. These are dependent descriptions. Five
training blocks, adaptive tuning, repeated days and multiple contrasts
preclude a general superiority claim.

Nominal paired daily **station** differences in CU, first method minus
second, with descriptive 95% intervals. A dash means incomplete.
The last column scales the fixed contrast to the primary unit.
The one-charger control never enters the primary.

| Points | Double − DQN C00 | Double − DQN C01 | DQN C01 − C00 | Double C01 − C00 | C00 Δ per point |
| --- | --- | --- | --- | --- | --- |
| 1 | — | — | — | — | — |
| 2 | — | 117.09 [23.15, 262.46] | — | — | — |
| 3 | 13.36 [-44.18, 70.79] | 3.37 [-50.56, 70.17] | -20.03 [-191.16, 104.40] | -30.01 [-145.57, 84.31] | 4.45 [-14.73, 23.60] |
| 6 | 121.81 [-18.68, 246.89] | 9.28 [-75.20, 82.25] | 246.45 [143.41, 343.64] | 133.92 [62.11, 211.92] | 20.30 [-3.11, 41.15] |

The complete three- and six-point anchor intervals include zero.
The selected two-point Double advantage is secondary and sensitive to
DQN block 4 (−690.09 CU/day). Both agents improved on their anchors
at six points. At three points the selected means are worse and
intervals span zero. There is no consistent gain from longer training.

Final minus midpoint nominal return, CU per station-day

| Points | DQN C00 | Double C00 | DQN C01 | Double C01 |
| --- | --- | --- | --- | --- |
| 1 | — | — | — | 9.57 [-4.10, 24.50] |
| 2 | — | — | -80.07 [-190.41, -14.20] | 1.54 [-25.06, 36.21] |
| 3 | -35.63 [-76.13, 4.04] | -47.48 [-137.70, 39.31] | -112.02 [-352.98, 74.74] | -75.98 [-280.13, 121.09] |
| 6 | -127.52 [-225.87, 34.50] | -64.98 [-208.03, 79.76] | -34.74 [-137.08, 57.53] | -33.75 [-93.89, 24.72] |

Selected nominal return by independent training block. Day SD
uses the 64 daily means across available blocks. Worst ID minimizes
that daily mean. A dagger identifies conditional survivor summaries.
Missing fits have no final measurement.

| Points | Agent | 0 | 1 | 2 | 3 | 4 | Day SD | Block SD | Worst ID |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DQN C01 † | -86.19 | — | -103.01 | -79.91 | -79.91 | 82.43 | 10.91 | 70351 |
| 1 | Double C01 | -87.80 | -83.00 | -92.94 | -88.74 | -79.91 | 81.74 | 5.09 | 70351 |
| 2 | DQN C01 | -396.69 | -326.08 | -376.95 | -297.74 | -690.09 | 217.25 | 157.39 | 70311 |
| 2 | Double C01 | -286.05 | -315.91 | -336.74 | -269.30 | -294.12 | 182.83 | 26.33 | 70311 |
| 3 | DQN C01 | -1007.15 | -443.44 | -654.53 | -526.71 | -525.24 | 252.84 | 223.20 | 70345 |
| 3 | Double C01 | -881.75 | -453.82 | -724.83 | -514.10 | -565.71 | 252.28 | 173.89 | 70345 |
| 6 | DQN C01 | -1106.52 | -1200.32 | -1071.17 | -1176.77 | -1290.68 | 373.80 | 85.62 | 70358 |
| 6 | Double C01 | -1153.70 | -1140.25 | -1208.64 | -1098.72 | -1197.75 | 368.04 | 44.65 | 70358 |

## Nominal performance

Daily station means. G and bill in CU. F is admitted demand fulfilled,
C is admitted sessions completed. Offered denominators include rejected
requests and vehicles. Rates pool totals, in percent. † denotes available
successes only. Block numbers start at zero. Each deterministic policy is
represented once. The HTML also displays day means over defined rates.
Across all load, method and nominal midpoint rows there were 517 undefined
observations per service ratio and for opportunity use. These include
repeated days. No complete method interval had an undefined draw.

| Points | Method | Blocks | G | Bill | Unmet kWh | F % | C % | Offered F % | Offered C % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DQN C00 † | 0,1,4 | -147.69 | 18.68 | 25.80 | 50.33 | 46.55 | 31.09 | 30.21 |
| 1 | Double C00 † | 0,1,4 | -147.78 | 18.55 | 25.85 | 50.25 | 46.55 | 31.04 | 30.21 |
| 1 | DQN C01 † | 0,2,3,4 | -87.26 | 30.75 | 11.30 | 78.24 | 67.57 | 48.33 | 43.86 |
| 1 | Double C01 | 0,1,2,3,4 | -86.48 | 30.86 | 11.12 | 78.59 | 67.39 | 48.55 | 43.74 |
| 1 | Immediate | 0 | -79.91 | 32.62 | 9.46 | 81.79 | 67.57 | 50.52 | 43.86 |
| 1 | FCFS | 0 | -79.91 | 32.62 | 9.46 | 81.79 | 67.57 | 50.52 | 43.86 |
| 1 | EDF | 0 | -79.91 | 32.62 | 9.46 | 81.79 | 67.57 | 50.52 | 43.86 |
| 1 | LST | 0 | -79.91 | 32.62 | 9.46 | 81.79 | 67.57 | 50.52 | 43.86 |
| 1 | Price-Aware | 0 | -76.60 | 29.30 | 9.46 | 81.79 | 65.77 | 50.52 | 42.69 |
| 1 | Random | 0,1,2,3,4 | -129.91 | 23.27 | 21.33 | 58.94 | 30.45 | 36.41 | 19.77 |
| 2 | DQN C00 † | 1,2,3 | -426.70 | 49.05 | 75.53 | 45.54 | 24.57 | 35.46 | 18.91 |
| 2 | Double C00 † | 1,3,4 | -473.29 | 41.37 | 86.38 | 37.72 | 16.79 | 29.37 | 12.92 |
| 2 | DQN C01 | 0,1,2,3,4 | -417.51 | 50.43 | 73.42 | 47.07 | 32.70 | 36.65 | 25.17 |
| 2 | Double C01 | 0,1,2,3,4 | -300.42 | 68.08 | 46.47 | 66.50 | 49.20 | 51.78 | 37.87 |
| 2 | Immediate | 0 | -257.01 | 77.64 | 35.87 | 74.14 | 43.43 | 57.72 | 33.43 |
| 2 | FCFS | 0 | -259.33 | 77.10 | 36.45 | 73.72 | 57.30 | 57.40 | 44.10 |
| 2 | EDF | 0 | -244.66 | 79.44 | 33.04 | 76.18 | 52.55 | 59.31 | 40.45 |
| 2 | LST | 0 | -243.90 | 79.59 | 32.86 | 76.31 | 44.89 | 59.42 | 34.55 |
| 2 | Price-Aware | 0 | -249.82 | 71.98 | 35.57 | 74.36 | 40.51 | 57.90 | 31.18 |
| 2 | Random | 0,1,2,3,4 | -396.14 | 52.00 | 68.83 | 50.38 | 19.93 | 39.22 | 15.34 |
| 3 | DQN C00 | 0,1,2,3,4 | -611.39 | 89.84 | 104.31 | 53.76 | 34.79 | 43.59 | 28.14 |
| 3 | Double C00 | 0,1,2,3,4 | -598.03 | 87.11 | 102.18 | 54.70 | 35.32 | 44.35 | 28.57 |
| 3 | DQN C01 | 0,1,2,3,4 | -631.42 | 82.43 | 109.80 | 51.32 | 33.22 | 41.61 | 26.87 |
| 3 | Double C01 | 0,1,2,3,4 | -628.04 | 84.54 | 108.70 | 51.81 | 34.18 | 42.01 | 27.65 |
| 3 | Immediate | 0 | -408.80 | 128.32 | 56.10 | 75.13 | 47.48 | 60.92 | 38.41 |
| 3 | FCFS | 0 | -407.71 | 128.14 | 55.91 | 75.21 | 56.02 | 60.98 | 45.31 |
| 3 | EDF | 0 | -376.79 | 132.44 | 48.87 | 78.33 | 54.27 | 63.52 | 43.89 |
| 3 | LST | 0 | -370.33 | 133.90 | 47.29 | 79.04 | 46.39 | 64.08 | 37.52 |
| 3 | Price-Aware | 0 | -384.60 | 122.13 | 52.49 | 76.73 | 36.32 | 62.21 | 29.38 |
| 3 | Random | 0,1,2,3,4 | -630.82 | 87.53 | 108.66 | 51.83 | 19.65 | 42.02 | 15.89 |
| 6 | DQN C00 | 0,1,2,3,4 | -1415.54 | 189.26 | 245.26 | 50.00 | 27.52 | 43.33 | 23.92 |
| 6 | Double C00 | 0,1,2,3,4 | -1293.73 | 207.21 | 217.30 | 55.70 | 30.93 | 48.27 | 26.88 |
| 6 | DQN C01 | 0,1,2,3,4 | -1169.09 | 229.39 | 187.94 | 61.69 | 35.58 | 53.46 | 30.92 |
| 6 | Double C01 | 0,1,2,3,4 | -1159.81 | 229.49 | 186.06 | 62.07 | 36.32 | 53.79 | 31.57 |
| 6 | Immediate | 0 | -830.94 | 290.67 | 108.05 | 77.97 | 51.01 | 67.57 | 44.34 |
| 6 | FCFS | 0 | -837.46 | 289.08 | 109.67 | 77.64 | 59.80 | 67.29 | 51.98 |
| 6 | EDF | 0 | -778.95 | 297.68 | 96.25 | 80.38 | 61.82 | 69.66 | 53.73 |
| 6 | LST | 0 | -757.11 | 301.40 | 91.14 | 81.42 | 59.09 | 70.56 | 51.36 |
| 6 | Price-Aware | 0 | -764.62 | 274.19 | 98.09 | 80.00 | 48.69 | 69.34 | 42.32 |
| 6 | Random | 0,1,2,3,4 | -1297.07 | 206.68 | 218.08 | 55.54 | 25.52 | 48.14 | 22.18 |

### Service and cost together

Selected agent minus baseline. G and bill in CU/day, admitted F and C in
percentage points. Historical sensitivity requires both service intervals
inside ±2 points and the entire bill interval below zero. No complete
contrast passed. Deficit means at least one service interval is entirely
below −2 points. An unresolved result does not establish equivalence.
The report includes every load, comparator, offered ratio and interval.

#### 1 charging point

| Agent | Reference | Δ G | Δ bill | Δ F | Δ C | Service |
| --- | --- | --- | --- | --- | --- | --- |
| DQN C01 | Immediate | — | — | — | — | Incomplete |
| DQN C01 | FCFS | — | — | — | — | Incomplete |
| DQN C01 | EDF | — | — | — | — | Incomplete |
| DQN C01 | LST | — | — | — | — | Incomplete |
| DQN C01 | Price-Aware | — | — | — | — | Incomplete |
| DQN C01 | Random | — | — | — | — | Incomplete |
| Double C01 | Immediate | -6.56 [-12.04, -2.23] | -1.75 [-3.19, -0.61] | -3.20 [-5.73, -1.12] | -0.18 [-1.03, 0.00] | Unresolved |
| Double C01 | FCFS | -6.56 [-12.04, -2.23] | -1.75 [-3.19, -0.61] | -3.20 [-5.73, -1.12] | -0.18 [-1.03, 0.00] | Unresolved |
| Double C01 | EDF | -6.56 [-12.04, -2.23] | -1.75 [-3.19, -0.61] | -3.20 [-5.73, -1.12] | -0.18 [-1.03, 0.00] | Unresolved |
| Double C01 | LST | -6.56 [-12.04, -2.23] | -1.75 [-3.19, -0.61] | -3.20 [-5.73, -1.12] | -0.18 [-1.03, 0.00] | Unresolved |
| Double C01 | Price-Aware | -9.88 [-15.57, -5.31] | 1.56 [-0.57, 3.61] | -3.20 [-5.73, -1.12] | 1.62 [-0.37, 4.59] | Unresolved |
| Double C01 | Random | 43.43 [32.75, 54.66] | 7.59 [5.25, 10.05] | 19.64 [15.59, 23.56] | 36.94 [28.32, 45.66] | Higher on at least one measure |

#### 2 charging points

| Agent | Reference | Δ G | Δ bill | Δ F | Δ C | Service |
| --- | --- | --- | --- | --- | --- | --- |
| DQN C01 | Immediate | -160.50 [-303.68, -65.54] | -27.21 [-53.30, -10.31] | -27.07 [-51.22, -11.11] | -10.73 [-27.90, 2.19] | Deficit |
| DQN C01 | FCFS | -158.18 [-302.36, -62.75] | -26.67 [-52.74, -9.67] | -26.65 [-50.85, -10.62] | -24.60 [-41.91, -11.93] | Deficit |
| DQN C01 | EDF | -172.85 [-317.03, -77.60] | -29.00 [-55.18, -12.05] | -29.11 [-53.38, -13.18] | -19.85 [-37.24, -6.84] | Deficit |
| DQN C01 | LST | -173.61 [-317.81, -78.29] | -29.16 [-55.34, -12.20] | -29.24 [-53.54, -13.32] | -12.19 [-29.85, 1.36] | Deficit |
| DQN C01 | Price-Aware | -167.69 [-311.87, -72.60] | -21.55 [-47.46, -4.37] | -27.29 [-51.45, -11.28] | -7.81 [-25.24, 5.57] | Deficit |
| DQN C01 | Random | -21.37 [-164.78, 74.05] | -1.57 [-27.29, 15.54] | -3.31 [-27.69, 12.82] | 12.77 [-4.23, 25.67] | Unresolved |
| Double C01 | Immediate | -43.42 [-66.79, -22.53] | -9.56 [-13.81, -5.72] | -7.64 [-11.48, -4.17] | 5.77 [-0.07, 10.73] | Deficit |
| Double C01 | FCFS | -41.10 [-65.43, -19.40] | -9.02 [-13.31, -5.05] | -7.23 [-11.23, -3.61] | -8.10 [-13.94, -3.59] | Deficit |
| Double C01 | EDF | -55.76 [-79.76, -34.56] | -11.36 [-15.61, -7.41] | -9.68 [-13.54, -6.20] | -3.36 [-9.21, 1.26] | Deficit |
| Double C01 | LST | -56.52 [-80.55, -35.32] | -11.51 [-15.78, -7.56] | -9.81 [-13.67, -6.34] | 4.31 [-2.09, 10.00] | Deficit |
| Double C01 | Price-Aware | -50.60 [-75.24, -28.79] | -3.90 [-8.80, 0.91] | -7.86 [-11.89, -4.17] | 8.69 [2.35, 14.34] | Deficit |
| Double C01 | Random | 95.72 [69.48, 121.47] | 16.08 [11.59, 20.60] | 16.12 [11.98, 20.03] | 29.27 [22.16, 35.95] | Higher on at least one measure |

#### 3 charging points

| Agent | Reference | Δ G | Δ bill | Δ F | Δ C | Service |
| --- | --- | --- | --- | --- | --- | --- |
| DQN C01 | Immediate | -222.62 [-415.93, -81.58] | -45.89 [-81.67, -17.97] | -23.81 [-44.26, -8.90] | -14.27 [-30.58, -0.74] | Deficit |
| DQN C01 | FCFS | -223.71 [-417.87, -82.49] | -45.72 [-81.63, -17.85] | -23.89 [-44.41, -8.97] | -22.80 [-39.23, -9.18] | Deficit |
| DQN C01 | EDF | -254.62 [-449.10, -113.61] | -50.01 [-85.83, -22.01] | -27.01 [-47.38, -12.14] | -21.05 [-37.74, -7.36] | Deficit |
| DQN C01 | LST | -261.08 [-456.04, -119.78] | -51.47 [-87.34, -23.45] | -27.71 [-48.09, -12.85] | -13.17 [-30.00, 0.74] | Deficit |
| DQN C01 | Price-Aware | -246.81 [-442.09, -105.42] | -39.70 [-75.54, -11.45] | -25.41 [-45.83, -10.45] | -3.11 [-19.96, 10.58] | Deficit |
| DQN C01 | Random | -0.60 [-192.68, 139.13] | -5.11 [-40.63, 22.69] | -0.51 [-20.66, 14.33] | 13.57 [-2.80, 27.13] | Unresolved |
| Double C01 | Immediate | -219.24 [-361.66, -93.63] | -43.78 [-73.44, -18.68] | -23.32 [-38.48, -9.93] | -13.30 [-26.79, -2.40] | Deficit |
| Double C01 | FCFS | -220.33 [-363.52, -93.93] | -43.60 [-73.24, -18.46] | -23.40 [-38.72, -9.93] | -21.84 [-35.32, -10.97] | Deficit |
| Double C01 | EDF | -251.25 [-393.94, -124.46] | -47.90 [-77.53, -22.68] | -26.53 [-41.68, -13.12] | -20.09 [-33.76, -9.17] | Deficit |
| Double C01 | LST | -257.71 [-401.26, -130.53] | -49.36 [-78.92, -24.07] | -27.23 [-42.40, -13.82] | -12.21 [-26.09, -1.09] | Deficit |
| Double C01 | Price-Aware | -243.44 [-387.12, -117.19] | -37.59 [-67.32, -12.41] | -24.92 [-40.20, -11.46] | -2.14 [-16.09, 8.92] | Deficit |
| Double C01 | Random | 2.78 [-138.54, 128.45] | -2.99 [-32.24, 22.10] | -0.02 [-15.06, 13.26] | 14.53 [1.12, 25.41] | Unresolved |

#### 6 charging points

| Agent | Reference | Δ G | Δ bill | Δ F | Δ C | Service |
| --- | --- | --- | --- | --- | --- | --- |
| DQN C01 | Immediate | -338.15 [-413.66, -267.74] | -61.29 [-75.50, -48.83] | -16.29 [-19.73, -13.08] | -15.43 [-20.00, -11.10] | Deficit |
| DQN C01 | FCFS | -331.63 [-406.51, -261.12] | -59.70 [-73.87, -47.19] | -15.96 [-19.39, -12.73] | -24.22 [-28.67, -19.90] | Deficit |
| DQN C01 | EDF | -390.14 [-467.39, -317.74] | -68.30 [-82.75, -55.72] | -18.69 [-22.15, -15.43] | -26.24 [-30.79, -21.83] | Deficit |
| DQN C01 | LST | -411.99 [-491.27, -337.66] | -72.01 [-86.73, -59.11] | -19.73 [-23.24, -16.45] | -23.52 [-28.52, -18.73] | Deficit |
| DQN C01 | Price-Aware | -404.48 [-483.25, -330.45] | -44.80 [-60.38, -30.78] | -18.32 [-21.86, -14.99] | -13.11 [-18.28, -8.01] | Deficit |
| DQN C01 | Random | 127.98 [56.06, 195.92] | 22.71 [8.57, 34.96] | 6.14 [2.61, 9.41] | 10.06 [6.02, 13.89] | Higher on at least one measure |
| Double C01 | Immediate | -328.87 [-373.63, -285.78] | -61.18 [-69.94, -53.02] | -15.90 [-17.78, -14.01] | -14.69 [-18.24, -11.44] | Deficit |
| Double C01 | FCFS | -322.35 [-366.07, -280.60] | -59.59 [-68.27, -51.40] | -15.57 [-17.50, -13.67] | -23.47 [-26.86, -20.35] | Deficit |
| Double C01 | EDF | -380.86 [-427.82, -336.16] | -68.19 [-77.25, -59.76] | -18.31 [-20.24, -16.39] | -25.49 [-29.00, -22.30] | Deficit |
| Double C01 | LST | -402.70 [-452.73, -355.17] | -71.90 [-81.36, -63.06] | -19.35 [-21.34, -17.37] | -22.77 [-26.85, -18.94] | Deficit |
| Double C01 | Price-Aware | -395.19 [-444.59, -348.26] | -44.69 [-55.61, -34.73] | -17.94 [-20.05, -15.87] | -12.36 [-16.75, -8.31] | Deficit |
| Double C01 | Random | 137.26 [98.38, 178.16] | 22.81 [15.01, 30.74] | 6.53 [4.62, 8.48] | 10.81 [7.78, 13.82] | Higher on at least one measure |

### Demand transfer and contention

These are different sets of days at 0.5× and 3× arrival intensity.
Compare methods within load. Nominal training weights stay fixed.
Contention is the fraction of intervals where individually available
maxima exceed the grid cap. Earlier charging changes that fraction.
Grid use divides grid kWh by 24 times the kW cap. Active divides
non-idle intervals by opportunities, pooled across the panel.
All rates below are percentages. Rejections are vehicles per day.

#### Low demand

| Points | Method | G | Bill | Rejected | F | C | Offered F | Conflict | Grid use | Active |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DQN C01 † | -60.52 | 21.66 | 0.38 | 77.0 | 54.3 | 58.0 | 0.0 | 10.4 | 94.7 |
| 1 | Double C01 | -60.93 | 21.62 | 0.38 | 76.7 | 53.7 | 57.8 | 0.0 | 10.3 | 100.0 |
| 1 | LST | -51.82 | 23.78 | 0.38 | 83.4 | 54.3 | 62.8 | 0.0 | 11.2 | 100.0 |
| 1 | Price-Aware | -48.93 | 20.87 | 0.38 | 83.4 | 51.4 | 62.8 | 0.0 | 11.2 | 83.2 |
| 2 | DQN C01 | -248.85 | 33.81 | 0.53 | 49.9 | 37.4 | 41.8 | 8.1 | 17.1 | 70.7 |
| 2 | Double C01 | -175.16 | 44.96 | 0.53 | 69.6 | 54.4 | 58.3 | 6.6 | 23.8 | 100.0 |
| 2 | LST | -137.36 | 52.61 | 0.53 | 80.2 | 49.5 | 67.2 | 7.9 | 27.4 | 100.0 |
| 2 | Price-Aware | -141.48 | 44.52 | 0.53 | 77.4 | 44.1 | 64.8 | 9.6 | 26.5 | 85.1 |
| 3 | DQN C01 | -396.64 | 55.92 | 0.53 | 52.9 | 38.4 | 47.7 | 17.0 | 20.4 | 58.3 |
| 3 | Double C01 | -404.24 | 56.30 | 0.53 | 51.9 | 36.9 | 46.8 | 16.4 | 20.0 | 60.6 |
| 3 | LST | -218.59 | 93.14 | 0.53 | 82.7 | 52.6 | 74.4 | 14.0 | 31.8 | 100.0 |
| 3 | Price-Aware | -222.69 | 81.21 | 0.53 | 80.5 | 44.2 | 72.4 | 16.0 | 31.0 | 88.5 |
| 6 | DQN C01 | -632.21 | 147.97 | 0.09 | 66.3 | 44.0 | 65.6 | 6.8 | 25.3 | 96.8 |
| 6 | Double C01 | -617.28 | 150.28 | 0.09 | 67.5 | 46.7 | 66.7 | 7.0 | 25.8 | 94.1 |
| 6 | LST | -442.35 | 183.09 | 0.09 | 82.0 | 63.0 | 81.0 | 4.2 | 31.3 | 100.0 |
| 6 | Price-Aware | -437.88 | 161.26 | 0.09 | 80.7 | 55.8 | 79.8 | 6.9 | 30.8 | 91.4 |

#### Nominal demand

| Points | Method | G | Bill | Rejected | F | C | Offered F | Conflict | Grid use | Active |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DQN C01 † | -87.26 | 30.75 | 0.94 | 78.2 | 67.6 | 48.3 | 0.0 | 16.2 | 97.4 |
| 1 | Double C01 | -86.48 | 30.86 | 0.94 | 78.6 | 67.4 | 48.5 | 0.0 | 16.3 | 100.0 |
| 1 | LST | -79.91 | 32.62 | 0.94 | 81.8 | 67.6 | 50.5 | 0.0 | 16.9 | 100.0 |
| 1 | Price-Aware | -76.60 | 29.30 | 0.94 | 81.8 | 65.8 | 50.5 | 0.0 | 16.9 | 86.9 |
| 2 | DQN C01 | -417.51 | 50.43 | 1.28 | 47.1 | 32.7 | 36.6 | 15.4 | 26.0 | 72.3 |
| 2 | Double C01 | -300.42 | 68.08 | 1.28 | 66.5 | 49.2 | 51.8 | 13.1 | 36.8 | 100.0 |
| 2 | LST | -243.90 | 79.59 | 1.28 | 76.3 | 44.9 | 59.4 | 15.0 | 42.2 | 100.0 |
| 2 | Price-Aware | -249.82 | 71.98 | 1.28 | 74.4 | 40.5 | 57.9 | 16.8 | 41.1 | 90.7 |
| 3 | DQN C01 | -631.42 | 82.43 | 1.69 | 51.3 | 33.2 | 41.6 | 32.6 | 30.8 | 68.5 |
| 3 | Double C01 | -628.04 | 84.54 | 1.69 | 51.8 | 34.2 | 42.0 | 32.1 | 31.1 | 71.5 |
| 3 | LST | -370.33 | 133.90 | 1.69 | 79.0 | 46.4 | 64.1 | 30.4 | 47.4 | 100.0 |
| 3 | Price-Aware | -384.60 | 122.13 | 1.69 | 76.7 | 36.3 | 62.2 | 32.6 | 46.0 | 94.6 |
| 6 | DQN C01 | -1169.09 | 229.39 | 2.33 | 61.7 | 35.6 | 53.5 | 26.3 | 40.2 | 97.0 |
| 6 | Double C01 | -1159.81 | 229.49 | 2.33 | 62.1 | 36.3 | 53.8 | 26.2 | 40.5 | 96.5 |
| 6 | LST | -757.11 | 301.40 | 2.33 | 81.4 | 59.1 | 70.6 | 22.7 | 53.1 | 100.0 |
| 6 | Price-Aware | -764.62 | 274.19 | 2.33 | 80.0 | 48.7 | 69.3 | 28.3 | 52.2 | 97.1 |

#### High demand

| Points | Method | G | Bill | Rejected | F | C | Offered F | Conflict | Grid use | Active |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DQN C01 † | -166.21 | 47.93 | 5.12 | 74.2 | 68.6 | 26.8 | 0.0 | 27.1 | 97.3 |
| 1 | Double C01 | -166.27 | 48.01 | 5.12 | 74.2 | 68.6 | 26.8 | 0.0 | 27.1 | 100.0 |
| 1 | LST | -154.96 | 50.45 | 5.12 | 77.2 | 68.6 | 27.9 | 0.0 | 28.2 | 100.0 |
| 1 | Price-Aware | -148.78 | 44.24 | 5.12 | 77.2 | 66.7 | 27.8 | 0.0 | 28.2 | 80.7 |
| 2 | DQN C01 | -651.60 | 68.27 | 9.47 | 43.8 | 32.4 | 17.9 | 29.5 | 36.3 | 70.4 |
| 2 | Double C01 | -464.88 | 96.71 | 9.47 | 64.5 | 48.6 | 26.3 | 23.8 | 53.4 | 100.0 |
| 2 | LST | -386.30 | 111.21 | 9.47 | 73.5 | 46.8 | 30.0 | 29.3 | 60.9 | 100.0 |
| 2 | Price-Aware | -393.62 | 101.98 | 9.47 | 71.9 | 39.6 | 29.3 | 34.1 | 59.5 | 93.0 |
| 3 | DQN C01 | -953.66 | 115.71 | 15.09 | 50.5 | 37.3 | 20.8 | 53.1 | 45.4 | 78.2 |
| 3 | Double C01 | -957.14 | 117.04 | 15.09 | 50.3 | 34.8 | 20.7 | 54.0 | 45.3 | 79.6 |
| 3 | LST | -622.57 | 177.49 | 15.09 | 73.7 | 48.3 | 30.3 | 51.5 | 66.3 | 100.0 |
| 3 | Price-Aware | -657.79 | 161.15 | 15.09 | 70.6 | 35.9 | 29.0 | 54.3 | 63.6 | 95.4 |
| 6 | DQN C01 | -1980.83 | 292.26 | 28.59 | 55.0 | 32.3 | 24.7 | 55.9 | 54.8 | 97.9 |
| 6 | Double C01 | -1967.42 | 294.17 | 28.59 | 55.4 | 33.1 | 24.9 | 55.9 | 55.2 | 98.0 |
| 6 | LST | -1350.06 | 396.36 | 28.59 | 74.6 | 42.5 | 33.5 | 54.1 | 74.3 | 100.0 |
| 6 | Price-Aware | -1407.29 | 369.70 | 28.59 | 72.3 | 35.6 | 32.5 | 59.1 | 72.1 | 98.9 |

Offered service falls sharply under heavier arrivals. On six
points Double C01 admits enough demand to deliver 55.4% of admitted
kWh under heavy demand but only 24.9% of all offered kWh. Admission
loss and charging loss have separate consequences. The single-point
station has no shared-capacity conflict, yet can reject offers.
At six points, Double C01 nominal contention is about 26% versus
23% for LST. A policy can create or relieve later congestion.

To examine demand independently of policy, split nominal days at
the within-size median offered kWh per point. The first group is
strictly below the median. The second includes ties. Entries are
daily mean return below / at or above the split.

| Points | Median | Days | DQN C01 (1 point conditional) | Double C01 | LST |
| --- | --- | --- | --- | --- | --- |
| 1 | 76.08 | 32/32 | -52.07 / -122.45 | -51.91 / -121.04 | -47.96 / -111.87 |
| 2 | 86.76 | 32/32 | -285.47 / -549.56 | -200.24 / -400.61 | -156.88 / -330.93 |
| 3 | 90.85 | 32/32 | -489.61 / -773.22 | -488.73 / -767.36 | -274.73 / -465.93 |
| 6 | 92.62 | 32/32 | -928.35 / -1409.84 | -922.26 / -1397.37 | -603.22 / -911.00 |

## Computation and hindsight

The six-point run trains fresh weights with settings transferred
from smaller grids. Mean seconds per successful confirmation fit
include durable diagnostics in training and checkpoint scoring,
restoration and checks in full time. Inference measures all 96 action
selections on a nominal day in milliseconds. Timings describe this
single-worker machine. Failed prefixes retain their own timing.

| Points | Inputs | Actions | Fits | Train s | Full s | DQN C01 ms | Double C01 ms | LST ms | Peak absolute Q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 18 | 3 | 15 | 35.94 | 42.05 | 12.35 | 12.37 | 0.26 | 54351.0 |
| 2 | 28 | 9 | 16 | 38.57 | 45.25 | 13.33 | 13.17 | 0.41 | 68000.6 |
| 3 | 38 | 27 | 20 | 43.58 | 51.30 | 14.80 | 14.86 | 0.76 | 5262.4 |
| 6 | 68 | 729 | 20 | 218.02 | 257.66 | 67.71 | 67.66 | 8.94 | 4818.3 |

The joint action catalogue grows as 3ⁿ, even when many commands
are masked. Six-point full fits cost about five times as much as
three-point fits. The setting with more output units also has
different contention and offers. Timing cannot isolate those effects.

After scoring, compare block 0 on the first day per size and load
with the fractional relaxation and bounded exact solver. Only methods
available in block 0 contribute. Lower and best refer to penalized cost
(−G), upper and most to battery kWh. The best observed objectives can
belong to different schedules. Equality with a rational bound can certify
one objective even when discrete enumeration stops. A dash means unknown.

| Cell | ID | Discrete search | Lower | Best | Proven min | Upper | Most | Proven max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1-high | 70500 | proven optimal | 40.03 | 40.03 | 40.03 | 83.74 | 83.74 | 83.74 |
| 1-low | 70400 | proven optimal | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1-nominal | 70300 | proven optimal | 216.16 | 216.16 | 216.16 | 31.35 | 31.35 | 31.35 |
| 2-high | 70500 | proven optimal | 319.20 | 321.42 | 320.64 | 149.75 | 149.75 | 149.75 |
| 2-low | 70400 | proven optimal | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2-nominal | 70300 | proven optimal | 447.33 | 447.33 | 447.33 | 159.77 | 159.77 | 159.77 |
| 3-high | 70500 | resource limit reached | 399.03 | 402.84 | — | 268.77 | 268.77 | 268.77 |
| 3-low | 70400 | proven optimal | 183.93 | 183.93 | 183.93 | 88.11 | 88.11 | 88.11 |
| 3-nominal | 70300 | resource limit reached | 715.79 | 723.09 | — | 254.47 | 254.47 | 254.47 |
| 6-high | 70500 | unsupported size | 899.43 | 939.22 | — | 552.38 | 548.34 | — |
| 6-low | 70400 | unsupported size | 645.14 | 650.33 | — | 252.43 | 252.43 | 252.43 |
| 6-nominal | 70300 | unsupported size | 730.00 | 730.55 | — | 427.16 | 427.16 | 427.16 |

The three-point nominal and heavy searches reached their local
search limit. Six points exceed the exact solver's supported size.
Two low-load examples have no requested energy. None of the twelve
examples estimates a population optimality gap. Hindsight never enters
policy input, learning or selection.

## Interpretation

At six points Double C01 saved 71.90 CU/day in gross electricity
expenditure relative to LST while losing 19.35 percentage points
of admitted fulfillment. The extra shortages more than offset the bill
difference. At two points its higher mean completion than LST coexists
with lower energy fulfillment. Counting only complete vehicles can
obscure shortfalls for larger requests. Both selected methods trail all
five deterministic schedules in nominal mean return on the shared grids.
They do not uniformly beat Random. The evidence supports neither a
general ranking of the two learning rules nor a deployment recommendation.

The earlier [tabular comparison](COMPARISON_RESULTS.md) uses other days
and a different representation. It supplies context only. Synthetic
arrivals, the deterministic tariff, a short exploration decay, few blocks,
validation reuse within stages, numerical attrition and selection after
a failure limit generalization. Establish kWh and missed-session margins,
precision, training and failure rules, population and multiplicity before
any future held-out evaluation. All 256 Phase 6 cases remain reserved.
