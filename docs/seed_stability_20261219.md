# Seed sensitivity in single-model QR-DQN + CVaR

**Decision.** Keep the within-seed midpoint as an opt-in candidate. It
reduced seed differences in MEC work on all 30 profile and cohort pairs.
High-load tail cost also became more stable. Mean cost still varies across
seeds, and one nominal cohort missed the strict cost and tail checks.
Keep the original [prepared policy](prepared_wait_20261219.md) available.

## Where the variation enters

Each of the three 500-episode checkpoints contains the online weights
after update 8,899 and the target weights copied at update 8,850. The
agent copies weights every 50 updates. To separate network behavior from
queue feedback, the [probe](../experiments/analysis/probe_seed_stability.py)
scores the same 6,107 retained training observations with at least one
eligible SV. Seeds 11, 29 and 47 supplied 2,040, 2,029 and 2,038 of these
observations respectively. The logged actions chose MEC 255, 301 and
350 times. These observations are used only for diagnosis.

The margin is the predicted MEC cost score minus the lowest eligible SV
score before deadline and congestion checks. Positive values favor V2V.
Each score weights the mean by 0.75 and upper CVaR at 0.90 by 0.25.

| Weights | Mean margin, seed 11 | Seed 29 | Seed 47 | Range | States with MEC vs SV disagreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last target copy | 0.1062 | 0.1135 | 0.1326 | 0.0264 | 1,340 |
| Final online | 0.2487 | 0.1487 | 0.0836 | 0.1651 | 899 |
| Within-seed midpoint | 0.1831 | 0.1316 | 0.1066 | 0.0765 | 790 |

The last 49 updates amplified the difference in average route scores.
Seed 11 moved toward SVs while seed 47 moved toward MEC. The range also
grew from 0.0076 to 0.1641 when the diagnostic used only mean scores.
The effect therefore persists without the tail term. Mean margins alone
can hide disagreement on individual inputs, as the first row illustrates.
The [per-seed probe](seed_stability_probes_20261219.csv) and
[matched margins](seed_stability_margins_20261219.csv) include both risk
endpoints. This comparison isolates a late source of variation. It cannot
separate initialization, exploration and replay sampling earlier in training.

## Single-network change

The [snapshot builder](../src/risk_aware_v2x/agents/temporal_snapshot.py)
forms each parameter once as the arithmetic mean of the online and last
target values **from the same run**, using float64 for addition and rounding
to float32. There is no search over coefficients, seeds or checkpoints.
Each vehicle uses one prepared network with 27,622 parameters and 51
quantiles per action. The prepared path retains its optional congestion
comparison with the same weights. No cross-seed prediction or vote enters
a decision.

```python
from risk_aware_v2x.agents.temporal_snapshot import midpoint_policy

policy = midpoint_policy(frozen_actor)
destination = policy.act(raw, history, queue, now_s)
```

Build once from the frozen schema 11 replay congestion actor and reuse
the policy. Each User Vehicle keeps its own history and queue forecast.
The observation, learned QR-CVaR scoring rule, action mask, deadline
checks, EDF, informative MEC, one destination per task and MEC fallback
are unchanged. Cost v2 uses weights 0.60, 0.25 and 0.15 with reward equal
to negative cost. No new training, local execution, task splitting or
held-out evaluation occurred. The original weights and archives are intact.
Different weights can change destinations and downstream queues.

## Paired development evaluation

* A and B reuse `local-wait-v1-20261218` and `fresh-wait-v1-20261218`.
  Each includes ten profiles with 40 cases each and four screens with
  12 cases each. The [paired run](../experiments/analysis/evaluate_seed_stability.py)
  adds 2,688 candidate rollouts against the archived controls. Fixed
  reference means in A come from a hash-checked [prior table](local_wait_means_20261218.csv).
  Unavailable detail cells remain blank.
* C was specified after inspecting A and B. The [follow-up](../experiments/analysis/confirm_seed_stability.py)
  used the identical rule with 40 fresh paired development indices for
  nominal and high load, master seed 20261219. Both policies at all three
  seeds and all five references ran on each case, adding 880 rollouts.
  These are new environment draws for the same trained models.
* All 976 profile-case pairs use matched exogenous inputs with separate
  queues for each trajectory. High load raises user arrivals from 3 to
  12 tasks/s per vehicle. Background MEC load stays at 10%.
  The [audit](../experiments/analysis/summarize_seed_stability.py) checks
  contracts, digests, task identity and complete outcomes. At least one
  action or slot changed in 2,356 of 2,928 paired learned trajectories.

## Results

The range is the maximum minus minimum across three separately evaluated
models. SD is the sample standard deviation. MEC work is the episode
mean fraction of completed workload served by MEC. Its dispersion is
in percentage points (pp). Arrows run from original to midpoint.

| High load | MEC range, pp | MEC SD, pp | Episode CVaR range | Mean cost range |
| --- | ---: | ---: | ---: | ---: |
| A | 14.66 → 4.07 | 7.59 → 2.14 | 0.973 → 0.177 | 0.387 → 0.408 |
| B | 15.22 → 2.39 | 8.25 → 1.33 | 0.774 → 0.405 | 0.225 → 0.270 |
| C | 15.59 → 5.62 | 8.29 → 2.97 | 1.577 → 0.286 | 0.571 → 0.519 |

In C, seed-specific high-load MEC shares went from 32.80%, 35.71% and
48.38% to 41.72%, 37.24% and 42.86%. The range contracted while mean
MEC use rose. Across all 30 rows, the range fell in 30 for work, 20
for CVaR, 17 for mean cost, 23 for system energy per timely result and
9 for vehicle energy per timely result. See the [seed rows](seed_stability_members_20261219.csv)
and [dispersion](seed_stability_dispersion_20261219.csv).

The [paired 95% bootstrap intervals](seed_stability_paired_intervals_20261219.csv)
use 4,000 resamples of common case indices within each profile, retaining
all three models together. In C the high-load work range changed by
−9.97 pp [−13.20, −6.75], mean cost by −0.164 [−0.269, −0.063] and
cost range by −0.052 [−0.406, +0.347]. In all three high-load cohorts
the work range intervals are below zero and the cost range intervals
include zero. Intervals describe case uncertainty conditional on these
three training seeds.

### Preserving earlier advantages

The primary outcome remains nominal mean episode cost. Its guard is
upper 0.90 episode CVaR calculated separately per model and then averaged.
All nominal tasks were timely in both arms. The strict nonincrease checks
failed on A for both cost (+0.15%) and CVaR (+0.50%).

| Nominal | Mean cost | CVaR |
| --- | ---: | ---: |
| A | 3.46144 → 3.46672 | 5.12866 → 5.15449 |
| B | 3.64009 → 3.60995 | 5.90742 → 5.81612 |
| C | 3.49276 → 3.47751 | 4.71620 → 4.70413 |

The [method means](seed_stability_means_20261219.csv) give equal weight
to each trained seed. Energy columns here are simulated mJ per timely
delivery, including late-task consumption in the numerator. System energy
includes modeled infrastructure activity. Neither column includes
inference overhead.

| High load | Policy | Cost | CVaR | Timely % | MEC work % | Vehicle | System |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Original | 17.160 | 23.225 | 99.798 | 35.43 | 4.430 | 6.033 |
| A | Midpoint | 17.097 | 23.143 | 99.833 | 37.64 | 4.334 | 6.006 |
| A | Greedy | 19.410 | 25.658 | 98.751 | 55.23 | 3.713 | 5.959 |
| B | Original | 18.626 | 25.225 | 99.597 | 38.36 | 4.355 | 6.014 |
| B | Midpoint | 18.578 | 25.035 | 99.720 | 39.65 | 4.309 | 6.024 |
| B | Greedy | 20.819 | 27.304 | 98.791 | 54.06 | 3.877 | 6.042 |
| C | Original | 18.814 | 23.871 | 99.761 | 38.96 | 4.305 | 5.985 |
| C | Midpoint | 18.650 | 23.358 | 99.783 | 40.60 | 4.214 | 5.957 |
| C | Greedy | 20.798 | 27.201 | 98.632 | 55.73 | 3.679 | 5.936 |

* The [reference comparisons](seed_stability_references_20261219.csv)
  include Greedy (lowest estimated compute load), Always MEC, Always
  V2V, minimum estimated latency and uniform random. The midpoint beat
  all five on mean cost in 30/30 comparisons by cohort and profile and
  on CVaR in 29/30. On B's uniform matched arrivals screen, Always
  V2V had CVaR 4.332 versus 4.378 for the midpoint.
* Prior mean advantages over these references in cost, CVaR and energy
  were retained, as were prior work and timeliness advantages over Greedy.
  System energy beat all five in 28/30 comparisons. High load in A and C
  still favored Greedy on system energy. Greedy used less vehicle energy
  per timely delivery in all 30 comparisons.
* Across 73,431 task executions per arm, deadline misses fell from
  110 to 84. Of the original misses, 49 became timely and 23 other
  tasks became late. Among 7,440 executions with a 150 ms deadline,
  misses fell from 56 to 40 (23 rescued, 7 newly late).
  [Paired counts](seed_stability_changes_20261219.csv) repeat tasks
  across training seeds. They describe the workload mix and carry no
  independent-task significance claim.

## Inference and reproduction

On 636 matched high-load inputs the number with any cross-seed
[destination disagreement](seed_stability_agreement_20261219.csv)
fell from 353 to 311. MEC versus SV disagreement fell from 198 to 170.
The [CPU benchmark](../experiments/analysis/benchmark_seed_stability.py)
interleaved both actors and three seeds, with 32 warm-up inputs,
five timed passes and shuffle seed 20261218. The 807 inputs included
171 nominal decisions. Across 24,210 calls, [mean decision latency](seed_stability_timing_20261219.csv)
was essentially unchanged at 0.3712 → 0.3706 ms overall and
0.3704 → 0.3700 ms at high load. Setup and ledger maintenance were
outside the timer. These timings do not measure vehicle power.

Use the original CPU environment and the local archives under `reports/`
(`shared-slack-development-v1-20261217`, `local-wait-v1-20261218`
and `fresh-wait-v1-20261218`). Run from the repository root with fresh
output names. The summary step also generates the probe tables.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_seed_stability --output reports/new-midpoint --workers 4
.\.venv\Scripts\python.exe -B -m experiments.analysis.confirm_seed_stability --output reports/new-midpoint-check --workers 4
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_seed_stability --source reports/new-midpoint --confirmation reports/new-midpoint-check --output reports/new-midpoint-summary
.\.venv\Scripts\python.exe -B -m experiments.analysis.benchmark_seed_stability --output reports/new-midpoint-clock
.\.venv\Scripts\python.exe -B -m unittest test_seed_stability
```

The [outcome checks](seed_stability_summary_20261219.json) and
[clock fingerprints](seed_stability_clock_20261219.json) identify the
models and tables. All 264 targeted tests passed, including the
[snapshot and evidence tests](../tests/test_seed_stability.py).

**Next check.** Freeze a new set of training seeds before any further
fit. Compare both snapshots from each run on common development cases
with the same cost and tail checks. Retain every seed. This study
leaves new training and the held-out split closed.
