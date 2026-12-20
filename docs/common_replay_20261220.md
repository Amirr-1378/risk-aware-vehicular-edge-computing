# Isolating initialization with common replay

**Keep the prepared single-model online policy.** Under one fixed
training history, the spread in high-load MEC work across five
initializations fell by 72–74%. The same initializations were much more
variable when each agent generated its own experience. The shared
history also raised mean high-load MEC use from 41.57% to 51.22%.
It preserved the mean advantages over Greedy on cost, CVaR, work and
system energy in all 30 cohort and profile pairs, but lost two system
energy comparisons against Always V2V.

The result gives a reason to address variation in training experience.
Only one history was replayed, and four learners never generated their
own training transitions. The study leaves the default decision rule unchanged.

## Controlled comparison

The [previous five-seed study](seed_replication_20261219.md) varied
initialization, exploration and sampling together. This diagnostic
conditions on one complete training history and varies only initialization
among its five learners. For each initialization, the comparator is its
own independently trained online checkpoint from the previous study.

Each stored checkpoint retained only 2,048 of 8,930 insertions. The
[training runner](../experiments/analysis/train_common_replay.py)
regenerated the 500 nominal training episodes using 883494, the first
seed in the prior draw order. The choice was fixed before this run.
The previous validation results were already known. This is a development
diagnostic conditional on that behavior policy.

* Use the original seed's exploration and replay streams and record
  insertions and updates in order. Each sampled item is identified by its
  original insertion number. The same buffer slot can refer to a different
  transition after wraparound.
* Initialize the four other agents from their own original seeds
  517547, 251480, 503907 and 757057. Each consumes the same observations,
  masks, actions, costs, discounts and next states. Each independently
  samples the same 16 items in order for each of 8,899 updates. The
  runner stops on an index mismatch. Each learner computes its own
  QR targets, gradient and optimizer state. Only 883494 produced actions
  for the training simulator.
* Require the original initial fingerprint for each seed. The generator
  must reproduce its original final network, target network, replay state,
  scene digest, slot count and budget. All five final replay states must
  agree, which also fixes the congestion thresholds extracted from replay.
  Independently reconstruct the ring and check all 142,384 sample positions.
* Retain a single prepared QR-DQN + CVaR actor per rollout. The decoder
  uses the final online weights, the same 51 quantiles, alpha 0.90,
  training risk weight 0.50 and inference risk weight 0.25. No midpoint,
  ensemble or Greedy input enters dispatch. The independent User Vehicle
  keeps its own queue forecast, history, masks and deadline checks.
  The MEC supplies information and handles fallback. Cost v2, weights
  (0.60, 0.25, 0.15), reward, EDF and whole-task execution are unchanged.

The [evaluation](../experiments/analysis/evaluate_common_replay.py)
preserves every validation profile and seed. A is `local-wait-v1-20261218`,
B is `fresh-wait-v1-20261218` and C is `interval-validation-v1`.
A and B have ten profiles
with 40 cases each and four screens with 12 each. C has 40 nominal
and 40 high-load cases. High load raises per-user arrivals from 3 to
12 tasks/s while background MEC utilization stays at 10%.
The 976 paired cases use identical exogenous inputs with separate queues.
For seed 883494 every slot and action digest, task outcome, infrastructure
counter and metric must reproduce the archived online run. The same
seed is an internal control and counts once within each group.

## Analysis rules

The [analysis](../experiments/analysis/summarize_common_replay.py)
compares 4,880 new rollouts to their 4,880 frozen online counterparts
and uses the existing five fixed references. Compute the per-model
estimates first and give all five equal weight. Primary nominal mean
episode cost and the mean of per-model upper 0.90 episode CVaRs must
each stay at or below the online value. Check the range and sample
standard deviation of the episode mean MEC work share at high load
in each cohort. Keep earlier advantages in cost, CVaR and energy
against every reference and in workload and timeliness against Greedy.
The study does not promote any checkpoint.

The [paired intervals](common_replay_paired_intervals_20261220.csv)
resample common case indices 4,000 times within profile and cohort
(RNG 20261220). All five seeds are kept together. Intervals describe
case uncertainty for these fixed learners and this single training
history. Sharing the history changes behavior data, replay sampling and
the thresholds derived from replay simultaneously relative to the online
controls. The comparison cannot assign a causal percentage to any one
component. In particular, a reduction in spread can coincide with worse
decisions across all five models.

## Findings

Arrows run from independent online learning to common replay. The
[member table](common_replay_members_20261220.csv) contains all
initializations and profiles. [Dispersion](common_replay_dispersion_20261220.csv)
uses the maximum minus minimum and the sample SD across those five
members. MEC shares refer to the episode mean fraction of completed
workload. Share differences are in percentage points (pp).

| Cohort | Nominal mean cost | Nominal CVaR | High-load MEC range, pp | High-load MEC SD, pp |
| --- | ---: | ---: | ---: | ---: |
| A | 3.50167 → 3.45024 | 5.15627 → 5.11229 | 28.92 → 7.48 | 12.45 → 2.72 |
| B | 3.66367 → 3.58669 | 5.97534 → 5.82799 | 28.54 → 7.61 | 11.78 → 2.85 |
| C | 3.52590 → 3.48036 | 4.71617 → 4.63456 | 29.92 → 8.30 | 12.03 → 3.31 |

The paired 95% case intervals for changes in high-load work range were
−21.45 pp [−24.49, −18.80], −20.93 pp [−24.78, −17.60] and
−21.62 pp [−24.82, −18.22]. Both the cost and work ranges and SDs
fell in all 30 cohort and profile pairs. CVaR ranges fell in 27.
All three nominal checks passed. All nominal results reached their users on time.

| High load | Mean cost | CVaR | MEC work % | Missed deadlines |
| --- | ---: | ---: | ---: | ---: |
| A | 17.657 → 17.561 | 24.056 → 24.008 | 39.37 → 49.63 | 56 → 28 |
| B | 19.246 → 19.108 | 26.186 → 26.260 | 41.19 → 50.30 | 63 → 40 |
| C | 19.208 → 19.116 | 24.557 → 24.109 | 44.14 → 53.73 | 44 → 12 |

All three high-load mean-cost change intervals include zero. B's
high-load CVaR rose slightly. On high load, of the 15 seed and cohort
pairs, mean cost improved in five, worsened in seven and was unchanged
for the three control rows. Every non-control pair assigned a greater share of work to MEC.

### High-load comparisons

Equal averages of [method means](common_replay_means_20261220.csv)
over A, B and C. CVaR is the mean of per-model upper 0.90 tail costs.
The two energy columns are simulated mJ per timely result. Each ratio
includes energy spent on late tasks, queries, failed attempts and
fallback. System energy includes the existing matched infrastructure
model. Inference energy and decision overhead are excluded.

| Policy | Mean cost | CVaR | Timely % | MEC work % | Vehicle | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 18.704 | 24.933 | 99.625 | 41.57 | 4.155 | 5.905 |
| Common replay | 18.595 | 24.792 | 99.816 | 51.22 | 3.816 | 5.784 |
| Greedy | 20.342 | 26.721 | 98.725 | 55.01 | 3.756 | 5.979 |
| Uniform random | 18.668 | 24.567 | 98.197 | 40.75 | 4.294 | 6.196 |

* In the [five reference comparisons](common_replay_references_20261220.csv),
  mean cost beat all five in 30/30 pairs versus 28/30 online. Uniform
  random was close at high load (17.603, 19.164 and 19.237). The observed
  ordering is descriptive. These development cases have been reused.
* CVaR beat all five in 26/30 pairs versus 25/30 online. Uniform random
  was lower in A and C high load and A synchronized arrivals. Always
  V2V was lower in B uniform matched arrivals. Compared with Greedy
  (lowest estimated compute load), compliance was higher in 23, equal
  in five and lower in the two severe bursty SV profiles.
* The system energy ratio beat all five in 28/30 pairs versus 29/30
  online. It lost two advantages against Always V2V in A persistent
  blockage (5.8752 versus 5.8299 mJ) and B severe matched constant SV
  load (5.9810 versus 5.9648 mJ). It gained one over minimum estimated
  latency in A high load. System energy increased relative to the online
  version in 25/30 pairs. Greedy still used less vehicle energy alone
  across all 30.
* Across 122,385 task executions per arm, [misses](common_replay_changes_20261220.csv)
  fell from 220 to 134. Of these executions, 144 became timely and 58
  newly late. Among the 12,400 tasks due in 150 ms, 40 changed in each
  direction and the total remained 97. In high load alone, 163 misses
  fell to 80 out of 43,520 executions, with 150 ms misses changing from
  69 to 67. Counts include repeated workloads across initializations.

### Why the mean changed

| Seed | A high-load MEC % | B high-load MEC % | C high-load MEC % | High-load misses across cohorts |
| --- | ---: | ---: | ---: | ---: |
| 883494 | 50.05 → 50.05 | 50.84 → 50.84 | 55.18 → 55.18 | 13 → 13 |
| 517547 | 21.13 → 45.21 | 22.30 → 45.55 | 25.27 → 48.05 | 91 → 23 |
| 251480 | 45.71 → 49.93 | 46.98 → 51.44 | 49.93 → 53.73 | 19 → 15 |
| 503907 | 48.11 → 52.69 | 48.63 → 53.16 | 50.87 → 56.35 | 26 → 15 |
| 757057 | 31.85 → 50.27 | 37.19 → 50.49 | 39.46 → 55.34 | 14 → 14 |

Seed 517547 accounted for 68 of the 83 fewer high-load misses. Its
mean high-load cost changed from 19.506 to 18.386. The mean for
757057 rose from 18.209 to 18.627. The common experience came from
883494, which already assigned a high share of work to MEC.
The conditional spread therefore measures agreement around a particular
behavior. It cannot establish that any shared history would work.

The [exploratory network check](common_replay_probe_20261220.csv)
used the same 10,179 archived training observations with at least one
eligible SV as in the earlier probe. The range of the five mean MEC
scores minus best eligible SV scores fell from 0.15341 to 0.03152 before
local queue and deadline screens. The corresponding change in neural
outputs is visible even before the congestion check. The replay-derived
MEC wait threshold also became common (about 75.3 ms, previously
60.5–75.3 ms) while the pending count threshold remained four.
These are offline checks only.

## Decision and next step

Keep the existing single-model online rule and all checkpoints. Before
changing online training, test one narrower intervention. Fix the replay
sampling stream across initializations while each learner continues
to generate its own actions, exploration and transitions. This keeps
the same random draws for sample positions when buffer sizes match,
while their contents remain policy-dependent. Retain the same nominal,
MEC, deadline and energy checks, including the severe bursty SV cases.

## Reproduce

Use the CPU runtime of the five-seed replication from the repository root.
Keep the [original archives](seed_replication_20261219.md) and its
`seed-replication-train-v1-20261219` and `seed-replication-eval-v1-20261219`
folders in `reports/`. All outputs require fresh names. The first
command only checks the plan.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m experiments.analysis.train_common_replay --output reports/new-replay --plan-only
.\.venv\Scripts\python.exe -B -m experiments.analysis.train_common_replay --output reports/new-replay
.\.venv\Scripts\python.exe -B -m experiments.analysis.evaluate_common_replay --training reports/new-replay --output reports/new-replay-cases
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_common_replay --training reports/new-replay --source reports/new-replay-cases --output reports/new-replay-summary
.\.venv\Scripts\python.exe -B -m unittest test_common_replay
```

[Verification records](common_replay_summary_20261220.json) include
the contract and model fingerprints. [Tests](../tests/test_common_replay.py)
cover buffer wraparound, sample order, initialization, target updates,
matching, deadline counts, dispersion and the reported tables. All 284
targeted tests passed. An independent recalculation checked 300 per-model
rows and 780 dispersion rows against the archived runs. No main training,
held-out evaluation or target-device measurements took place.
