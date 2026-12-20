# Energy checks for queue redirects in single-model QR-DQN + CVaR

**Decision.** Keep the original prepared online policy (`local_wait`) as
default. Accounting for concurrent MEC work restored the high-load
system energy advantage over Greedy in all three development cohorts.
It still exceeded the original policy by 0.0040 mJ per timely result and
gave up part of the [queue screen's](paired_sampling_20261220.md)
deadline improvement. The original non-increase requirement remains
in force. The candidates remain opt-in. No main training, hardware
measurements, checkpoint changes or held-out evaluation occurred.

## Traffic and outcomes

A, B and C denote `local-wait-v1-20261218`, `fresh-wait-v1-20261218` and
`interval-validation-v1`. Each contributes 40 matched high-load cases.
High load raises **user arrivals** from 3 to 12 tasks/s per user. MEC
background use remains 10%. Independent seeds 883494, 517547, 251480,
503907 and 757057 each run a single model. The same scenarios and
external processes are used across policies. Each policy creates its
own queues, queries, retries and fallbacks.

High-load results give equal weight to cohorts and to seeds. Cost is
the mean episode total. CVaR is the mean of per-model upper 10% episode
cost tails. Work is the episode mean of MEC's share of completed cycles.
For each model and cohort, divide all simulated active energy by the
number of results delivered to the user on or before their deadline.
Include queries, failed attempts, fallback and late tasks in the numerator.
System energy adds modeled MEC activity to vehicle energy under the
matched-clock assumptions. Both energy columns are **mJ per timely
result**, excluding inference and idle infrastructure power.

| High-load policy | Cost | CVaR | Timely % | MEC work % | Vehicles | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original online | 18.704 | 24.933 | 99.625 | 41.57 | 4.155 | 5.905 |
| Queue screen | 17.406 | 22.755 | 99.842 | 40.10 | 4.212 | 6.029 |
| Standalone energy | 17.856 | 23.631 | 99.688 | 37.37 | 4.308 | 6.028 |
| Sharing-aware energy | 18.349 | 24.464 | 99.654 | 40.26 | 4.175 | 5.909 |
| Greedy Lowest Compute Load | 20.342 | 26.721 | 98.725 | 55.01 | 3.756 | 5.979 |

The [standalone estimate](energy_guard_means_20261220.csv) failed to beat
Greedy on system energy in any cohort. After observing this result we
tested the sharing estimate on the same cases. This follow-up is
exploratory. The [sharing-aware results](overlap_guard_means_20261220.csv)
show 1.17% lower system energy than Greedy, but higher vehicle-only
energy. Compared with the queue screen, MEC task CPU energy fell from
0.9241 to 0.8343 mJ per timely result. Vehicle energy fell by 0.0368 mJ.
MEC task reception and transmission together increased by 0.0059 mJ.
Total fallback counts were 1,054 online, 1,173 with the queue screen,
1,160 standalone and 1,028 with sharing.

Of 43,520 high-load task executions, late counts in the same order were
163, 69, 136 and 151. Of 4,270 tasks with 150 ms deadlines, 69, 47, 42
and 56 were late. Against online, the sharing check [rescued 72 tasks
and delayed 60 others past deadline](overlap_guard_changes_20261220.csv).
Timeliness in B fell from 99.577% to 99.550%. Seed 517547 still
accounted for 88 of the 151 misses. The screen changed a decision in
562 of 600 episodes, with 2,204 local redirects. A veto counts a
decision where energy blocked all timely zero-stall alternatives.
A filtered decision lost at least one such alternative.

The high-load range of MEC work across the five seeds fell from
28.92 to 27.18 percentage points in A, 28.54 to 25.95 in B and 29.92
to 27.95 in C. Sample SD fell in each cohort. The range of mean cost
rose slightly in A and C, and the range of CVaR rose in B. Compared
with online, [15 of 15 model and cohort pairs](overlap_guard_members_20261220.csv)
improved cost, 14 improved CVaR and only 6 improved system energy.
Sensitivity to training seed remains.

## Local decision and assumptions

The [first check](../experiments/analysis/evaluate_energy_guard.py)
starts from the single prepared policy's choice. Only when the user has
at least two outstanding tasks and predicts a CPU stall for that choice
can it redirect. Alternatives must have zero forecast CPU stall, fit
the remaining deadline including the local query allowance, and have
finite estimated energy no greater than that of the initial choice.
The original QR-CVaR scores rank the surviving alternatives on the
existing views. If none qualify the user keeps the original choice.
No Greedy actions, live scheduler state, other users' ledgers, future
load or extra network enter this decision.

For input and result sizes divided by their cached rates, let `u,d`
be the continuous upload and download times in seconds. With current
user transmit power `p` in W, cycles `C`, effective frequency `f` in Hz
and `k = 1e-28`, the standalone estimate in J is

```text
E = (p + 0.5) u + (P + 0.5) d + k C f²
```

The public scenario limits user TX to 1 W, receiving power is 0.5 W,
and destination TX power `P` is 1 W for SV or 10 W for MEC. The SV
uses advertised available CPU. The MEC uses the prepared idle estimate
from its snapshot. The forecast covers one prospective attempt. Prior
query costs are sunk. Future collisions, failures, retries and fallback
are unknown. Actual energy uses the complete activity records.

The [second check](../experiments/analysis/overlap_guard.py) approximates
the MEC's two concurrent service slots. Convert estimated MEC CPU delay
`W` in seconds after upload to one equivalent incumbent of `B = f_M W`
cycles at the estimated available MEC rate `f_M`. With `L = min(C, B)`,
the estimated joint energy in joules is

```text
SV route    E + k B f_M²
MEC route   E + k B f_M² − 2 k L (f_M² − (f_M / 2)²)
```

Each of the two jobs gets half the clock for its overlapping cycles.
The remaining cycles use the full rate. This approximates the dynamic
CPU model and assumes no new arrivals during that service. Predicted
delay is a proxy for residual work. It cannot guarantee an energy
saving on the realized trajectory.

Only eligibility changed. Cost v2, reward, weights 0.60/0.25/0.15,
training risk weight 0.50, evaluation risk weight 0.25, CVaR level 0.90,
EDF and absence of a deadline surcharge remain unchanged. Each user
chooses one MEC or one eligible SV, with whole-task MEC recovery.
MEC supplies information. No local or partial offloading is introduced.

## Uncertainty and acceptance

The [secondary energy analysis](../experiments/analysis/guard_energy_intervals.py)
uses 4,000 matched case resamples per high-load cohort, RNG seed
20261220. Each draw keeps all policies and seeds together, recomputes
each ratio of totals with its own denominator, averages across the five
seeds and then across the three cohorts. The 95% percentile intervals
condition on these fitted models and previously examined cases. They
exclude variation from retraining, physical calibration and policy
selection.

| Sharing estimate minus comparison | Difference, mJ | 95% case interval, mJ |
| --- | ---: | ---: |
| Original online | +0.0040 | [−0.0145, +0.0223] |
| Queue screen | −0.1201 | [−0.1451, −0.0947] |
| Standalone estimate | −0.1186 | [−0.1380, −0.0994] |

[Per-cohort estimates and input identities](guard_energy_intervals_20261220.json)
include both signs of the energy change against online. Crossing zero
does not establish equivalence or override the original empirical
non-increase rule. The [cost and workload intervals](overlap_guard_full_paired_intervals_20261220.csv)
also keep paired cases together. The reductions in high-load mean
episode cost versus online were 0.351, 0.372 and 0.342 in A, B and C.

The [standalone](energy_guard_summary_20261220.json) and
[sharing-aware](overlap_guard_summary_20261220.json) pilots each used
600 new high-load rollouts. Only the sharing estimate continued to
the remaining 856 cases for a full regression check. The
[combined report](overlap_guard_full_summary_20261220.json) reuses the
600 sharing pilot outcomes and adds 4,280 runs, for 4,880 total.
It includes all 448 A, 448 B and 80 C cases, with every original
control and all five fixed references. Do not add the pilot to the
combined report a second time.

Keep the [existing decision rule](paired_sampling_20261220.md).
Require lower high-load cost, CVaR and MEC share dispersion (range and
sample SD) in each cohort, lower system energy than Greedy there, and
no increases in nominal cost or CVaR. Preserve previous wins against
all five references on cost, tail and both energies and against Greedy
on timeliness and workload. Across all cases keep total and 150 ms late
counts at or below online. Across high-load cohorts also keep mean MEC
work and system energy per timely result at or below online.

## Combined validation results

The [reference comparisons](overlap_guard_full_references_20261220.csv)
contain 14 distinct profiles in 30 cohort and profile pairs. A and B
include all 14, while C covers nominal and high load. Each win refers
to the mean across the five fitted models on a matched group of cases.

| Metric | Better than Greedy | Better than all five fixed references |
| --- | ---: | ---: |
| Mean episode cost | 30/30 | 30/30 |
| Mean seed CVaR | 30/30 | 26/30 |
| System energy per timely result | 30/30 | 30/30 |
| Vehicle energy per timely result | 0/30 | 0/30 |
| MEC workload share | 30/30 | 0/30 |
| Deadline compliance | 23/30 | 13/30 |

Deadline compliance tied Greedy in five groups. Both losses were on
`sv_bursty_severe`, in A and B. Uniform random had lower CVaR in A and
C under high load and in A under `uniform_matched_arrivals`. Always V2V
had lower CVaR in B under `uniform_matched_arrivals`. The [earlier
queue screen](paired_sampling_20261220.md) beat all five on CVaR in
28 groups. The sharing check retained all required advantages of
the **original online** controls.

Relative to online, [mean cost](overlap_guard_full_means_20261220.csv)
fell in 29 groups. The one increase was 4.13655 to 4.13849 in B on
`sv_bursty_severe`. Both nominal cost and nominal CVaR fell in each
cohort. Mean seed CVaR fell in 23 groups and system energy fell in 21.
Across all [model outcomes](overlap_guard_full_members_20261220.csv),
late counts fell from 220 to 210 of 122,385 task executions. Late
150 ms tasks fell from 97 to 84 of 12,400. The queue screen alone had
124 and 73 misses respectively. [Paired changes](overlap_guard_full_changes_20261220.csv)
show 72 rescues and 62 newly late results against online. [Seed
dispersion](overlap_guard_full_dispersion_20261220.csv) and mean MEC
work passed the high-load criteria. The single failed check is the
0.0677% increase in high-load system energy relative to online.
These validation comparisons cannot establish held-out superiority.

## Before main Colab training

Keep the current online checkpoints read-only. The next decision is
whether a queue redirect can protect both deadline and total energy.
A focused follow-up would require the projected **end-to-end** receipt
time of a sharing-aware redirect to be no later than the original
projection. The current zero-stall condition can admit a route with a
slower radio link. This is a hypothesis, with no measured improvement
claimed. Check the same high-load criteria before extending another run.
Avoid tuning the tolerance, discarding seeds or silently replacing the
queue-screen results.

Before freezing a policy, retain the exact primary and secondary
metrics and review all regressions. Lock the actor and observation
schema, reference rules, seeds, training budget, hardware assumptions
and disjoint data splits in a new protocol. Hash the exact policy
wrapper along with the source, then verify parity with the local
actor, Drive checkpoint recovery and export on a short independent
Colab run. Notify the user before starting the main run. No main
package or launch follows from this development comparison.

## Reproduction

Use the original CPU environment and immutable archives described in
the [queue experiment](paired_sampling_20261220.md). Each command takes
a fresh output location. The resampling command also reads the prior
queue pilot. These drivers use development data only. The aggregate
files use the prefix `overlap_guard_full_`. The shorter prefixes
`energy_guard_` and `overlap_guard_` refer to the two high-load pilots.
Each summary supplies the table digests and run identities.

```powershell
$env:PYTHONPATH = "src;tests"
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.evaluate_energy_guard --output reports/new-direct --workers 5
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.summarize_energy_guard --source reports/new-direct --output reports/new-direct-summary
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.overlap_guard --output reports/new-shared --workers 5
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.summarize_overlap_guard --source reports/new-shared --output reports/new-shared-summary
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.overlap_guard --output reports/new-shared-other --workers 5 --remaining
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.summarize_overlap_guard --source reports/new-shared --output reports/new-shared-full --remaining reports/new-shared-other
.\.venv\Scripts\python.exe -B -u -m experiments.analysis.guard_energy_intervals --screen reports/queue-screen-pilot-v1-20261220 --standalone reports/new-direct --shared reports/new-shared --output reports/new-energy-intervals.json
.\.venv\Scripts\python.exe -B -m unittest test_energy_guard
```

[Tests](../tests/test_energy_guard.py) cover units, zero and partial
overlap, eligibility and score masking, paired denominators, all
control rows, membership, late counts and published table hashes.
To use the experimental policy with the same local history and receipt
handling as the queue driver, wrap one existing prepared actor.

```python
from experiments.analysis.overlap_guard import OverlapGuard

actor = OverlapGuard(prepared_policy)
destination = actor.act(raw_observation, own_history, own_queue, now_s)
```
