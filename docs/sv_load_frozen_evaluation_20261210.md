# Frozen-model evaluation under SV self-load

The approved development protocol uses 40 new validation cases in each of
ten profiles. It evaluates all twelve final 500-episode own-context study
checkpoints and the five existing fixed policies. Each case runs all 17
methods, for 4,800 model rollouts and 2,000 fixed-policy rollouts. Evaluation
uses epsilon zero. The test split is closed. Main training is a separate
milestone.

The [verified results](sv_load_frozen_results_20261210.md) include all
400 paired cases and the diagnosis of the cost gap with greedy.

The frozen design is in [sv_load_protocol.py](../experiments/sv_load_protocol.py).
[The checkpoint inventory](../experiments/configs/sv_load_v1_checkpoints.json)
pins the original producer, the twelve source journals, checkpoint bytes
and online-model fingerprints. The evaluator records its own scientific
source and runtime beside those producer identities. The completed study
and its [results](own_context_results_20261206.md) remain historical evidence.

## Physical design

The original four profiles retain their physical settings and gain a fresh
validation cohort in this experiment. **`high_load` is higher User Vehicle
task arrival intensity**, 12 instead of 3 tasks/s per user. MEC background
utilization is 10% in both. Actual MEC queue and workload depend on routing.
SV self-load is a separate fraction of nominal CPU, with an additional 5%
reserved. It reduces service capacity before scheduling offloaded tasks.

| Profile | SV self-load |
| --- | --- |
| `sv_bursty_moderate` | Each SV's 10–30% base plus 30 percentage points during a burst |
| `sv_bursty_severe` | Same states and base plus 55 percentage points during a burst |
| `sv_constant_matched_moderate` | Base plus 7.5 percentage points at every slot |
| `sv_constant_matched_severe` | Base plus 13.75 percentage points at every slot |
| `sv_busy_start_moderate` | Two of four SVs start at 60–70%, with the others at base |
| `sv_busy_start_severe` | The same two SVs start at 75–85%, with the others at base |

Bursty load uses independent two-state Markov streams per SV, starting at
stationarity. Each 10 ms boundary transitions from low to high with
probability 1/60 and high to low with probability 1/20. Expected high and low
runs last 200 and 600 ms. The high-state fraction is 25%. Static controls
match expected mean, and a finite realization may differ. The two
busy-start servers are drawn uniformly without replacement. Both severity
levels share the subset and SV-specific hold durations sampled uniformly
from 30 to 60 slots inclusive. Recovery to the original base is linear over
20 more slots. At reset, offloaded queues and allocations are empty. All
levels leave at least 10% of nominal CPU for serving offloaded tasks. The
levels are synthetic stress settings.

Each validation index has independently derived scenario, radio, random
policy and SV-load seeds. The SV path extends to the episode slot limit,
including service after arrivals close. All methods use the same path,
task trace, mobility and named channel streams for the case. Queues,
allocations and service outcomes vary with their decisions. Across the six
additional profiles, the exogenous scene is paired with nominal by index.

## Observations and verification

The environment applies load before the slot's snapshot and reconciles
carried CPU allocations. Normal EDF scheduling then uses the new service
capacity. Already delivered snapshots remain frozen through their original
lifetime. The actor interface and both encoder signatures are historical.
Ground-truth service capacity and telemetry are recorded outside the policy
input, after the action is selected. Each user selects independently, MEC
supplies cached information, and interrupted V2V retains the existing MEC
fallback semantics.

The scenario tests cover transitions and durations, matched load profiles,
source-of-load separation, positive service, active-work accounting, cache
isolation, deterministic case pairing and the unchanged constant-load
path. Evaluation tests cover complete task records, window accounting
and immutable publication of case evidence. Ninety-five focused scenario,
environment, queueing, baseline and adapter tests passed. A read-only
integrity scan also matched all 1,886 paths in the prior result inventory.
The historical Colab handoff tests simulate its pinned producer identity
when exercising mocked workflows. Their clean-process tests still verify the
real archived bundle and the production source guard remains in effect.

## Evaluation outputs

Each completed case is published as one checksummed file in a fresh run
directory. A case contains all methods, phase latency and mobile-energy
ledgers, interruptions, initial/final route, snapshot age, candidate count,
and selected CPU estimates. A single writer can resume an interrupted run
under its original source, runtime and protocol identity. Published cases
are verified before being reused. The summary is produced after all 400
cases are present. The original source sessions are verified before and
after evaluation.

The collector retains the original nominal own-minus-zero QR-CVaR
mean-cost endpoint and model-level CVaR guard. It reports per-seed values
and seed mean/sample SD for mean cost, CVaR at 0.9, modeled vehicle energy
per on-time result, deadline compliance and final MEC CPU-workload share.
The energy metric is the ratio of totals within each method/profile/seed.
Undefined denominators remain in the output. The additional analyses
compare each model with shared combined-cost greedy, and measure how that
gap changes under bursty load versus the mean-matched controls and
busy-start versus nominal. Arrival windows [0, 30), [30, 80) and [80, 200)
retain early-service outcomes separately. No seed, scenario or budget is
selected according to its results.

Run from the repository on a local NTFS volume using the previously
verified study view as input.

```powershell
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe -m experiments.run_sv_load_evaluation --plan
.\.venv\Scripts\python.exe -m experiments.run_sv_load_evaluation --evaluate --checkpoint-root reports/colab-own-context-results-bc5c7ff-20261206/read-only-collection-view --output reports/sv-load-frozen-development-v1-20261210 --workers 6
```

Protocol SHA256 for this run is
`d852299a8234515b6a80d8e690fdf7dabc47b4fd448432129a6c8aee13168ee8`.
The run contract, executed case files and final collection report belong in
the independent output directory above.

The follow-up ledger audit in `reports/sv-load-diagnostics-20261210/` waits
for the completed summary before producing comparisons. It reconciles
task-level delay components, mobile energy, MEC charges, deadline flags and
cost risk to the frozen report. A separate cache-age diagnostic distinguishes
changes in the selected SV's external demand from changes in free capacity.
Routing strata describe paired task outcomes under the two policies.

## Next hypothesis after the frozen comparison

Use the matched cases to separate slow or stale SV estimates, EDF queue
waiting, and excess direct MEC selection. If stale CPU dominates, evaluate a
small versioned observation experiment with reported service capacity before
offload allocation and its change across two received snapshots. Give a
history-aware greedy comparator the same received information. If the main
gap is initial route ranking even with fresh snapshots, a stronger candidate
is a QR-DQN + CVaR variant that uses greedy's cached immediate-cost
estimate as a reference and learns the residual downstream cost
distribution. That is a separate method experiment with fresh models under
a declared protocol. Compare both against the unchanged greedy reference
using cost, tail cost, deadline compliance and workload before claiming a
system-level improvement. Vehicle-energy improvements remain supplementary.
