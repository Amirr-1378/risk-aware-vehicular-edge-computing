# Supplementary vehicle energy per on-time result

Added on 2026-11-30 at Amir's request, before preparing the new own-context
Colab bundle. This is a supplementary endpoint, alongside deadline compliance
and MEC workload. It does not change cost model 2, rewards, weights, CVaR,
the greedy rule, budgets, or the primary experiment/selection criterion.

## Definition and units

For a full-drain physical episode, let `E_mobile` be the sum of all task
energy ledgers, in joules. Let `N_on_time` count tasks whose complete result
has reached its User Vehicle at or before `arrival_time_s + deadline_s`.
The supplementary metric is:

```text
vehicle_energy_per_on_time_result = E_mobile / N_on_time  [J/on-time task]
N_on_time = completed_tasks - deadline_misses             [tasks]
deadline_compliance = N_on_time / arrived_tasks            [fraction]
```

CPU completion alone does not count as successful delivery. Exact equality
with the deadline counts as on time. A MEC fallback result counts if it
arrives on time. All arrived tasks must finish and all queries drain before
these terminal metrics are accepted; partial runs cannot use the difference
of completion and miss counts as an on-time count.

The numerator includes **all** modeled User Vehicle and Server Vehicle energy:
query building, request transmission, waiting and response reception; task
transmission/reception, waiting and SV computation; retained interrupted V2V
attempts; and the mobile part of MEC fallback. Energy spent on tasks delivered
late is retained through their eventual completion. Energy is neither cut off
at the deadline nor restricted to tasks in the denominator. Query energy is
charged once to its triggering task; moving an interrupted attempt into its
retained bucket does not charge it again.

This is total **task-attributable modeled vehicle energy**, rather than all
battery use by a physical car. The existing energy model excludes MEC
infrastructure, traction, unmodeled leakage and unrelated background work.
No new energy component is invented for this metric.

If `N_on_time == 0`, report JSON `null` and
`ratio_status="undefined-no-on-time-task"`, together with total energy,
arrived/completed/missed/on-time counts and deadline compliance. This applies
even if energy is zero. The row is retained, never treated as zero energy per
successful task, silently dropped or ranked as a win. An empty episode also
has null compliance and workload fractions. Missing data, invalid counts,
negative/nonfinite energy and incomplete drain fail explicitly.

## Aggregation and paired reporting

For each fixed model, training budget and scenario profile, compute **sum of
episode energy / sum of episode on-time counts**. This is not the arithmetic
mean of episode ratios. An episode with no on-time result still contributes
all of its energy. Per-episode rows, including undefined values, remain in
the JSON report. Episodes with no offered tasks stay in the recorded cohort.

Retain every algorithm, representation/context arm, training seed, profile
and declared evaluation budget. Compare each model with the unchanged
combined-cost greedy on the same scenario IDs/fingerprints. Fixed-policy
references appear once per policy/profile; reusing them for comparisons does
not create extra physical episodes or independent seed samples.

Across training seeds, display the arithmetic mean and sample SD of the
separate model statistics, conditional on the shared traces. Do not pool seed
or profile denominators. If any seed statistic is undefined, its group's
energy mean and SD are null and all seed values remain visible. Deadline
and MEC statistics may still be defined and remain separately reported.
No favorable seed, scenario or checkpoint is selected.

Report this metric together with:

- deadline compliance, task weighted within each model/profile;
- mean final-MEC completed CPU-workload fraction across nonempty episodes;
- direct-MEC and fallback task fractions, task weighted.

The MEC quantity includes tasks whose final executor is MEC after fallback.
It is the existing normalized workload-share diagnostic, **not absolute MEC
CPU cycles, queue occupancy, capacity utilization or energy**. Archived
terminal metrics lack absolute total CPU-cycle denominators; they cannot
establish a pooled workload share. Direct-MEC/fallback task fractions also
describe routing and are not substituted for CPU work.

Lower energy per on-time result alone does not establish a better deadline
rate, less MEC work, lower combined cost, or superiority of the method.
Report the tradeoffs together. This endpoint is not a reward, a risk target,
a new primary endpoint or grounds for extending training until a win appears.

## Existing data and preservation of producer identity

The required fields are already produced by
[terminal_metrics](../src/risk_aware_v2x/environment/evaluation.py):
`mobile_energy_j`, `completed_tasks`, `arrived_tasks`, `deadline_misses`,
deadline fractions and MEC/SV workload fractions. The
[energy model](../src/risk_aware_v2x/models/energy.py) and
[task ledger](../src/risk_aware_v2x/environment/accounting.py) already retain
query and interrupted-attempt energy. Both the old budget-study driver and
the new own-context driver save these full-drain metrics. Task-level result
timestamps/energy buckets are not needed to recompute this aggregate; they
are tested against live ledger fixtures rather than claimed as archived data.

The generic [metric module](../experiments/deadline_energy_metrics.py) works
on those records without constructing a simulator or learner. A separate
[historical-grid report](../experiments/report_deadline_energy.py) first
uses the unchanged budget collector to verify all declared chains/references,
then reads raw validation records, checks input hashes again and writes a
fresh report outside the input study. It deserializes no checkpoint, runs no
trajectory and never edits a session or reference report.

```text
python -m experiments.report_deadline_energy --study-dir PATH_TO_COMPLETE_BUDGET_GRID --output-dir reports/NEW-deadline-energy
```

The CLI accepts the existing budget protocol/scenario files via `--protocol`
and `--scenario-protocol`; it has no training, resume or test-access option.
An incomplete grid produces an error without writing a partial comparison or
dropping a missing seed. The generic functions are available for the future
own-context collector; this historical-grid CLI does not relabel own-context
sessions as legacy budget sessions. The separate
[own-context receiving/collection workflow](own_context_results_20261130.md)
now includes this metric in every complete model/reference summary. The new
Colab bundle remains pending.

The completed historical study retains its original producer source SHA
`2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6`
and recorded Linux runtime. Current auditor provenance is recorded separately.
The historical application is explicitly **post-hoc supplementary development
analysis**, not a preregistered primary finding or a new execution.

The own-context research study has not started in the recorded project
milestones. Its JSON protocol, primary nominal mean episode-cost criterion,
tail guard and final-only 500-episode budget remain byte-for-byte unchanged.
This supplementary reporting requirement is documented before its source
bundle is frozen. Adding analysis Python changes the *new workspace* source
fingerprint; it does not rewrite any archived producer identity or permit
resuming an older source with a different hash. Any external/current Colab
session must continue from its own immutable source bundle and exact runtime;
derive this metric later from its saved outputs. Never replace its source,
relax a resume guard or rerun it merely to add this column.

## Verification and results

[Formula and physical tests](../tests/test_deadline_energy_metrics.py) cover
ratio-of-totals weighting, zero denominators, empty/late episodes, malformed
inputs, shared-query attribution, both vehicle roles, retained partial V2V
attempts plus MEC recovery, CPU-finish versus result-delivery timing, and
positive results arriving exactly at their deadline.
[Report tests](../tests/test_deadline_energy_report.py) cover all grid rows,
undefined seed retention, unchanged input hashes/producer identity, exclusive
outputs, missing chains/references and prohibition of new trajectories or
checkpoint deserialization.

Verification on 2026-11-30 passed all **112 targeted tests**, including fifteen
new metric/report tests and regressions for terminal energy, simulator
transitions, diagnostics, historical collection and own-context sessions.
Only tiny software fixtures executed; the archived research cohort was read.

The [historical supplementary results](deadline_energy_results_20261130.md)
and complete row tables retain all twelve chains, three budgets, three seeds,
four profiles and five analytical policies. They supplement the original
[cost results](learning_budget_results_20261128.md); the original cost-based
conclusions and the main-training/held-out boundary remain unchanged.
