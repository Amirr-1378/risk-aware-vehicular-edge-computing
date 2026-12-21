# Frozen candidate and prospective Colab protocol v1

## Decision and scope

Freeze the sharing-aware, single-network QR-DQN + CVaR policy at
[48cb81d](https://github.com/Amirr-1378/risk-aware-vehicular-edge-computing/commit/48cb81dc1a68112da8c3397e3a079d2e52038a53)
as the candidate for independent replication. This selects the algorithm
and training recipe. The five development fits stay archived. No one
checkpoint represents the method. The library default remains unchanged.

[Development evidence](energy_guard_20261220.md) includes lower mean
episode cost and lower modeled system energy per timely result than
the five fixed references in all 30 cohort and profile pairs. It also
includes two deadline losses against Greedy under severe SV bursts,
four groups without the best CVaR, higher vehicle-only energy than
Greedy and persistent seed variation. High-load system energy per
timely result exceeded the original online policy by 0.0040 mJ
(+0.0677%). Its original non-increase check failed. The paired
interval crossing zero did not establish equivalence. This freeze
leaves that failure in the record and retains the same threshold.
The [receipt-time experiment](receipt_guard_20261220.md) stays separate
because it raised short-task misses and lost part of the stability gain.

The study uses synthetic parameters and simulated active energy.
It cannot establish real-vehicle safety, calibrated equipment power
or performance on the unopened test split. The notebook runs setup
and an optional independent rehearsal only. No main training or
held-out evaluation has started.

## Identity and scientific contract

The [machine-readable plan](../experiments/colab_main/protocol_v1.json)
has canonical JSON SHA-256
`22544dee994529ee77434318e219fda309360bf30dee46938b0de5cec418fffb`.
The [plan loader](../experiments/colab_main/protocol.py) checks the
legacy source digest plus the exact energy, queue and sharing modules
and both scenario and learning configurations. The source ZIP binds
the entire archived Python payload and the separate rehearsal driver.
[Readiness evidence](colab_candidate_readiness_20261221.json) records
the individual hashes. A ZIP byte hash is distinct from a canonical
protocol hash. Any change to the scientific contract requires a new
revision and new output location.

- Individual User Vehicles choose a whole task's destination from one
  MEC and eligible SVs. MEC supplies information, offers computation
  and accepts fallback. No local execution, partial offloading, central
  assignment, ensemble or Greedy intervention.
- Use the existing cost v2 with weights 0.60, 0.25 and 0.15, individual
  reward equal to negative cost, EDF and no manual priority or deadline
  penalty. Preserve the 10 ms slot, 100 ms information lifetime,
  three users, four SV slots, user energy budgets and 150/300/600 ms
  deadline classes. High load changes each user's arrivals from 3 to
  12 tasks/s while background MEC utilization remains 10%.
- Train `SharedDeadlineAgent` with schema 11 projected slack, log-SNR,
  issued-task history, independent replay and nominal scenes only.
  Use 51 quantiles, CVaR level 0.90, training risk weight 0.50,
  epsilon decaying from 1 to 0.05 over 1,000 training slots, a 2,048
  transition replay, 16 samples per update, warmup at 32 transitions
  and target synchronization every 50 updates. The complete optimizer
  settings are in the plan. Drain every episode and check cost and
  task conservation.
- At inference use final online weights, epsilon zero and risk weight
  0.25. Derive congestion limits from that model's retained replay.
  Wrap one prepared local-wait policy with
  [OverlapGuard](../experiments/analysis/overlap_guard.py).
  The network ranks routes surviving the original queue, deadline
  and two-job energy checks. The extra receipt-time ceiling is absent.
  Preserve the training configuration when constructing inference views.

## Prospective runs

The five fresh initialization seeds are 176749, 445928, 592980,
343852 and 934748. Preserve every fitted model and every outcome,
including negative results. No early stopping, checkpoint selection,
seed replacement, hyperparameter search or inference-weight adjustment.
Only the final episode-500 online snapshot enters evaluation.
Use CPU, one Torch thread and deterministic algorithms. Record exact
runtime, source and protocol identities before every run. Plan a
durable checkpoint after each ten completed episodes. Recover only
from a verified boundary with an identical runtime and configuration.

| Stage | Design | Planned executions |
| --- | --- | ---: |
| Training | Five independent fits, 500 nominal episodes per fit | 2,500 |
| Candidate | Five final fits on 14 profiles × 40 cases | 2,800 |
| Local-wait control | Same fits and inputs, no optional sharing redirect | 2,800 |
| Fixed policies | Five references, once per matched case | 2,800 |
| Total | No rehearsal or held-out test credit | 10,900 |

The primary comparison is against Greedy Lowest Compute Load.
Keep Always MEC, Always V2V, Minimum Estimated Latency and Uniform
Random. All five references use the same observable information and
feasibility rules. Report the same-model local-wait control separately
to isolate the optional redirect. Run each fixed policy once per case.
Do not count its reuse across model seeds as independent evidence.

Use `streams(stage, index)` from the plan with master 20261221.
The new simulation keys occupy a separate integer namespace above the
legacy 63-bit keys. Training uses the same 500 external scene and
channel keys across fits. The 560 prospective evaluation cases are
independent of smoke, prior development and training input streams.
Every family reuses its four named keys at an index across related
profiles. Pair methods by family, profile and case index. The three
families are the ten base and SV-load profiles, the two blockage
profiles and the two arrival timing profiles listed in the plan.
Follow the existing scene generation, server-load, blockage and
arrival-pair functions. Use the same external workload, device motion,
wireless sample paths and policy seeds across paired comparisons.
Each rollout constructs fresh queues and keeps its own endogenous
congestion, retry and fallback histories. Retain all task IDs, input
digests and arrival traces. A missing or corrupt case makes the run
incomplete. Resume that same case with the same keys.

## Analysis fixed before execution

1. **Primary outcome.** Use mean total episode cost in nominal traffic.
   Average cases within each fitted model then give the five means
   equal weight. Report candidate minus Greedy. Declare evidence for
   lower nominal cost only if the upper 95% paired interval endpoint
   is below zero and the mean of per-model upper CVaR(0.90) values
   does not exceed Greedy's. Otherwise report the estimate and
   uncertainty without claiming an established advantage.
2. **Tail and secondary outcomes.** Compute CVaR separately per fit
   on the four largest episode costs out of 40. Keep the low tail
   sample count visible. Include counts of all arrivals, timely
   results, late results by deadline class, fallback fraction and
   episode mean MEC share of completed CPU cycles in nonempty episodes.
   Report every profile and seed, plus range and sample SD across
   seeds. Avoid pooling different profiles into the primary estimate.
3. **Energy.** Calculate both total vehicle joules and modeled system
   joules per result returned by its deadline, including equality.
   Each ratio uses summed energy from all work, including query,
   unsuccessful attempts, fallback and late tasks, divided by that
   policy's total timely results. Mark zero-denominator estimates
   undefined and report the count. Use the archived matched MEC
   model, including shared CPU allocations and control traffic.
   Both measures are supplementary. Server idle power and physical
   inference energy are outside the current model.
4. **Uncertainty.** Use 4,000 paired percentile resamples with RNG seed
   20261221. Independently sample five seed indices and 40 case indices
   with replacement. Share indices across paired arms and cases within
   a profile family. Replicate the fixed-policy comparison only along
   the case dimension. Recompute CVaR and ratios inside each draw.
   Report 2.5% and 97.5% percentiles. Treat secondary contrasts as
   descriptive and retain every loss and tie.
5. **Preservation checks.** Against the same-model control require
   non-increasing nominal mean cost and CVaR, lower high-load cost,
   CVaR and across-seed range and sample SD of MEC work, non-increasing
   high-load mean work and system energy per timely result, and
   non-increasing total and 150 ms late counts. Retain lower high-load
   system energy than Greedy. Check all control wins against each
   reference on cost, CVaR and both energies, plus work and timeliness
   wins against Greedy. Report each failed check independently of the
   primary comparison. No post hoc relaxation or automatic promotion.

## Handoff sequence

1. Follow the [Persian guide](../notebooks/main_candidate_fa.md).
   Execute code cells 1 and 2 only. Verify the protocol identity,
   planned counts and runtime. All optional cells default to off.
2. After reviewing the output, use cells 3–6 to mount Drive, save two
   smoke episodes, resume through episode four and verify the exported
   archive. The smoke seed is 607094. Its four episodes are repeated
   uninterrupted for equality checks. Two independent probe scenes
   exercise candidate, control and all five references, totaling
   14 probe executions. No rehearsal record contributes to research
   estimates.
3. Check actual Colab results and Drive recovery, review calibration
   assumptions, and prepare the separate main execution driver and
   a new run directory. Notify Amir before the first main run.
   Preserve previous archives. The legacy held-out test split
   remains closed.

The [local replay audit](../notebooks/verify_main_candidate.py) uses
index zero of the historical fresh validation cohort in all 14
profiles for each of the five historical seeds. It matched 1,535
dispatches including 27 redirects in 70 trajectories with exact
terminal records. This is a parity check on archived input. Actual
Colab and Drive behavior still requires the remote rehearsal.

Rebuild in an unused directory from a checkout containing the pinned
Git object and the handoff files.

```powershell
$env:PYTHONPATH = "src;tests"
.\.venv\Scripts\python.exe -B -m notebooks.prepare_main_colab --output artifacts/new-candidate
.\.venv\Scripts\python.exe -B -m experiments.colab_main.rehearsal plan
.\.venv\Scripts\python.exe -B -m unittest test_colab_main_candidate
.\.venv\Scripts\python.exe -B -m notebooks.verify_main_candidate --archive-root reports
```

The last command needs the original private development journals and
checkpoints. The Colab handoff excludes these local records.
