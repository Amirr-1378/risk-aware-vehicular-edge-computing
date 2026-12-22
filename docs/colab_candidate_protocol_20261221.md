# Frozen Colab candidate v1 and six-outcome reporting plan v2

## Decision and scope

Freeze the sharing-aware, single-network QR-DQN + CVaR policy at
[48cb81d](https://github.com/Amirr-1378/risk-aware-vehicular-edge-computing/commit/48cb81dc1a68112da8c3397e3a079d2e52038a53)
as the candidate for independent replication. This selects the algorithm
and training recipe. The five development fits stay archived. No one
checkpoint represents the method. The library default remains unchanged.

[Development comparisons](overlap_guard_six_metrics/means.csv) include lower mean
episode cost and lower modeled system energy per timely result than
the five fixed references in all 30 cohort and profile pairs. They also
include two deadline losses against Greedy under severe SV bursts and
four groups without the best CVaR. High-load system energy per
timely result exceeded the original online policy by 0.0040 mJ
(+0.0677%). Its original non-increase check failed. The paired
interval crossing zero did not establish equivalence. This freeze
leaves that failure in the record and retains the same threshold.
The [development audit](energy_guard_20261220.md) and
[receipt-time experiment](receipt_guard_20261220.md) stay archived.

The study uses synthetic parameters and simulated active energy.
It cannot establish real-vehicle safety, calibrated equipment power
or performance on the unopened test split. The original notebook
is reserved for rehearsal. Use the [main execution](#main-execution)
bundle for the prospective study. No main training or held-out
evaluation has started.

## Identity and scientific contract

The [base plan for the rehearsal](../experiments/colab_main/protocol_v1.json)
has canonical JSON SHA-256
`22544dee994529ee77434318e219fda309360bf30dee46938b0de5cec418fffb`.
The [plan loader](../experiments/colab_main/protocol.py) checks the
legacy source digest plus the exact energy, queue and sharing modules
and both scenario and learning configurations. The source ZIP binds
the entire archived Python payload and the separate rehearsal driver.

For study reporting use [verified_study_plan()](../experiments/colab_main/reporting.py).
The [reporting contract](../experiments/colab_main/reporting_v2.json)
supersedes the v1 supplemental list before the first study run.
Its canonical SHA-256 is
`2d7b1a8c359aec9458e4db274b4e2df3b95890c236db5779bc89fb4f335a81f1`.
Record both identities. Continue to generate inputs with the original
`overlap-colab-v1` seed namespace. The archived technical rehearsal
has no study comparison table and needs no replacement.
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

## Six comparison outcomes

Use the same six columns for every reference, control and candidate.
Compute each outcome per profile and fitted seed, then average the
five estimates equally. Retain all seeds separately. Evaluate a fixed
policy once per case. Cohort, profile, method and seed identify rows.
Retain raw accounting and technical logs for reproducibility only.

| Outcome | Definition within a profile and fit | Preferred direction |
| --- | --- | --- |
| Mean cost | Mean total combined cost per episode using cost model v2 | Lower |
| Cost CVaR(0.90) | Mean of the four largest episode costs among 40 study cases | Lower |
| System J per timely result | Total vehicle and modeled MEC joules divided by all results received by the user at or before their deadline | Lower |
| Deadline compliance (%) | 100 × timely results / all arrived tasks | Higher |
| MEC workload share (%) | 100 × mean fraction of completed CPU cycles processed at MEC across nonempty episodes, including fallback work | Lower with response quality preserved |
| Fallback to MEC (%) | 100 × tasks transferred to MEC after a route problem / all arrived tasks, excluding direct MEC choices from the numerator | Context dependent, usually lower |

Include queries, unsuccessful attempts, fallback and late work in the
energy numerator. Use the matched active MEC model with shared CPU
allocations and control traffic. Server idle power and physical inference
energy remain outside the model. Sum energy and task counts across cases
before dividing. Mark any zero-denominator ratio undefined, preserve
the row and propagate undefined values through seed averaging.

## Analysis fixed before execution

1. **Primary outcome.** Use mean total episode cost in nominal traffic.
   Average cases within each fitted model then give the five means
   equal weight. Report candidate minus Greedy. Declare evidence for
   lower nominal cost only if the upper 95% paired interval endpoint
   is below zero and the mean of per-model upper CVaR(0.90) values
   does not exceed Greedy's. Otherwise report the estimate and
   uncertainty without claiming an established advantage.
2. **Uncertainty.** Use 4,000 paired percentile resamples with RNG seed
   20261221. Independently sample five seed indices and 40 case indices
   with replacement. Share indices across paired arms and cases within
   a profile family. Replicate the fixed-policy comparison only along
   the case dimension. Recompute CVaR and ratios inside each draw.
   Report 2.5% and 97.5% percentiles. Treat secondary contrasts as
   descriptive and retain every loss and tie.
3. **Preservation checks.** Against the same-model control require
   non-increasing nominal mean cost and CVaR, lower high-load cost,
   lower high-load CVaR, non-increasing high-load MEC workload share
   and system energy per timely result, and non-decreasing high-load
   deadline compliance. Retain lower high-load
   system energy than Greedy. Check all control wins against each
   reference on cost, CVaR and system energy, plus work and timeliness
   wins against Greedy. Interpret fallback in the context of timely
   delivery. The six outcomes govern prospective comparisons only.
   Earlier pass and fail decisions remain unchanged.

## Rehearsal handoff history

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
3. Keep the verified rehearsal and the main execution in separate
   directories. Notify Amir before the first main run. Preserve
   previous archives. The legacy held-out test split remains closed.

The [local replay audit](../notebooks/verify_main_candidate.py) uses
index zero of the historical fresh validation cohort in all 14
profiles for each of the five historical seeds. It matched 1,535
dispatches including 27 redirects in 70 trajectories with exact
terminal records. This is a parity check on archived input. The
[Colab rehearsal](../experiments/README.md#colab-rehearsal-evidence)
also verified Drive recovery and uninterrupted execution parity.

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

## Main execution

The [study notebook builder](../notebooks/prepare_study.py) creates
`colab_main_overlap_v1.ipynb` and `main_source.zip` for the separate
`overlap-main-v1` execution. The original smoke bundle remains archived.
The [release manifest](colab_main_manifest_v1.json) records the verified
file hashes. The study plan digest is
`f275cc5a78b608f72a8cf24c1090369ad2a1370d53a3b3e799c2284cb862d9da`.
The numeric settings, input namespaces, six outcomes and fixed final
budget follow the plan above. The original laptop build reproduced all
file hashes on a second build. ZIP bytes may depend on tooling, so use
the original pair throughout the study.

- Cells 1 and 2 verify the ZIP, extract in a temporary directory, check
  the CPU runtime and print the plan. They do not inspect Drive progress.
  The remote plan still needs review. Cell 3 connects Drive. Use a single
  writer in `risk-aware-v2x/overlap-main-v1-050141d01f4c62ec` under MyDrive.
- Cell 4 requires an explicit training switch and typed confirmation.
  [Training](../experiments/colab_main/training.py) saves the complete
  agent, optimizer, replay and exploration state every ten episodes.
  A linked JSON marker commits the block only after checkpoint read-back.
  The target is cumulative. A repeat at an already saved boundary returns
  the latest committed step. An interrupted block can be recomputed.
  Stop on a changed session, broken chain or damaged checkpoint.
- Cell 5 requires all five final fits. Each [paired case](../experiments/colab_main/cases.py)
  records exogenous input fingerprints, arrival slots, task IDs, decisions,
  outcome records and infrastructure activity for 15 rollouts. A case
  commits only after every method finishes. Resume from the first
  uncommitted case. The evaluation binds both online model and checkpoint
  hashes because replay contributes to inference.
- Cell 6 verifies the journals and regenerates case inputs before
  [reporting](../experiments/colab_main/results.py). The export includes
  final checkpoints, training markers, paired records, a summary, file
  checksums and three CSVs. Intermediate checkpoints remain on Drive.
  The expected table sizes are 98 overall rows, 140 fitted-model rows
  and 504 paired contrasts. The paired table gives candidate minus
  comparator. Percentage differences use percentage points. Undefined
  ratios or intervals remain blank. Any undefined bootstrap draw leaves
  the corresponding interval undefined.

Local validation used the independent smoke seed, probe scenes and
artificial rows, including a full-size test of all 4,000 paired draws.
No study fit, prospective rollout or legacy test case contributed to
these checks. No performance inference follows from this validation.
