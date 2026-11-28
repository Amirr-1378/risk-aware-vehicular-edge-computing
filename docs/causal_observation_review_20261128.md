# Causal observation and return review 2026 11 28

Status: source review and eight executable information-boundary witnesses
completed. No controller, encoder, objective, physical model, configuration,
checkpoint or archived result changed. No research training/evaluation or
checkpoint loading occurred. Small deterministic environment fixtures ran
as unit tests only. This follows the [logged-return diagnostic](logged_training_return_results_20261128.md).

## What the vehicle actually receives

The source chain is `WirelessState.snapshot` -> received immutable
`MECSnapshot` -> `build_observation` -> `ObservationEncoder.encode` ->
`NeuralCostAgent.act`. The simulator provides a decision only after a valid
snapshot has arrived. All eligible users choose before admission/service of
that slot. MEC provides information; it does not assign user destinations.

| Information | Source and time | Network representation | What it does not reveal |
| --- | --- | --- | --- |
| Selected task size/work/deadline/energy budget | Own task at decision | Eight task features, dimensionless SI reference scaling | Other tasks' remote execution progress; future tasks |
| User battery, speed, heading, distance, TX fraction | Own current state; fixed known MEC position | Six own-state features, heading as sin/cos | Other users' private state/actions |
| Own waiting count and work | `UserVehicle.task_queue`; original required cycles of its members | `user.unassigned_count`, `user.unassigned_cycles` | Previously dispatched tasks still awaiting results |
| Cache and response ages, lifetime, record age | Current own clock minus received timestamps | Relative seconds/reference time, normalized age | A fresh measurement of a cached resource |
| MEC CPU/workload/bandwidth/rates | Frozen snapshot generation | Nine MEC features, including derived cached CPU fraction | Current MEC queue, resource usage or other admissions |
| Candidate vehicle CPU/workload/battery/link/contact | User-specific frozen server records | Fifteen features per server slot | Instantaneous fading, live queue, current position/availability |
| Query phase and remaining query time | Own query state | Six one-hots plus remaining-time feature | Query scheduling as an actor action |
| Destination mask | Cached record and fixed eligibility rules | Separate Boolean action mask | Guarantee of actual service/contact/completion on that SV |
| Task/user/server identifiers, generation timestamp | Diagnostic metadata/raw record | Excluded from neural values | A free neural absolute episode clock |
| Arrival horizon/future trace/other current actions | Simulator/protocol internals | Absent | Remaining future requests or batch coordination |

There are 36 global features and 15 per server: 96 values for the study's
four-server capacity. Linear v3 and log-SNR v4 share this information;
v4 changes only the SNR representation. IDs used for ownership/action-slot
resolution are not neural features. `task.remaining_cycles` concerns the
selected unassigned task, not unfinished work of previously offloaded tasks.

`mec.utilization` is specifically `1 - cached_available_cpu/cached_capacity`.
It is neither a live queue observation nor a measured time-average load.
Snapshot age can warn that information is old, but cannot tell the actor how
its contents actually changed. At eligible decision epochs, query status
is CACHE_VALID and remaining query time is zero: these query fields do not
give an extra refresh/query action. Their presence is preserved for schema
compatibility; no feature pruning was performed here.

Sources reviewed:

- [raw observation builder](../src/risk_aware_v2x/environment/observations.py);
- [snapshot construction](../src/risk_aware_v2x/environment/wireless.py);
- [vector schemas](../src/risk_aware_v2x/agents/encoding.py);
- [decision intervals and ownership accounting](../src/risk_aware_v2x/agents/transitions.py);
- [arrival, batch, completion and drain lifecycle](../src/risk_aware_v2x/environment/simulator.py).

## Executed witnesses and what they establish

The new [contract tests](../tests/test_causal_observation_contract.py) cover
both encoder variants where relevant.

1. **Absolute phase is not recoverable from these values in general.** Two
   valid stationary fixtures use the same eight-slot arrival horizon and
   .125-second slot. An otherwise identical task arriving at slot 0 or 4
   first receives a decision at slot 3 or 7. Every encoded value, mask and
   diagnostic owner/task identity is exactly equal, while time until the
   arrival cutoff is .625 or .125 seconds. Raw record timestamps differ.
   Binary-exact times avoid attributing this equality to rounding.
   This witnesses missing phase context, not different optimal actions or
   a quantitative explanation of the archived policy's performance.
2. **Future realizations are correctly hidden.** With a fixed 21-slot horizon,
   adding a second task at slot 20 leaves the first encoded observation
   unchanged. Under the same MEC actions, the first recorded transition is
   terminal without the second task, but nonterminal with it. Different
   outcomes from identical current observations can occur in an ordinary
   stochastic process; that fact alone is not proof of a Markov violation.
3. **Unassigned backlog is not all unfinished own work.** After dispatching
   task 1 and before dispatching task 2, both remain unfinished, while the
   observed waiting count is one and its work contains task 2 only. This
   omission matters to the interface question because individual interval
   costs include all of that user's active tasks, including task 1.
4. **Hidden remote progress is excluded.** Changing the already dispatched
   task's remaining CPU work does not change the rebuilt observation or its
   encoding. This is a projection test, not a simulated alternative history
   or permission to step an inconsistent manually edited state.
5. **Live MEC load is not substituted for the snapshot.** A changed true
   background CPU load leaves rebuilt cached MEC features/utilization intact.
6. **Age changes without refreshing measurements.** Advancing observation
   time by .01 seconds increases cache/response/record ages, reduces remaining
   lifetime and task slack appropriately, while resource records and mask
   remain unchanged within TTL.
7. **Information waiting is outside actor decision epochs.** There is no
   eligible observation during the initial query; subsequent decision inputs
   have CACHE_VALID and zero remaining query time.
8. **Identifiers remain diagnostic.** Changing identifiers while holding
   received numeric content and slot order fixed changes neither neural
   values nor masks.

## Horizon and termination: avoid a mistaken repair

The arrival cutoff stops new arrivals; it does not terminate service or
truncate active tasks. The simulator drains fully. A non-draining guard
raises an error rather than generating a fabricated terminal transition.
The adapter correctly uses zero bootstrap discount at actual global
termination, and gamma raised to the decision-gap duration otherwise.
No instruction to bootstrap beyond real completion follows from this audit.

[Pardo et al., ICML 2018](https://proceedings.mlr.press/v80/pardo18a.html)
distinguish task-defined finite horizons from artificial training cutoffs.
Their analysis motivates examining time context and termination semantics.
Our arrival cutoff followed by variable drain is a different setup; their
result does not directly prove this implementation wrong or warrant giving
vehicles a simulation end-time oracle. This application is an inference
from their distinction and the source/tests above.

Known application session end time could be causal context in a separately
specified deployment. Here it has not been established that a vehicle knows
when all future task generation ends. Therefore do not add arrival-horizon,
future-task-count or terminal flags to the actor based on these results.
Nor can a positive terminal-stratum Q-minus-logged-return residual alone
identify a boundary bug: the stratum is selected retrospectively, future
arrivals differ, and historical continuation is not the current policy.

## One actionable development hypothesis

The proposed next factor is a **causal summary of already dispatched own
tasks awaiting final results**, not remote progress or the simulation clock.
The vehicle knows its own successfully admitted requests, their original
sizes/work and received results. A client ledger can retain that history
without asking MEC to coordinate decisions or revealing other users' tasks.

The [matched design](own_pending_context_development_design.md) specifies
two dimensionless inputs: outstanding issued count and their original
requested CPU work. It holds the existing linear representation and all
learning/physical settings fixed, uses an equal-width zero-context control,
and tests neutral QR and QR-CVaR symmetrically. This is a hypothesis about
missing causal history, not an established cause or promised improvement.
It does not solve stale observations, multi-user uncertainty or omitted
horizon context and must not be called a fully observed MDP.

The primary controller remains independent, information-only-MEC,
individual-return QR-DQN + CVaR. The alternative inputs have **not been
implemented, trained or adopted**. No teacher, centralized assignment,
team return, reward shaping, deadline surcharge, new priority label or
weakened greedy baseline was introduced.

## Checks and preservation

Executed:

```powershell
$env:PYTHONPATH = "src;.;tests"
.\.venv\Scripts\python.exe -m unittest test_causal_observation_contract test_learning_encoding test_log_snr_encoding test_decision_adapter test_slotted_environment -v
```

All 72 targeted tests passed: eight new witnesses and 64 existing encoder,
adapter and environment checks. They exercise small seeded unit fixtures
only, with no neural training, archived checkpoint loading or new research
episode execution. The full repository test suite was not rerun for this
documentation/information-contract milestone.

The reviewed commit is `12cc003a898ff9ae1ef678260400d7acaa0c962f`.
Actual Python source in `src`/`experiments` remains unchanged at SHA256
`08a93be48ac7ebc383b6913d45fee8c1b5cbad70d623f18e720965b144450b9a`.
Only documentation and the new contract tests were added/updated; test files
are outside that source-fingerprint scope. A local ignored verification
manifest records reviewed file/test/document hashes under
`reports/causal-observation-review-20261128/`.

Both READMEs reflect the executed review and design-only next experiment.
Commit/push this verified milestone with Amir's authorization before the
opt-in client ledger/encoder implementation. Main training has not started;
announce that later milestone before running it in Colab. Physical calibration,
adapted paper/query-free MEC comparisons and a frozen paper protocol are
still required before held-out evaluation or a superiority claim.
