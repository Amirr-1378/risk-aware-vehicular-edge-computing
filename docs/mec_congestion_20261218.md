# Why congested MEC snapshots attracted more work

## Scope and evidence

This development check isolates a change to **inference** on the three
frozen [projected slack](shared_slack_pilot_20261217.md) QR-DQN + CVaR
models. In `high_load` the arrival rate rises from 3 to 12 tasks/s **per
user**. MEC background CPU load stays at 10%. The
[arrival mixture](shared_arrival_mix_pilot_20261217.md) previously reduced
high-load risk at the expense of nominal performance. Here each comparison
uses identical model weights, a fixed final checkpoint per seed (11, 29,
47) and the original exogenous scenarios. Training, reward, EDF, observation
schema 11, arrival and channel models and the valid action masks stay fixed.

### Failure mechanism

A task routed to MEC adds work to its queue. Each user sees an aging
snapshot, together with the count and original cycles of its own requests
whose results have yet to arrive. These requests can have **any** destination.
The two inputs can rise together as results take longer. In this network,
both the MEC and SV heads receive a common context. The learned score
difference has no constraint on the direction of its response to backlog.

We reproduced the original policy on every nominal and high-load case
(240 rollouts) and checked the episode metrics and valid-action counts
against the archive. For each original decision with a valid SV, define
`D = J_MEC − min_valid_SV J_SV`. A smaller D favors MEC. We changed
the network input one group at a time, keeping the actual action for
the simulator. An inverse response means D was smaller by more than
`1e-6` in the observed view than in the comparison view. This tolerance
only labels diagnostics.

- The MEC contrast removes outstanding compute work and restores the
  corresponding free CPU and derived fields, preserving owner history.
- The owner contrast sets just the two own unfinished-request features
  to zero. A third contrast clears both groups for a busy MEC.
  Neither hypothetical view describes a measurement or a future outcome.

| High-load seed | Valid SV and busy MEC | Inverse MEC response | MEC choices in those states | Switch to SV, MEC contrast | Switch to SV, joint contrast |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 787 | 532 | 319 | 109 | 298 |
| 29 | 1,012 | 1,002 | 658 | 327 | 579 |
| 47 | 1,225 | 746 | 667 | 178 | 567 |
| Total | 3,024 | 2,280 | 1,644 | 614 | 1,444 |

Among decisions with a valid SV, positive cached MEC work occurred in
3,024 of 8,132 high-load observations versus 37 of 2,179 nominal
observations. The pending-request contrast also favored MEC in all
6,299 high-load observations with a valid SV and outstanding requests.
The counts describe the original trajectories. Changing the policy
changes subsequent queues and therefore the number of such states.

The final replay buffers give context for the shift in workload.
For each verified checkpoint, iterate over `agent.replay`, keep
`any(transition.observation.action_mask[1:])` and read the encoded
`mec.queue_delay` and `user.issued_unfinished_count` coordinates times
their encoder scales in seconds and tasks.

| Seed | Eligible out of 2,048 retained | Busy MEC | Maximum wait (ms) | Maximum pending requests |
| --- | ---: | ---: | ---: | ---: |
| 11 | 2,040 | 71 | 63.18 | 4 |
| 29 | 2,029 | 74 | 65.31 | 3 |
| 47 | 2,038 | 87 | 75.31 | 4 |

In a trace of `high_load:validation:1` for seed 29 the user saw a cached
wait above 500 ms and up to eight pending requests. Only the last 2,048
of 8,930 training transitions per seed survive in replay. This evidence
supports a distribution shift and a feedback mechanism. It cannot
establish which training updates caused it, or that every additional
pending request should reduce MEC preference.

### Two-view inference

Each UV evaluates its own QR-DQN. For an eligible action the unchanged
score is `J = 0.75 mean(Z) + 0.25 upper-CVaR_0.90(Z)` using 51 predicted
cost quantiles. The original task cost remains
`0.60 T/D + 0.25 E_mobile/E_budget + 0.15 M`, reward is its negative,
and there is no deadline surcharge. The unmodified policy remains available.

1. Compute actual scores from the received observation and local history.
   With no eligible SV or zero cached MEC work, use the original decision.
2. Otherwise use the snapshot identity
   `service_Hz = cached_work_cycles / cached_queue_wait_s`.
   [Snapshot construction](../src/risk_aware_v2x/environment/wireless.py)
   divides queued plus active work by CPU capacity net of background load.
   The reported *unallocated* CPU can be zero during execution. Clear
   work and wait, set free CPU to the inferred service rate and recompute
   utilization and projected slack. Leave link rates, snapshot age, SV
   records, masks and task fields unchanged.
3. Score this hypothetical input with the **same network**.
   `mec_idle_view` retains actual pending history.
   `mec_idle_empty_history` also sets the two pending features to zero
   in this second input only. It is the designated candidate. The first
   version isolates the contribution of the owner-history contrast.
4. Use `max(D_actual, D_reference)` as the decision margin. Select MEC
   for a nonpositive value, otherwise choose the minimum-score eligible
   SV **from the actual view**. This can only change a current MEC choice
   to the actual network's preferred SV on that input. There is no
   change to the original SV ranking, local ledger or MEC fallback.

This is a one-sided inductive bias at two points. It does not enforce
global monotonicity or show that the idle input is an optimal
counterfactual. A busy MEC may still be a good choice, for example if
the snapshot is old, EDF will advance a task or V2V links are poor.
An eligible busy snapshot requires one extra network forward pass.
Deployment latency and energy of inference are outside the current model.

[Bozorgchenani et al.](https://arxiv.org/abs/2008.06302) study
congestion and limited load information in vehicular edge selection.
[LSQ by Vargaftik, Keslassy and Orda](https://arxiv.org/abs/2003.02368)
describes the risk of concentrating work with multiple dispatchers and
local queue information. [Sivaraman et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/8ab70731b1553f17c11a3bbc87e0b605-Abstract.html)
study monotonic envelopes at prediction time. These papers motivate the
diagnostic and the idea of bounding a prediction. None tests this
two-view vehicular policy. The diagnosis and the performance measurements
above and below come from this simulator.

## Validation design

The contract freezes two versions before the full validation run.
We retain all ten profiles with 40 cases each and all four additional
screens with 12 cases each, every seed and all five fixed references.
The same initial scenarios, load traces and channel seeds are replayed.
Each policy induces its own queues. There are 2,688 new policy rollouts
and 4,928 archived outcomes in addition to the 240 diagnostic replays.
A separately inspected example and exploratory input probes do not count
as additional observations. The [full CSV](mec_congestion_by_profile_20261218.csv)
contains the 238 profile and policy rows in the original metric units.

The primary metric remains nominal mean episode cost. Its existing strict
improvement flag and CVaR guard are retained. For the specific congestion
fix we require lower high-load mean cost **and** mean seed CVaR versus
the frozen control and no increase in either nominal metric. We report
each version separately. CVaR averages the worst 10% of episode costs per
seed and profile, using fractional mass. With 40 cases this is only four
episodes. Means average models equally, then profiles equally within a
group. Energy per on-time result divides all vehicle energy, including
query, interrupted attempts and fallback, by timely deliveries. It excludes
MEC electricity. Compliance divides timely results by arrivals. MEC work
is the mean fraction of completed cycles on MEC over nonempty episodes.

## Findings

| High-load policy | Mean cost | CVaR | mJ / timely result | Timely (%) | MEC work (%) | Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original shared projected slack | 18.963 | 34.787 | 4.347 | 98.013 | 39.80 | 1.68 |
| Idle MEC only | 17.601 | 26.237 | 4.546 | 98.775 | 33.29 | 1.87 |
| Joint view | 17.491 | 23.873 | 4.702 | 98.882 | 29.48 | 2.64 |
| Greedy Lowest Compute Load | 19.410 | 25.658 | 3.713 | 98.751 | 55.23 | 2.07 |
| Uniform random | 17.603 | 23.459 | 4.295 | 98.287 | 39.42 | 3.71 |
| Minimum estimated latency | 19.386 | 25.645 | 3.669 | 98.751 | 55.64 | 1.86 |
| Always MEC | 36.844 | 71.551 | 2.676 | 84.475 | 100.00 | 0.00 |
| Always V2V | 19.725 | 27.840 | 5.412 | 96.752 | 16.83 | 6.35 |

The joint view lowered mean high-load cost and CVaR in each seed.
Its mean cost was lower on 28 of 40 cases after averaging each case
over seeds, higher on 12. The previous worst episode
`high_load:validation:1` accounted for 48.4% of the aggregate saving.
Across its three 84-task runs, late results dropped from 72 to 4, mean
cost from 52.781 to 24.303 and mean MEC work from 85.00% to 43.79%.
The queue-only version left seed 47 on its original costly trajectory.

| High-load seed | Original cost | Joint cost | Original CVaR | Joint CVaR |
| --- | ---: | ---: | ---: | ---: |
| 11 | 18.128 | 17.808 | 30.564 | 24.702 |
| 29 | 20.252 | 17.608 | 42.641 | 24.258 |
| 47 | 18.508 | 17.057 | 31.155 | 22.658 |

On the joint policy's own high-load trajectories, 2,071 of 8,406
decisions required the second view and it changed 854 choices.
Late results fell from 167 to 94. By deadline, the counts changed
from 66 to 73 at 150 ms, 35 to 10 at 300 ms and 66 to 11 at 600 ms.
Extra SV processing raised energy per timely result and fallback
increased. Uniform random still had lower high-load CVaR.

**The nominal preservation check failed.** Nominal mean cost was
3.523962 originally, 3.526569 with the MEC contrast and 3.524253 with
the joint contrast. All had CVaR 5.366531. The joint view changed
seven nominal decisions, with 22 late results versus 21. Grid means
for cost and CVaR changed from 5.230 and 8.537 to 5.083 and 7.457.
The four screen means changed from 3.873 and 5.686 to 3.862 and 5.673.
The complete CSV retains negative results. All relabeling checks passed.
These are descriptive results on reused validation cases. The evidence
supports a fix for the concentration of work under high arrivals, with
a reason to restrict its intervention on familiar inputs. No held-out
cases or main paper training were used.

## Reproduction

Use the original study revision and the verified local parent archives.
The output directory must be new.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -m experiments.analysis.evaluate_mec_congestion --output reports/mec-congestion-v1-20261218 --workers 6
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'
```

All 780 runnable tests passed, including eight dedicated checks. Windows
symbolic-link creation was unavailable for one test. Reloading all saved
results reproduced the contract, summary and CSV. A separate calculation
from episode records matched all six metrics in each CSV row.

| Record | SHA-256 |
| --- | --- |
| Python sources | `fedb9cafeb7621c8abd98ac4dad5a9a96bf83f2013ddef5d094f18088f23cea9` |
| Evaluation script | `1aa45a056b4aee157f98d59ec1cbe9d4f3f927a35d3dd81dc9f92a7249b81ecd` |
| Parent training | `30d617bd4ea2c1d93da1b92959d21d6f2ea5924851f305a18d9ac850e1099319` |
| Original validation | `273918447f20dee8f14e1991f19b6de0f9f4ca5ed51bfb35a1b467bf77e2ac31` |
| Contract | `5302518b05fd0168237e952ef336330bf4a0e216a587757085d5d349b100c6c3` |
| Summary | `aff5459c8101b475ecc2732b9685d5d14fc8f81f16c63d8995eb892a0498f8d8` |
| CSV (LF) | `5f02080ffde49c2f11e10ceed77b1232a1e4c3ab2991ea60b08366322aa1842d` |
