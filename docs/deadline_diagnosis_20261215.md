# Deadline misses and destination ranking in frozen QR-DQN + CVaR

## Decision for the next pilot

The strongest reproducible failure is loss of dependence on the observation.
For 2,259 of 2,748 decisions (82.21%) the last hidden vector was exactly zero.
The learned head emitted a fixed table of quantiles for each seed. The mask
could still change the destination. The input scale of linear SNR is the
first thing to address. There is also evidence of sensitivity to the
arbitrary position of an SV in the observation.

Keep cost v2 and the independent QR-CVaR selector. The next controlled
experiment should pair the current own-issued encoder with a version that
changes only the four SNR features to the existing dimensionless
`log1p(SNR) / log1p(reference)` transform. Use fresh equal-width networks,
paired initial weights, the same nominal training cases, 500 episodes,
and seeds 11, 29 and 47. Keep inference weight 0.25 and confidence 0.90
fixed across that pair. Never feed transformed observations to a checkpoint
trained on the linear scale.

Check hidden activity, sensitivity to deadline and SV order, and all five
endpoints on matched validation cases, including all ten SV-study profiles.
Keep the fixed references, the same exogenous paths and each policy's own
queues. Report every seed. An improvement in activity alone cannot justify
promotion. Compare mean cost, upper-tail cost, deadline compliance, energy
per on-time result and MEC work with both the control and combined-cost
greedy. The [earlier representation experiment](learning_budget_results_20261128.md)
narrowed the nominal cost gap from 20.00% to 11.76% with log-SNR in a
different encoder family. The remaining gap motivates a second, separate
ablation if needed. Share one scoring network over the SV records, pool
only the valid records symmetrically and keep a separate MEC head. Retain
the QR-CVaR decision on each vehicle. No training or method change was
performed here.

## What was checked

The two datasets answer different questions. Both use validation cases
and the 500-episode own-context checkpoints from the nominal study. The
later Colab mixture models and the [200-episode objective pilot](objective_selector_pilot_20261215.md)
are outside this diagnosis. There was no held-out access.

* The [400-case archive](sv_load_return_calibration_20261210.md) covers
  ten profiles with 40 cases each, twelve frozen models and five fixed
  policies. It uses the historical QR-CVaR risk weight of 0.50.
  The stored outcomes and quantiles support a read-only audit.
  `high_load` increases offered arrivals from 3 to 12 tasks/s per user.
  The MEC background fraction remains 10%.
* The [blockage](v2v_blockage_pilot_20261215.md) and
  [arrival](bursty_arrival_pilot_20261215.md) screens supply 48 cases,
  12 per profile including both matched controls. They use inference
  weight 0.25. We reproduced the original terminal metrics for all 144
  QR-CVaR and 48 greedy episodes before interpreting changed actions.
  These comparisons reuse cases and tasks across seeds and paired controls.
  Counts are repeated executions. They are unsuitable as independent trials
  for inference about a new population.

### Deadline, cost and selector

A miss occurs when receipt of the final result is strictly later than
arrival plus the relative deadline. Exact equality is on time. Query
delay, interrupted service and fallback are included in elapsed time.
For the pinned 400 cases the slot is 10 ms and the energy budget is 0.10 J.
An independent reconstruction from arrival slots, receipt timestamps,
the sum of mobile energy ledger entries and final executor found **zero
discrepancies in 158,865 task executions** over 6,800 rollouts
(absolute and relative cost tolerance 1e-10). This checks arithmetic
and labeling against the recorded data. Physical assumptions in those
records are a separate question.

The realized dimensionless task cost is
`0.60 T/D + 0.25 E/B + 0.15 I(final MEC)`.
The selector minimizes the predicted cost score
`(1 − λ) mean + λ upper-CVaR₀.₉` over valid actions.
The learned quantiles describe the user's remaining interval costs,
which can include later tasks. They do not predict the probability
that this task will miss its deadline. The greedy policy also has no
miss penalty. It estimates transfer, queue and CPU time, mobile energy,
MEC charge and contact feasibility from cached data.

At 150 ms, an extra millisecond costs 0.004 on either side of the
deadline. With equal energy the MEC charge equals 37.5 ms of latency.
The objective can therefore prefer a slightly late V2V result to an on-time
MEC result. That trade-off is real. In the 48-case replay, however,
every one of the 63 observed late tasks had an on-time alternative
with a **lower realized v2 task cost**.

| Relative deadline | QR-CVaR misses / executions | Miss rate | Greedy misses / executions | Miss rate |
| --- | ---: | ---: | ---: | ---: |
| 150 ms | 708 / 3,027 | 23.39% | 18 / 1,009 | 1.78% |
| 300 ms | 170 / 5,487 | 3.10% | 4 / 1,829 | 0.22% |
| 600 ms | 229 / 19,521 | 1.17% | 17 / 6,507 | 0.26% |
| All | 1,107 / 28,035 | 3.95% | 39 / 9,345 | 0.42% |

Each QR-CVaR task appears once per model seed. Greedy runs once per case.
The 400-case mean cost gap is +1.31426 per episode after averaging the
three models. Compute (+0.51597) and queue wait (+0.35647) account for
about 66% of the net gap. MEC charges contribute +0.45262, interrupted
attempts +0.01657 and vehicle energy −0.02707. The remaining phases
contribute approximately −0.00031 together.

## Why the network can ignore the deadline

The [own-context encoder](../src/risk_aware_v2x/agents/own_context.py)
uses [linear SNR](../src/risk_aware_v2x/agents/encoding.py). SV slots follow
server ID order. The [network](../src/risk_aware_v2x/agents/neural.py)
flattens the records and uses separate output coordinates by slot.
When the final 64 ReLUs yield a zero vector, the affine output
`Wh + b` equals `b`. This was checked exactly for all 255 entries.
The learned preference may differ between slots even if the task and
resource signals no longer affect the scores.

| Seed | Decisions | Zero hidden vector | Late | Late with zero vector | Active again without SNR | Physical switches on SV reversal | QR switches on deadline probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 916 | 749 | 22 | 17 | 749 | 664 / 867 | 15 |
| 29 | 916 | 740 | 26 | 22 | 740 | 729 / 864 | 21 |
| 47 | 916 | 770 | 15 | 12 | 760 | 426 / 881 | 24 |
| Total | 2,748 | 2,259 | 63 | 51 | 2,249 | 1,819 / 2,612 | 60 |

The four SNR coordinates accounted for a median 99.978% of the squared
input norm. With the other coordinates zeroed, SNR alone reproduced
all 2,259 zero vectors. Zeroing only SNR reactivated at least one hidden
unit in 2,249 of those cases. Both interventions stop at the hidden
layer. They were never used to dispatch tasks. This isolates an inference
mechanism, while the history of how training produced the weights remains
uncertain. The observed miss rates were 51/2,259 with a zero vector
and 12/489 otherwise. Those strata differ in task and scenario mix,
so 51/63 cannot be interpreted as the causal fraction of misses.

The larger archive confirms the output pattern. In **19,777/28,035
decisions (70.54%)** every recorded quantile on every valid action
equaled the corresponding frozen output bias exactly. This includes
805 of 1,107 misses. The seed counts were 6,498, 6,756 and 6,523 out of
9,345 each. All ten profiles showed the pattern (69.05% to 76.39%).
The archived output check alone cannot identify hidden activity.
The risk-neutral own-context QR models also exhibited exact bias matches
in 70.85% to 79.75% of decisions across seeds.

### Same-state probes and one-action replay

Reversing the valid SV records and mapping the chosen slot back to its
physical ID changed 69.64% of QR decisions with multiple SVs, and zero
greedy choices. Changing only the presented deadline from 150 to 600 ms
while updating slack and elapsed fraction changed 60/2,748 QR decisions
(2.18%) and 1,154/2,748 greedy decisions (41.99%). These are response
probes on fixed observations. Past scheduling and future EDF outcomes
were held outside those probes.

For every same-state disagreement, the diagnostic cloned the simulator
before dispatch, changed only that user's action to the greedy alternative,
kept simultaneous decisions fixed, then followed the original QR policy
to the end. The branch inherits the same random state and exogenous
scenario. Later queues and decisions may diverge. No greedy score enters
the model or the deployed decision rule.

| Profile | Disagreements | Branch reduces episode cost | Late tasks | On time after switch | Late after order averaging |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistent blockage | 450 | 399 | 13 | 13 | 8 |
| Shuffled blockage | 456 | 407 | 15 | 15 | 10 |
| Synchronized arrivals | 535 | 491 | 23 | 23 | 12 |
| Uniform matched arrivals | 524 | 465 | 12 | 12 | 8 |
| Total | 1,965 | 1,762 | 63 | 63 | 38 |

All 63 late tasks went directly to an SV with no fallback. In 31 cases,
cached CPU time alone exceeded remaining slack. For 25 late tasks the
alternative was another SV and for 38 it was MEC. All 63 switched tasks
cost less, 62 switches lowered total episode cost and 60 reduced the
episode miss count. The branches overlap and cannot be summed into a
deployable gain. The order-averaging column is a separate full-policy run.

For example, task 357 in persistent blockage case 3, seed 11, had a
150 ms deadline and 120 ms remaining at dispatch. The cached service
estimates for slots 1 and 3 were 122.86 and 83.75 ms. The model's hidden
vector was zero. It chose slot 1 and delivered at 170.04 ms elapsed.
Changing that choice to slot 3 gave 130.03 ms and reduced task cost
from 0.69289 to 0.53422.

## Does removing slot preferences fix the policy?

In a separate 144-rollout diagnostic, average the existing QR-CVaR scores
over all valid SV permutations after mapping each score back to its physical
destination. Keep MEC and masked slots fixed. Select the lowest average
valid score, breaking exact ties by slot. This uses the same frozen weights
and no greedy intervention. It requires up to 24 evaluations per decision.

QR denotes the original model and Avg the order-averaged diagnostic.
Cost is per episode, CVaR is the upper 10% of episode costs per model,
energy is total mobile energy divided by on-time receipts, and MEC work
is the fraction of CPU work completed by MEC. The last three rows average
the four profiles equally after averaging seeds within each profile.

| Profile | Policy | Cost | CVaR | mJ / on-time result | On time (%) | MEC work (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| persistent_blockage | QR | 4.555 | 6.910 | 4.514 | 98.083 | 23.325 |
| persistent_blockage | Avg | 4.464 | 6.475 | 4.279 | 98.820 | 31.414 |
| persistent_blockage | Greedy | 3.661 | 5.332 | 4.835 | 100.000 | 10.193 |
| shuffled_blockage | QR | 4.561 | 6.973 | 4.718 | 97.788 | 23.482 |
| shuffled_blockage | Avg | 4.519 | 6.494 | 4.501 | 98.525 | 31.911 |
| shuffled_blockage | Greedy | 3.666 | 5.289 | 5.122 | 100.000 | 11.884 |
| synchronized_arrivals | QR | 5.181 | 8.990 | 4.622 | 96.695 | 23.047 |
| synchronized_arrivals | Avg | 5.158 | 9.178 | 4.293 | 98.276 | 35.491 |
| synchronized_arrivals | Greedy | 4.076 | 6.158 | 4.973 | 100.000 | 12.633 |
| uniform_matched_arrivals | QR | 4.528 | 7.073 | 4.435 | 98.276 | 16.680 |
| uniform_matched_arrivals | Avg | 4.603 | 7.188 | 4.076 | 98.851 | 30.556 |
| uniform_matched_arrivals | Greedy | 3.704 | 5.605 | 4.788 | 100.000 | 12.116 |
| All | QR | 4.706 | 7.487 | 4.572 | 97.710 | 21.633 |
| All | Avg | 4.686 | 7.334 | 4.287 | 98.618 | 32.343 |
| All | Greedy | 3.777 | 5.596 | 4.930 | 100.000 | 11.707 |

Order averaging reduced misses to 19, 16 and 3 for the three seeds.
It also moved 78.26% of CPU work to MEC on average for seed 47. Tail cost
increased under both arrival profiles. Energy excludes the MEC's own
electricity, so the drop in vehicle energy must be read alongside the
increase in MEC work. Do not promote this diagnostic. The greedy policy
already has 100% compliance on these 48 cases.

## How related work compares against greedy

* [GAPO, Sensors 2025](https://www.mdpi.com/1424-8220/25/15/4838)
  represents congestion with graph attention and can anticipate multi-hop
  bottlenecks. Its greedy baseline picks the node with the lowest computing
  load. Our comparison already includes estimated communication and compute
  costs. A transferable idea is to share a representation across destinations
  using the information available to the deciding vehicle.
* [Toopchinezhad and Ahmadi, preprint, Table 4](https://arxiv.org/pdf/2410.03472#page=8)
  report mean delay 1.59 versus 2.53 in their third scenario. Their PPO
  agent acts at the RSU and observes transmission and processing queues.
  Their greedy policy minimizes combined queue congestion. This is a
  different information and control setting.
* [Khoshbazm Farimani et al., ESWA 2024, Eq. 37](https://csap.snu.ac.kr/sites/default/files/papers/2024.ESWA.Farimani.Deadline-aware%20task%20offloading%20in%20vehicular%20networks%20using%20deep%20reinforcement%20learning.pdf#page=9)
  explicitly reduce a slot reward's numerator by the number of late
  tasks. A deadline-aware training signal is a separate hypothesis.
  Changing the reward now would confound the encoder test. Their results
  do not establish superiority over this repository's greedy policy.

## Reproduction and safeguards

Use the original read-only archives and choose fresh output names under
`reports`. Each runner checks checkpoint identities. The join checks
matching inventories, case identities, task IDs and actions. The three
runners were added sequentially, so their recorded source hashes differ.
The archive analyzer also checks the pinned parent summary and case hashes.
The following commands use the original folder names as inputs.

```powershell
$env:PYTHONPATH = 'src;tests'
$python = '.\.venv\Scripts\python.exe'
$root = 'reports/colab-own-context-results-bc5c7ff-20261206/read-only-collection-view'
& $python -m experiments.run_deadline_diagnosis --checkpoint-root $root --workers 6 --output reports/new-deadline
& $python -m experiments.run_sv_order_diagnosis --checkpoint-root $root --workers 6 --output reports/new-order
& $python -m experiments.run_sv_activation_diagnosis --checkpoint-root $root --workers 6 --output reports/new-activity
& $python -m experiments.analysis.sv_diagnosis_summary --deadline reports/new-deadline --activation reports/new-activity --order reports/new-order
& $python -m experiments.analysis.sv_deadline_archive --checkpoint-root $root --archive reports/sv-load-frozen-development-v1-20261210 --replay reports/sv-load-return-audit-v1-20261210 --output reports/new-archive.json
& $python -m unittest test_deadline_diagnosis test_own_context_adapter test_slotted_environment test_combined_cost_baseline test_neural_updates test_neural_agents test_bursty_arrival_pilot test_v2v_blockage_pilot test_objective_selector_pilot test_sv_load_return_audit test_deadline_energy_metrics test_deadline_energy_report test_deadline_slack_pilot
```

All 129 targeted tests passed. The full suite was outside this check.
The local reports use canonical JSON SHA-256 digests.

| Local result under reports | SHA-256 |
| --- | --- |
| `frozen-deadline-diagnosis-20261215-verified/manifest.json` | `074f28a0f373ffc517d95133b3f0c155aafbe6a1ec9d4e487a8c823f82037217` |
| `frozen-sv-order-diagnosis-20261215/summary.json` | `56c8f6313cdef2b9aecc1c1f45eeca3f786e76718989b14f867aaa96bfd43803` |
| `frozen-sv-activation-diagnosis-20261215/trace.json` | `76e4e8f9a63a3b1ecae4faf7e78cc92cb77ce72d35c597557371fabf7bcba970` |
| `frozen-deadline-archive-20261215.json` | `d01a49da7c87d4d6ed3673760c71f60bda1946eb410c934e6b24ed2b7dbf6ac1` |
