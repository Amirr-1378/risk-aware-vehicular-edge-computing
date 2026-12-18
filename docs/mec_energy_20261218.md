# MEC and vehicle energy per result delivered by its deadline

**Development finding.** With the reference hardware assumptions, the
three-seed mean for `mec_replay_limits` was below all five fixed policies
on combined energy per timely result in 13 of 14 profiles. The current
policy used 12.98% fewer combined joules per timely result
than Greedy Lowest Compute Load at nominal demand. At high demand the
same policy used 2.13% more. The high-load ranking changes with the CPU
model. Retain the vehicle ledger alongside this supplementary estimate
and establish the hardware model independently of the ranking.

[All 280 profile and seed rows](mec_energy_by_profile_20261218.csv)
include the six infrastructure components, delivery counts, original
metrics and all sensitivities.
[All 160 means](mec_energy_averages_20261218.csv) retain the five
learned policy configurations, five fixed references and both profile
groups. These are exploratory results on reused validation cases.
The experiment used no new training or held-out data.

## Results

The first three numerical columns show mJ per timely result, rounded
independently. The QR-DQN + CVaR policy was fixed before measuring
energy. It uses the same three seeds as the preceding study.

### Ten-profile grid

| Policy | Vehicle | Infrastructure | Combined | Cost | CVaR | Timely (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **QR-DQN + CVaR (current)** | 4.706 | 1.188 | 5.894 | 5.073 | 7.406 | 98.693 | 14.28 |
| Greedy Lowest Compute Load | 2.500 | 4.178 | 6.678 | 6.185 | 8.591 | 99.738 | 84.13 |
| Always MEC | 1.984 | 4.745 | 6.728 | 8.164 | 13.487 | 98.448 | 100.00 |
| Always V2V | 5.214 | 0.783 | 5.997 | 5.389 | 8.106 | 97.419 | 4.93 |
| Minimum estimated latency | 2.490 | 4.183 | 6.673 | 6.184 | 8.596 | 99.738 | 84.26 |
| Uniform random | 4.191 | 2.100 | 6.292 | 5.653 | 8.069 | 97.023 | 32.20 |

The ten-profile mean was 11.73% below Greedy and 1.72% below Always V2V,
the most efficient fixed reference on this measure. The current policy
used 88.27% more **vehicle** energy per timely result than Greedy, and its
deadline compliance was 1.04 percentage points lower. These outcomes
answer different questions about the system and vehicle batteries.
The four additional screens had a separate mean of 5.835 vs 6.963 mJ
for Greedy, a 16.19% reduction.

### Nominal demand

| Policy | Vehicle | Infrastructure | Combined | Cost | CVaR | Timely (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **QR-DQN + CVaR (current)** | 4.848 | 1.038 | 5.887 | 3.523 | 5.367 | 99.037 | 9.85 |
| Greedy Lowest Compute Load | 2.384 | 4.381 | 6.765 | 4.683 | 6.650 | 99.862 | 87.03 |
| Always MEC | 1.907 | 4.882 | 6.788 | 4.977 | 7.035 | 100.000 | 100.00 |
| Always V2V | 5.304 | 0.704 | 6.008 | 3.576 | 5.465 | 98.074 | 2.53 |
| Minimum estimated latency | 2.378 | 4.383 | 6.761 | 4.684 | 6.658 | 99.862 | 87.10 |
| Uniform random | 4.210 | 2.077 | 6.287 | 4.114 | 5.987 | 97.249 | 30.70 |

Relative to Greedy, the current policy shifted work away from MEC. Its vehicle energy
increased by 2.465 mJ while infrastructure energy
decreased by 3.343 mJ. The combined saving was 0.878 mJ per timely
result. All three seeds were below Greedy on combined energy. Greedy
returned a larger fraction of results on time in this profile.

### High arrival rate

| Policy | Vehicle | Infrastructure | Combined | Cost | CVaR | Timely (%) | MEC work (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **QR-DQN + CVaR (current)** | 4.500 | 1.586 | 6.086 | 17.393 | 23.475 | 99.084 | 34.59 |
| Greedy Lowest Compute Load | 3.713 | 2.246 | 5.959 | 19.410 | 25.658 | 98.751 | 55.23 |
| Always MEC | 2.676 | 3.512 | 6.188 | 36.844 | 71.551 | 84.475 | 100.00 |
| Always V2V | 5.412 | 0.957 | 6.369 | 19.725 | 27.840 | 96.752 | 16.83 |
| Minimum estimated latency | 3.669 | 2.260 | 5.929 | 19.386 | 25.645 | 98.751 | 55.64 |
| Uniform random | 4.295 | 1.891 | 6.186 | 17.603 | 23.459 | 98.287 | 39.42 |

The extra 0.787 mJ on vehicles outweighed the 0.660 mJ infrastructure
saving by 0.127 mJ per timely result. Seeds 11, 29 and 47 respectively
used 6.184, 5.946 and 6.128 mJ against Greedy's 5.959 mJ. Only seed 29
used less. Mean cost, cost CVaR, deadline compliance and MEC work
still favored the current policy over Greedy. The energy comparison
has no effect on these four quantities.

### Results across all profiles

Changes are relative to Greedy. A negative change favors QR-DQN + CVaR.
The final two columns identify the lowest combined energy among the
five fixed references. This ranking uses only the reference energy model.

| Profile | QR | Greedy | Change | Best fixed policy by combined energy | Its energy |
| --- | ---: | ---: | ---: | --- | ---: |
| `nominal` | 5.887 | 6.765 | -12.98% | Always V2V | 6.008 |
| `high_load` | 6.086 | 5.959 | +2.13% | Minimum estimated latency | 5.929 |
| `fast_servers` | 5.831 | 6.795 | -14.18% | Always V2V | 6.009 |
| `harsh_channel` | 5.949 | 6.773 | -12.16% | Always V2V | 6.024 |
| `sv_bursty_moderate` | 5.917 | 6.742 | -12.23% | Always V2V | 5.966 |
| `sv_bursty_severe` | 5.958 | 6.760 | -11.87% | Always V2V | 6.008 |
| `sv_busy_start_moderate` | 5.872 | 6.763 | -13.18% | Always V2V | 5.963 |
| `sv_busy_start_severe` | 5.893 | 6.763 | -12.87% | Always V2V | 5.951 |
| `sv_constant_matched_moderate` | 5.817 | 6.744 | -13.75% | Always V2V | 5.885 |
| `sv_constant_matched_severe` | 5.734 | 6.717 | -14.63% | Always V2V | 5.789 |
| `persistent_blockage` | 5.762 | 7.092 | -18.76% | Always V2V | 5.830 |
| `shuffled_blockage` | 6.044 | 7.150 | -15.47% | Always V2V | 6.289 |
| `synchronized_arrivals` | 5.737 | 6.647 | -13.70% | Always V2V | 6.044 |
| `uniform_matched_arrivals` | 5.799 | 6.963 | -16.71% | Always V2V | 5.864 |
| `grid` | 5.894 | 6.678 | -11.73% | Always V2V | 5.997 |
| `screens` | 5.835 | 6.963 | -16.19% | Always V2V | 6.007 |

### Sensitivity to infrastructure assumptions

| Assumption | Nominal QR | Nominal Greedy | Change | High-load QR | High-load Greedy | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matched` | 5.887 | 6.765 | -12.98% | 6.086 | 5.959 | +2.13% |
| `published_cpu` | 10.743 | 32.336 | -66.78% | 14.019 | 16.738 | -16.25% |
| `published_radio` | 6.473 | 7.317 | -11.53% | 6.366 | 6.191 | +2.82% |
| `published_both` | 11.329 | 32.888 | -65.55% | 14.299 | 16.970 | -15.74% |
| `shared_clock` | 5.910 | 7.308 | -19.13% | 6.632 | 6.944 | -4.48% |
| `no_query_cpu` | 5.692 | 6.572 | -13.38% | 5.977 | 5.850 | +2.17% |
| `low_cpu` | 5.401 | 4.207 | +28.37% | 5.293 | 4.881 | +8.43% |

The high-load result changes sign if MEC scheduling represents time
sharing at a common clock, or if the larger published server coefficient
is used. Removing query CPU alone barely changes the comparison. The
low-coefficient case also reverses the nominal result. A universal
energy advantage is unsupported.

One reason is the [equal-share scheduler](../src/risk_aware_v2x/models/queueing.py).
During high load, 63.33% of Greedy's MEC task cycles ran with two jobs
active, compared with 54.26% for the current policy (mean over seeds).
These shares follow from the two possible allocation rates. For a profile
with positive MEC work, divide the measured task CPU joules by those
under the shared clock, subtract that ratio from one and divide by 0.75.
Sharing lowers the modeled cost per cycle more often for Greedy. If the
hardware keeps a common clock, the larger number of cycles at MEC becomes
more expensive. The first priority for a hardware claim is to measure
active CPU power above idle for one and two concurrent jobs at the target
MEC and record the actual clock and processed cycles. Reuse the counters
to evaluate that calibration without tuning it for any method.

## What the meter adds

The [previous comparison](replay_congestion_20261218.md) measured battery use.
A task sent to MEC still incurred vehicle transmission, waiting and reception
costs, but processing at the edge and the infrastructure end of the radio link
were outside that boundary. The original totals alone cannot recover actual
per-slot CPU sharing or response airtime. This study replays every trajectory
and reports a second, supplementary measure of energy attributable to service.

* The [passive meter](../src/risk_aware_v2x/environment/mec_meter.py) observes
  work served in each slot until the last result reaches its owner. It records
  task data and query traffic separately. Queues, radio decisions, fallback,
  battery reserves, observations and rewards are untouched.
* The [energy model](../src/risk_aware_v2x/models/mec_energy.py) converts those
  counters into joules after service. Every policy uses the same assumptions.
  The original mobile ledger already includes user and SV energy for queries,
  attempts, interrupted work, waiting and fallback. An interrupted V2V attempt
  stays in that ledger. Its full restart contributes actual MEC work and
  traffic exactly once. Successful V2V service can still incur an MEC query.
* For each profile and model, sum all mobile and infrastructure joules,
  **including late deliveries**, and divide by the number of results delivered
  at or before their absolute deadlines. Use the same denominator for the
  two components. A zero denominator retains the row, energy and counts with
  undefined ratios. The CSV files use J per timely result. Tables here use mJ.
* The system boundary includes dynamic task execution, access radio service
  and query handling. It excludes unrelated background jobs, idle facility
  power, leakage, cooling, backhaul, traction and inference overhead. No
  measured site power or carbon footprint can be inferred from these numbers.

### CPU model and its main uncertainty

[Mao et al., IEEE Transactions on Wireless Communications, 2017, Eq. 6](https://arxiv.org/pdf/1702.00892#page=9)
model dynamic server power as a sum of cubic per-core terms. Integrating a
term over the active part of a slot gives the following model, with cycles
$\Delta C_i$ actually served at rate $f_i$ in Hz and $\kappa$ in J/(cycle Hz²).

$$
E_{\rm CPU}=\kappa\sum_i\Delta C_i f_i^2,\qquad
E_{\rm query,CPU}=\kappa f_{\rm service}^3\sum_q t_q .
$$

The simulator exposes scheduler allocations and a query duration. Their
mapping to hardware is an assumption. With 1.2 GHz capacity and 10%
background load, the service rate is 1.08 GHz. The reference model treats
each concurrent task as a virtual core running at its allocated rate, as
in the [vehicle accounting](../src/risk_aware_v2x/models/energy.py). Two
simultaneous tasks each receive 0.54 GHz. Halving that rate cuts dynamic
energy per cycle by a factor of four. A time-shared physical CPU can
instead run at the same clock while jobs share its time. The
`shared_clock` sensitivity charges every cycle at 1.08 GHz without
changing allocation or delay. This distinction matters most under load.

Queries take 2 ms of processing each. The model approximates each request
by that much active service on a separate control processor at the service
rate. This is an energy attribution only. The simulator supplies no query
cycle count. The `no_query_cpu` check removes this component while keeping
both radio endpoints.

### Radio model

For task traffic and queries separately, let $B$ be the served bits,
$t_{\rm UL}$ the sum of active uplink receiver seconds, and $n_i$ the
number of simultaneous infrastructure downlinks allocated in slot $i$.
The sum for downlink RF energy runs over each allocation's active portion.

$$
E_{\rm RX}=P_{\rm RX}t_{\rm UL}+e_{\rm dec}B_{\rm UL},\qquad
E_{\rm TX}=\frac{1}{\eta}\sum_i\frac{10\,{\rm W}}{n_i}\Delta t_i+
e_{\rm enc}B_{\rm DL}.
$$

The simulator splits its 10 W transmit budget across result downloads
and snapshot responses. The meter uses actual airtime, including partial
final slots. The radio alternative uses the BS amplifier efficiency and
rate-dependent coding and decoding values from
[Björnson et al., IEEE Transactions on Wireless Communications, 2015, Section IV-C and Table II](https://arxiv.org/pdf/1403.6150#page=11).
One W/(Gbit/s) is one nJ/bit. Only the traffic-dependent terms listed
below are adopted. Neither study calibrates this particular simulated MEC.

### Fixed assumptions for the replay

The [runner](../experiments/analysis/replay_mec_energy.py) records all seven
settings in the contract before the first rollout. The reference matches
the [existing SV coefficient and receiver convention](../src/risk_aware_v2x/scenarios/generator.py).
It uses radiated transmit energy as the radio proxy. The other six settings
quantify uncertainty. The mobile ledger is identical across settings.

| Setting | Change from the reference |
| --- | --- |
| `matched` | Reference. $\kappa=10^{-28}$, $P_{\rm RX}=0.5$ W per receiving link, $\eta=1$, no additional codec term |
| `published_cpu` | $\kappa=10^{-27}$ for MEC tasks and control, the [server coefficient in Mao et al.'s simulation](https://arxiv.org/pdf/1702.00892#page=23) |
| `published_radio` | $\eta=0.39$, 0.8 nJ/bit decoded, 0.1 nJ/bit encoded. Remove the 0.5 W receive proxy |
| `published_both` | Combine the preceding two assumptions |
| `shared_clock` | Use the full service clock per executed cycle |
| `no_query_cpu` | Omit only the control CPU estimate |
| `low_cpu` | Stress check with $\kappa=10^{-29}$ for MEC tasks and control |

## Scope and reproducibility

The primary outcome remains **nominal mean episode cost**. Cost v2 uses
weights 0.60 for relative latency, 0.25 for normalized mobile energy
and 0.15 for final MEC use. The last term is a dimensionless preference.
It contributes no joules to either ledger. Reward, EDF, independent
destination choice, the QR-DQN + CVaR score and the fallback rule remain
as in the [frozen study](replay_congestion_20261218.md).

The ten-profile grid has 40 paired cases per profile. Four additional
screens have 12 each and are reported separately. `high_load` changes
the arrival rate per user from 3 to 12 tasks/s. Background MEC load stays
at 10%. The same six checkpoint files supply five policy configurations
for each of seeds 11, 29 and 47. Three configurations reuse the
projected-slack weights with different inference rules. Together with
five fixed references, that gives 20 executions per case. All 8,960
replays matched their archived terminal metrics exactly. A separate
recalculation from raw CPU and radio counters verified all 1,960
energy ratios (280 rows across seven settings) and 160 mean rows.
Within a case
the replay reuses exogenous channel samples only at matching geometry
and slot index. Each rollout has its own queues and observations.

The [summarizer](../experiments/analysis/summarize_mec_energy.py) averages
the three separate model ratios equally. Each fixed policy runs once per
case. Grid and screen means give equal weight to profiles within their own
group. Cost CVaR is the mean of per-model upper-tail episode CVaRs at 0.90.
MEC work is the mean share of task CPU demand completed at MEC over nonempty
episodes. It measures placement, distinct from physical utilization.

Use the original verified local archives and an empty destination directory.
The [parent reproduction instructions](replay_congestion_20261218.md#execution-and-integrity)
apply at commit `8885015` for `reports/replay-congestion-v1-20261218`.
Keep the source and analysis scripts from this study, LF script bytes,
the archived CPU runtime, and the checkpoint and validation archives under
`reports`. Model files and raw journals stay outside Git.

```powershell
$env:PYTHONPATH = 'src;tests'
.\.venv\Scripts\python.exe -B -m unittest test_mec_energy
.\.venv\Scripts\python.exe -B -m experiments.analysis.replay_mec_energy --output reports/new-meter --workers 4
.\.venv\Scripts\python.exe -B -m experiments.analysis.summarize_mec_energy --source reports/new-meter --output reports/new-summary
```

For an interrupted replay, add `--resume` to the replay command with
the same incomplete output directory and contract. The runner checks
checkpoint metadata, hashes and learning counters, validates served
work against completed tasks and compares each complete terminal metric
dictionary against the archived one. The summarizer checks the manifest,
every case digest, the parent summary and every mobile energy ratio.

The ten [meter tests](../tests/test_mec_energy.py) cover units, CPU
sharing, partial service, radio power, queries, successful V2V, failed
V2V with a late restart, full drain, zero timely results, channel replay
and altered evidence. The full suite ran 795 tests with 794 passes and
one skip because this Windows account cannot create symbolic links.

| Record | SHA-256 |
| --- | --- |
| Python sources | `d5f9aa5434a5706fa3f625a87c467d398e1639c530e8d02efb89cc126cdd6b40` |
| Replay script | `10412bf6248b3944b546f31b0d6e68c0982f5764c0f128a6eba1a9c17660a66f` |
| Parent summary | `c7549cba377b4150d3f4d20f68a5e9b8c8036c6f8be6f43ad06502458f6bf2e7` |
| Checkpoint inventory | `0e954ecb0216df52bae4d825e1b7f8593a4e2b7f31a8228712a8af95696562bd` |
| Replay contract | `cdce0cb73ccb6d3d0036b79a5d361c792dc2352696a727f14d89d8ac97215062` |
| Completed replay | `73b06116f4acc7a43eeb2184abcf52045569dd3a64a8aa6e337e698054934dce` |
| Summary script | `54ec4a8426eb23e933ed3bc3fec1f9dc1abd06378098599d7ac711227d79d88c` |
| Per-model CSV (LF) | `0e3eb6f1f3300a505f34d26a931041e3218088ed2e139c8aebf9e08c19922b88` |
| Means CSV (LF) | `ffc47c1811e0a101e0069977c6a852359ff0e3f39cf446cb9d083b9844990dc2` |
| Summary | `683b89cab6013003fdc26577b35d42fc0a42d33f263c3c2c743cb512ed0cc284` |
