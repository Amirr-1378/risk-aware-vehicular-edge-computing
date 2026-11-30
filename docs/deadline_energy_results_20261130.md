# Supplementary deadline-energy development results 2026 11 30

All values are derived from existing full-drain validation records. No model,
checkpoint, task trajectory or reference execution was rerun. This endpoint
was added after inspecting the completed development study; it is a **post-hoc
supplementary metric**, separate from its unchanged combined-cost primary endpoint.

See the [definition and zero-denominator/aggregation contract](deadline_energy_metric.md)
and [complete per-seed/budget/profile tables](deadline_energy_tables_20261130.md).

## Final-budget QR-CVaR and unchanged greedy

Energy is mJ per result received by its owner at or before deadline. Its numerator
keeps energy of late tasks, queries, interrupted attempts and MEC fallback.
Each learned value below is the arithmetic mean of three separate model statistics
(seeds 11/29/47), with sample SD. Deadline and MEC columns are likewise seed means.
MEC workload is the mean final-MEC CPU-workload share across nonempty episodes,
not absolute CPU load or capacity utilization. Scenario profiles remain separate.

| Profile | Method | mJ/on-time result | Energy gap vs greedy % | Deadline compliance % | MEC workload % |
| --- | --- | ---: | ---: | ---: | ---: |
| nominal | combined-cost greedy | 4.9572 | 0.00 | 100.000 | 12.519 |
| nominal | linear_v3 QR-CVaR | 4.5522 +/- 0.4526 | -8.17 | 97.593 | 23.017 |
| nominal | log_snr_v4 QR-CVaR | 4.6138 +/- 0.2124 | -6.93 | 98.519 | 20.403 |
| high_load | combined-cost greedy | 5.1641 | 0.00 | 98.775 | 23.263 |
| high_load | linear_v3 QR-CVaR | 4.3672 +/- 0.8794 | -15.43 | 95.053 | 43.570 |
| high_load | log_snr_v4 QR-CVaR | 4.3701 +/- 0.1954 | -15.37 | 97.481 | 39.787 |
| fast_servers | combined-cost greedy | 4.8651 | 0.00 | 100.000 | 14.603 |
| fast_servers | linear_v3 QR-CVaR | 4.5242 +/- 0.4660 | -7.01 | 97.963 | 22.607 |
| fast_servers | log_snr_v4 QR-CVaR | 4.1637 +/- 0.1704 | -14.42 | 98.889 | 31.150 |
| harsh_channel | combined-cost greedy | 4.8861 | 0.00 | 100.000 | 17.385 |
| harsh_channel | linear_v3 QR-CVaR | 4.3654 +/- 0.4292 | -10.66 | 98.426 | 27.454 |
| harsh_channel | log_snr_v4 QR-CVaR | 4.6131 +/- 0.1791 | -5.59 | 98.426 | 23.608 |

QR-CVaR has lower across-seed mean energy per on-time result than greedy in all
eight representation/profile combinations at the fixed final budget. Its deadline
compliance is lower and its mean MEC workload share is higher in all eight.
These tradeoffs do not establish dominance: the original mean episode cost and
mean-of-model-CVaRs remain higher than greedy. No metric is substituted for that
primary comparison, and no weights or reward are changed to obtain a win.

## Full-grid coverage and limits

- All 144 learned rows are retained: two representations x two QR variants x
  three seeds x three budgets x four profiles, with 20 validation episodes each.
- All 20 fixed-policy/profile rows are retained, including all five policies.
  Their 400 physical episodes are shared references, not repeated per seed/budget.
- The report includes all 2880 learned and 400 fixed episode records, separate
  numerator/denominator totals, deadline compliance, MEC workload, direct-MEC and
  fallback task fractions. There are no zero-on-time episodes in this received
  cohort; explicit null/retention behavior is tested with separate fixtures.
- Across all budgets and algorithms, 99 of 144 observed learned rows have a
  lower energy ratio than greedy. These are dependent descriptive rows, not
  independent successes or a significance test. Every favorable and unfavorable
  row is published in the complete tables.
- Energy is task-attributable modeled UV+SV energy. MEC energy, traction and
  unmodeled background consumption are excluded consistently with the existing
  physical model. Archived aggregate energy supports this ratio; it does not
  provide a new per-bucket attribution or absolute MEC utilization estimate.
- Three training seeds and twenty cases/profile do not establish population
  superiority or reliable tail improvements. No seed/profile pooling, selective
  stopping, new statistical test or best-checkpoint selection is performed.

## Preservation and reproducibility

Producer commit: `5d8845bb0605def86541fd172a961be5211a7ba0`.
Producer source SHA256:
`2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6`.
The original Linux runtime identity and protocol fingerprints are retained
separately from current auditor provenance. All twelve journals, including
612 checkpoint hashes, were verified without tensor deserialization; journal
hashes and reference bytes were checked again after assembling this report.
Original collection/analysis artifacts were not overwritten. The original
144 cost-risk records match this report exactly.

Ignored analysis evidence: `reports/deadline-energy-5d8845b-20261130/report.json`
(SHA256 `12b46e60f03c99123abc744fa8783f015a1e55cb82a4db7cb0405d8829b9c9c7`) and `summary.md`.
The tracked complete tables are the Markdown report emitted from that same JSON.
The verification manifest also binds code/document/test hashes and the targeted
test log. No research training/evaluation or held-out split was executed.

All 112 targeted tests passed, including fifteen new metric/report tests.
Existing terminal-energy, simulator, collection and own-context session
regressions passed with unchanged producer code and protocol JSON files.

The own-context protocol JSON, primary nominal QR-CVaR mean-cost endpoint,
tail guard, final-only 500-episode budget and all controls remain unchanged.
The fresh Colab source/handoff and own-context result collector are still next.
Any existing external session must retain its original immutable source/runtime;
compute this supplementary metric from its saved records instead of replacing
its source or relaxing exact resume. Main training remains unstarted.
