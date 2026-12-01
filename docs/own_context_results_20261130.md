# Own context receipt and complete grid collection 2026 11 30

The separate own-context experiment now has an offline artifact export/receipt
path and a read-only complete-grid collector. These are verified with small
software fixtures. **The declared twelve-chain study and its 400 fixed-policy
episodes have not run.** The fresh source-pinned Colab bundle remains next.

Follow-up: the [fresh Colab handoff](own_context_colab_handoff_20261130.md)
is now prepared separately, using this milestone's pinned producer/source
with distinct notebook/helper checksums. User runtime checks and research
execution remain pending.

The [protocol](../experiments/configs/own_context_v1.json), primary nominal
QR-CVaR mean episode-cost comparison, model-CVaR tail guard, cost/reward,
weights, physical models and independent vehicle actors remain unchanged.
The [energy per on-time result](deadline_energy_metric.md) stays supplementary,
reported beside deadline compliance and MEC workload for all seeds/profiles.
Changing the primary endpoint requires a separate explicit protocol decision;
a favorable supplementary value does not replace the current criterion.

## Journal and reference verification

[own_context_results.py](../experiments/own_context_results.py) accepts only
the distinct own-context session purpose, protocol keys, mode signatures and
individual-return contracts. It checks the complete recorded source/runtime,
seed sequences, fixed final budget, standard behavior and all other contract
fields with canonical JSON identity, preserving Boolean/integer distinctions.
It does not compare an archived producer to the current auditor's source or
Windows runtime. An explicit expected source digest can pin the Colab bundle.

For each available chain it verifies every journal commit and artifact hash,
phase order, chunk/episode/update budgets, complete task drain, per-owner
cost reconciliation, the client full-drain/empty-outstanding proof, recorded
scene manifests/fingerprints/task counts, and validation's zero exploration,
unchanged training clock and absence of optimizer updates. Training histories
must share the same exogenous scene prefixes across all modes/seeds/algorithms.
Final validation IDs, seeds and fingerprints must match across all models
and shared references.

The collector reads metadata and checkpoint **bytes for hashes**, without
deserializing tensors, constructing a learner, generating a scenario or
running a trajectory. It validates recorded proofs/manifests; it does not
reproduce physical simulations, prove authenticity of logs or inspect internal
checkpoint metadata/tensors. Exact checkpoint continuation remains the tested
producer driver's responsibility. Client proofs come from saved episode
records; a bare checkpoint does not substitute for the journal.

All five fixed policies must be present on the declared profiles/cases, with
their original purpose, source/runtime and own-context result-receipt proof.
Their configuration records are preserved. A reference's actual scenario
manifest must hash to its fingerprint and agree with the recorded protocol,
seed and offered task count. References are shared once, rather than repeated
per seed/mode. Old SNR-study references cannot be relabeled as these executions.
Inputs and reference bytes are checked again after assembling the report.

A narrow private hook shares the legacy journal progress reader: its original
default purpose and validation behavior are retained. Legacy public APIs,
producer/session code and serialized producer formats are unchanged. The
legacy SNR comparison is not renamed or called with own-context variant labels.

## Complete grid and reporting rules

The default plan remains two modes x two QR algorithms x seeds 11/29/47,
500 training episodes each and final-only evaluation on 20 cases in each of
nominal/high_load/fast_servers/harsh_channel. All 7360 physical episodes remain
planned: 6000 training, 960 learned validation and 400 fixed references.

Missing or partial chains produce **progress only**: no partial model table,
primary comparison or seed aggregation. A fully trained chain whose final
validation was not committed remains incomplete. A complete learned grid
without reference data has explicit `awaiting_references` status and no greedy
comparison. An incompatible/corrupt present input raises an error, rather than
being silently removed. No missing chain, failed seed or difficult profile is
discarded to form a comparison.

Once complete, reports preserve:

- all final model/profile rows, separate episode-cost mean/CVaR and paired
  per-case own-minus-zero cost differences;
- arithmetic mean and sample SD of paired seed differences for the unchanged
  nominal primary comparison and tail guard, without automatic model adoption;
- supplementary energy numerator/denominator totals and every episode's
  on-time-energy row, deadline compliance, final-MEC workload share, direct-MEC
  and fallback fractions;
- all five shared fixed-policy/profile summaries and per-model greedy gaps;
- separate across-seed statistics, keeping undefined energy ratios and their
  seed values visible rather than averaging only favorable/defined seeds.

Cost risks stay per model/profile; a mean of model CVaRs is not a pooled seed
tail. Energy ratios sum numerators and on-time counts within one fixed
model/profile, then remain separate across seeds/profiles. MEC workload is
the existing mean final-executor CPU-workload share across nonempty episodes,
not absolute load or utilization. No best checkpoint, objective change,
adaptive training extension, significance test or superiority claim is made.

Read a study using a fresh JSON destination **outside** its input directory:

```text
python -m experiments.own_context_results --study-dir PATH_TO_OWN_CONTEXT_STUDY --output reports/NEW-own-context-summary.json --expected-source-sha256 PRODUCER_SOURCE_SHA256
```

The optional `render_markdown(report)` renders every model/reference row or
progress-only status for human review. The CLI performs collection only; it
has no training, resume, reference-execution or held-out test action.

## Offline artifact handoff

[own_context_artifacts.py](../experiments/own_context_artifacts.py) exports
either one complete committed session prefix (including partial training
progress) or the completed shared reference directory. It first validates
the journal/report, then stores exact original bytes and a hashed inventory
under a distinct ZIP root. It neither advances the training budget nor changes
the producer source identity. The exported identity includes the original
source/runtime and contract/progress or reference execution count.

```text
python -m experiments.own_context_artifacts export --directory PATH_TO_CHAIN --archive PATH_TO_NEW_SESSION_ZIP
python -m experiments.own_context_artifacts export --kind references --directory PATH_TO_REFERENCES --archive PATH_TO_NEW_REFERENCE_ZIP
python -m experiments.own_context_artifacts receive --archive PATH_TO_ZIP --directory PATH_TO_FRESH_RECEIVED_DIRECTORY --expected-archive-sha256 EXPORTED_ARCHIVE_SHA256 --expected-source-sha256 PRODUCER_SOURCE_SHA256
```

Export prints the archive SHA256. Keep it separately when transferring files.
Receipt checks that supplied digest, portable paths, unique members, file
types, bounded sizes (256 MiB payload, 4096 files), CRC and each payload hash.
It rejects traversal, symlinks, unknown files and contradictory manifests.
All payloads are staged and semantically checked before publishing a fresh
destination. Existing directories/archives are never replaced. A destination
write failure preserves partial evidence; retry into a different fresh path.
An interrupted, uncommitted journal step cannot be exported as a verified
prefix; use the existing explicit recovery process into a new directory first.

Checksums detect corruption and bind the copied bytes. They are not signatures
or proof of producer authenticity. These operations are offline and use no
network, credentials or tensor deserialization. The received payload can be
placed at `<study>/<mode>/<algorithm>/seed-<seed>` or `<study>/references`,
after which the full collector verifies its placement and all shared controls.

## Verification and next boundary

Twenty-one new tests cover the whole small multi-seed/multi-profile grid,
pairing and primary arithmetic, zero on-time retention, missing/partial data,
frozen validation, rehashed false/integer client proofs, source/runtime/scope
drift, manifest and owner-cost inconsistencies, corrupted checkpoints, exact
session/reference ZIP round trips and unsafe or inconsistent received files.
They also prohibit new episodes/tensor loading during collection and verify
that Python, NumPy and Torch RNG states and every input file remain unchanged.

The final repository suite completed **692 tests: 691 passed and one skipped**
in 194.3 seconds. The skip is the existing Windows symbolic-link capability
test; no learning/collection test was skipped. An additional current-protocol
read-only check reports all twelve chains as missing, no performance rows and
the unchanged 7360-episode plan, without creating a research input directory.
Metadata preflight passed; no source ZIP/notebook was built or launched here.

The preparation Python source SHA256 is
`4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd`.
Own-context protocol SHA256 remains
`e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e`;
scenario protocol SHA256 remains
`0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22`.
The new preparation source is separate from every archived producer identity.

The full-suite result and source/config/document/test hashes are retained in
ignored `reports/own-context-collection-preparation-20261130/` and
`reports/own-context-results-full-tests-20261130.log`. These are preparation
and software-fixture evidence, not research performance results.

Next: commit/push this verified milestone with Amir's authorization, then
prepare the fresh immutable Colab source/notebook, metadata preflight, plan,
Drive continuation and a small user-run development check. Preserve any
existing external session's immutable source/runtime instead of replacing its
source to add these offline tools. Main training remains a later calibrated,
frozen-protocol Colab milestone; notify Amir before starting it.
