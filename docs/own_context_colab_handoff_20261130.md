# Own context Colab handoff preparation 2026 11 30

The output-empty [notebook](../notebooks/colab_own_context.ipynb),
[handoff helper](../notebooks/own_context_colab.py),
[offline bundle builder](../notebooks/prepare_own_context_colab.py) and
[Persian guide](../notebooks/own_context_colab_guide_fa.md) are verified.
A ready folder is retained under ignored
`reports/colab-own-context-handoff-bc5c7ff-20261130/`.
**No user Colab runtime check, research chain, 400-reference run, main training
or held-out evaluation has started in this milestone.**

Follow-up 2026-12-01: the separate user-run small check and its archive have
now passed [received-artifact verification](own_context_colab_smoke_verification_20261201.md).
The source/helper/notebook package is unchanged. Research chains, shared
references, main training and held-out evaluation remain unstarted.

First Amir uploads the matching notebook, `source.zip` and helper, runs source
verification, preflight and plan, optionally mounts Drive, then sends those
outputs. After review, the separate small runtime check precedes full chains.
Remind Amir about commit/push before advancing to that user-run milestone.

## Producer and handoff identities

The immutable producer is commit
`bc5c7ff05e15efa61a15d0c9dc2d073f7825830a`, Python-source SHA256
`4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd`.
Own-context/scenario protocol fingerprints remain
`e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e` and
`0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22`.
The builder uses local `git archive` for that exact commit, without git
mutation, network or publishing. Source/protocol digests are rechecked.

New orchestration files live under `notebooks/`, outside the defined
`src/**/*.py` plus `experiments/*.py` producer-source fingerprint. Their
separate checksums enter the manifest. The rendered notebook verifies the
whole ZIP and helper bytes before extraction/loading, also binding archived
JSON/configuration bytes. New handoff bytes are not claimed to exist in commit
`bc5c7ff` or its Python digest. The complete handoff identity is the producer
plus the separately hashed notebook/helper/guide manifest.

The template's empty transfer-digest placeholders are filled in the matching
bundle copy. The embedded verifier is exactly the existing
[colab_source.py](../experiments/colab_source.py). Unsafe members, source
mismatches and existing extraction roots fail. Stale project imports require
a fresh runtime. No credentials or dependency installation are used.

Reproduce into a new directory from the repository root:

```powershell
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m notebooks.prepare_own_context_colab --output-dir reports/NEW-own-context-handoff
```

Files: `source.zip`, rendered `colab_own_context.ipynb`, `own_context_colab.py`,
`START_HERE_FA.md` and `manifest.json`. Earlier bundles are preserved.
Checksums detect transfer corruption, not authenticity; keep the manifest
with the reviewed package. Do not reuse the older SNR-study ZIP.

## Gates and small runtime check

All flags start false: tests, Drive, small execution/verification, study,
references, export, download and collection. With matching uploads, Run all
performs source/preflight/plan preparation and skips those actions. Optional
setup tests cover only source/runtime metadata, not learning fixtures.
Preflight errors remain visible; packages are not installed automatically.

Before actions the helper rechecks source, exact runtime, protocols, Drive
readiness and disjoint absolute Drive subfolders. Small training, study and
reference execution cannot be enabled simultaneously. One writer per output
directory is required; this is not distributed locking or a Drive durability
guarantee. Existing producer/checkpoint guards remain in force.

Set controls in a new Colab cell: rerunning configuration resets readiness.
Bootstrap is fresh-only; after pausing in a live runtime rerun only execution.
After losing a runtime, upload the same package, extract fresh, mount Drive
and explicitly resume the same output. Incompatible runtimes fail closed.
Preserve incomplete writes and use verified-prefix recovery into a new
directory as described in
[the session workflow](colab_development.md#explicit-recovery-and-storage-limits).

The small check invokes only `own_issued_context / qr_dqn_cvar / seed 11`:
four fresh nominal training episodes plus one validation case per profile,
eight physical episodes for one model, no fixed references. It changes only
revision, budget, seed set and checkpoint cadence in a separate immutable
protocol. Network, optimization, physics, costs, returns and profiles stay fixed.
The protocol family retains both mode/QR definitions, but only that one chain
is invoked; metadata explicitly reports its single-model scope.

First use `SMOKE_RESUME=False`; subsequent calls use true, with a default cap
of one episode per invocation. The total stays four and final validation is
mandatory/frozen. Verification requires complete committed drain, the correct
mode/algorithm/seed, the same source/runtime and positive gradient updates.
A manually set `SMOKE_VERIFIED=True` is insufficient: study/reference gates
re-read proof. Small-model checkpoints/replay/results never initialize or
contribute data to the study, whose new chains initialize afresh.

## Study, exports and reporting

After receiving/reviewing the small check, the opt-in study path invokes one
chain at a time, with the unchanged final-only 500-episode protocol and
ten-episode invocation cap. All 12 chains and 7360 physical executions remain
planned. Five unchanged references require a separate fresh directory and
explicit gate, with no automatic rerun of an existing report.

Export validates session/reference source/runtime and uses the existing
artifact exporter. Each call creates a fresh ZIP and checksum receipt.
Download has its own flag. Collection verifies the whole grid read-only and
writes fresh JSON/Markdown outside input, with progress only for missing chains.
Primary mean cost and per-model CVaR remain, with supplementary vehicle energy
per on-time result, deadline compliance and final-MEC workload share. Zero
denominators, all seeds and all profiles remain visible. Method, actor
information, cost, reward, weights and primary criterion are unchanged.

## Verification and next action

Fourteen new tests include a real fresh-process bootstrap of the generated
git-archive bundle: verification/extraction, helper loading, metadata preflight,
planning and all default action cells, without Drive, training or checkpoints.
Wrong ZIP/helper digests fail before extraction in clean processes. Other
fixtures check disabled gates, source/runtime drift, disjoint roots, explicit
resume, preserved controls, invalid proofs, cold study initialization,
references, fresh exports and progress-only collection.

All 77 targeted tests passed in 44.2 seconds, including source/preflight, both
earlier notebooks, own-context continuation and artifact regressions. The
previous 692-test full suite remains the producer milestone's evidence; it
was not rerun for these orchestration-only additions. No producer Python,
protocol JSON or earlier notebook changed.

Evidence remains in ignored
`reports/colab-own-context-handoff-verification-20261130/` and
`reports/own-context-colab-final-tests-20261130.log`. Local checks do not prove
Amir's future Linux/Drive runtime works. After committing/pushing this milestone
with authorization, receive preflight/plan, then review the small run/archive.
Main training remains a later announced Colab milestone after calibration
and freezing the paper protocol.
