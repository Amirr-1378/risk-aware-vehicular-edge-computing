# Logged training-return diagnostic specification

Declared 2026-11-28, before numerical inspection with this reader. This is a
separate retrospective diagnostic following the completed [training-input
audit](budget_training_diagnostic_results_20261128.md), not an extension or
selection of the completed learning-budget study.

## Fixed evidence and cohort

Use all twelve archived chains: linear_v3/log_snr_v4, neutral QR/QR-CVaR,
seeds 11/29/47. Preserve producer source
`2abe684318cd33323bb2e94a5db41a2bef7e974028fc56355a607b8bde8a50a6`
and its exact runtime separately from the new auditor source/runtime.
Read initialization and final checkpoints without resuming. Retain all
checkpoint cost, encoder, scope, metadata, Torch and journal guards.

Require the same twenty complete training episodes (indices 480–499) and
339 episode/user/task keys as the prior audit. Their cohort identity is
`4aed54b18ef631861008a7a34f0edf7d745dbc8bc75ae4228ecd3785b5c06738`.
Require every decision in these episodes in final replay, reconstructing
wrapped insertion chronology before matching repeated task identifiers.
Do not filter, replace, resample or shrink the cohort based on outcomes.
Keys and exogenous scenarios match across arms; actions, states and returns
belong to each arm's own historical trajectory and need not match.

Validation files may be read/hashed for journal integrity, but their outcomes
must not enter diagnostic selection, returns or analytics. No held-out test
access, new trajectories, actor calls, replay sampling, updates or training.
Check source hashes and model/optimizer/replay/RNG state before and after.
Save fresh outputs outside source evidence. Never overwrite the hard-linked
archive collection. Record an ignored declaration with this specification's
hash and current auditor source hash before actual diagnostic forwards.

## Per-owner logged return and accounting

Group transitions by episode and User Vehicle, then order by start slot.
For consecutive decisions require exact next-observation identity and
`start_i + duration_i = start_next`. Match recorded task, action, timestamp
and the fixed historical epsilon schedule. Only the final transition in
each owner chain is terminal; it must end at the global episode boundary.
Every selected task must have one historical decision and one transition.

For the interval beginning at decision i, let c_i be its recorded discounted
cost and b_i its recorded bootstrap discount. Reconstruct backwards:

`G_i = c_i + b_i * G_next`, with `G_next = 0` after termination.

Check b_i is zero for terminal transitions and gamma^duration otherwise.
Cost includes all tasks owned by that user during the interval, not only the
task in the observation. G is accumulated dimensionless individual cost,
measured relative to its own decision start; it is neither system cost nor
an isolated task's cost. Check ordinary interval costs against the closed
transition ledger and sum(gamma^start_i * c_i) against its absolute-slot
discounted ledger. Check prefix + closed = total in both ledgers, and summed
user totals against episode cost. At gamma=1, the first G is total minus
prefix. Pre-decision prefix costs are sunk and excluded. Support gamma in
[0,1] without dividing by gamma; the archived protocol uses gamma=1.

## Fixed descriptive comparisons

For each initial/final network, evaluate the same historical observations
and take quantiles of the **historically recorded action**. Keep original
quantile indices for pinball and coverage; do not sort away crossings.
For N quantiles, tau_i=(i+.5)/N. Report:

- predicted mean, G, signed mean-minus-G, mean absolute discrepancy and
  fraction of predicted means above G;
- pinball averaged over samples and quantiles:
  rho_tau(G-q)=tau*abs(G-q) for G>=q, else (1-tau)*abs(G-q);
- marginal fractions G<q and G<=q, exact ties and distance of tau outside
  that interval. Ties are not broken randomly;
- all samples, terminal/nonterminal, and observations where the current
  configured masked choice matches/differs from the historical action.

Pinball is the ordinary quantile score, not the Huber training loss, and its
mean-over-N normalization differs from the learner's sum-over-N loss.
Prediction arithmetic uses the existing float32 network/scorer; descriptive
Python reductions use float64. No cross-runtime bitwise equivalence is
claimed. Retain predicted upper-CVaR as a point description only. Do not
compare it with a pooled tail of different states' logged G as a policy-CVaR
estimate. No alternative action has an observed outcome here.

## Interpretation boundary and next decisions

Continuation follows changing historical weights, epsilon exploration and
other users' historical actions. Even when a present choice matches the
recorded action, subsequent actions need not follow the present policy.
These are logged behavior returns, not current-policy Q-values or
counterfactual rankings. Repeated training states and overlapping future
costs are dependent. Marginal coverage and pinball describe retrospective
agreement; they do not establish conditional/held-out calibration,
significance, causal failure attribution or a CVaR-optimal policy.

No teacher/policy labels are added to training, no replay is modified, and no
checkpoint/seed/representation is selected. Independent User Vehicle
decisions, information-only MEC, individual returns, cost v2, plain EDF,
QR-DQN + CVaR .9/.5 and all physical models remain fixed. Main training is
still a later explicitly announced Colab milestone, after calibrated
parameters and a frozen paper protocol. Results should narrow the next
bounded diagnostic before any new training plan.
