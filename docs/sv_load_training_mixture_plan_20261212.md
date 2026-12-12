# Paired training-distribution study for internal SV load

This development protocol tests whether training exposure to SV self-load
stress improves how QR-DQN + CVaR predicts remaining cost and selects
destinations. The frozen replay found larger first-decision errors in all
four stress profiles, even with recent snapshots. The experimental
contrast changes training scenes through the SV self-load process and
holds the actor, observations, and objective fixed.
[Frozen return calibration](sv_load_return_calibration_20261210.md)

## Training inputs and budget

| Training profile | Nominal-only arm | Nominal/SV mixture arm |
| --- | ---: | ---: |
| Nominal | 500 | 300 |
| Bursty moderate | 0 | 50 |
| Bursty severe | 0 | 50 |
| Busy-start moderate | 0 | 50 |
| Busy-start severe | 0 | 50 |
| Total per agent seed | 500 | 500 |

The mixture preserves a majority of nominal episodes and represents both
severity levels of both SV stress families equally. A reproducible shuffle
within each block of ten places six nominal episodes and one of every stress
profile. The count and block schedule are fixed before any new results.
Training inputs use fresh traces from the SV load processes and nominal
settings in the frozen protocol. The separate `high_load` profile increases user task
arrivals from 3 to 12 tasks/s per user and keeps MEC background at 10%.
It remains an evaluation profile.
[Frozen scenario protocol](sv_load_frozen_evaluation_20261210.md)

For each agent seed in 11, 29 and 47, start both arms from the same
initial weights with empty replay and fresh optimizers. The two arms
reuse the task arrivals, motion, channel seed and episode index. Use
named seed streams independent of the original training and validation
inputs. Queueing, radio links used and episode drain length may differ
as policies act. The 500-episode budget gives identical offered-task
traces. Keep the existing slot-based epsilon schedule, transition-based
warm-up and one update per eligible transition. Record simulated slots,
transitions and gradient updates to expose actual training effort.

Both arms use the existing own-issued context, individual returns,
per-slot gamma 1, 51 quantiles, CVaR confidence 0.9 and risk weight 0.5.
QR-DQN + CVaR selects a destination independently on the User Vehicle.
The MEC supplies information. The action space is one MEC and valid
SVs with the existing MEC fallback. The objective remains combined
cost v2 with weights 0.60, 0.25 and 0.15.

## Validation and interpretation

Evaluate the final checkpoint at episode 500, using epsilon zero on
the same 400 paired development cases across all ten profiles. All five
fixed policies, including combined-cost greedy, use their verified
historical results on those exact cases. This keeps the original fixed
policies as an external reference to both new arms. Validation results
from this cohort are already known for earlier checkpoints. The new
comparison is development evidence, and the held-out test stays closed.

- Use the mean episode total cost as the primary metric. For this
  training-distribution comparison, compute mixed minus nominal-only
  within each agent seed and SV stress profile. Average the differences
  with equal weights for all three seeds and four stress profiles.
- Report the CVaR at 0.9 of each model/profile's 40 episode costs and
  compare the equal-weight means of those CVaRs. Interpret lower stress
  mean cost as an overall improvement for this comparison only if
  stress CVaR and nominal mean cost are also nonincreasing at the
  aggregate level. Document individual seed and profile regressions
  alongside that aggregate, including nominal CVaR.
- Report mean cost, CVaR, vehicle energy per result delivered by deadline,
  deadline compliance and final MEC CPU workload share for every seed and
  profile. Compute the energy ratio from summed vehicle energy and the
  total on-time result count. Keep the eligibility and undefined-ratio
  rules from the original study. Greedy comparisons use the existing
  case-matched outputs. The historical twelve-model study retains its
  original primary comparison and reporting.
- Use the saved selected-action quantiles and same-owner realized
  returns for a separate diagnostic. Report signed mean error, absolute
  error, quantile loss and empirical q90 coverage for all decisions, first
  decisions and decisions in the first 300 ms with snapshots at most
  20 ms old. Calibration describes executed actions and should be
  interpreted separately from the performance comparison.

## Execution readiness

The plan contains six model chains, 3,000 training rollouts and 2,400
learned validation rollouts. The planning command executes zero
rollouts. It prints the complete training sequence, validation seeds,
agent configuration and reporting rules.

```powershell
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe -m experiments.sv_load_training_plan --plan
```

Protocol SHA256 is
`d3ded079da578674a6b31bb49996454232e92c0ec8acfc5688e6533392c8653f`.
The original validation summary matches
`048615e9ce37ca86ac295a8ac8f1d698a0da5bf6f786a3b2b69bb6a420304946`.
The planning checks verified the seed grid, block counts and paired
scenario inputs for all five training profiles. The 23 focused tests
passed.

The next implementation step is a separate resumable Colab driver,
with a new source identity and independent output directory for each
arm/seed. Before the full development comparison, verify fresh
initialization parity, plan/source identity, checkpoint resume across
the episode boundary, full drain, and capture of the five endpoints
and return diagnostics. Keep the existing results and checkpoint
directories read-only. This milestone prepares the plan only.
[Planning entry point](../experiments/sv_load_training_plan.py)
