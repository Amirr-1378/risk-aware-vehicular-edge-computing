# One frozen-model check of deployment risk weight

The mixed-arm models frequently selected MEC with a small deployed score
advantage over the best valid V2V. This pilot tests one practical
adjustment in complete simulator episodes. Change the inference weight
of upper CVaR from 0.50 to 0.25, giving the predicted mean weight 0.75.
Keep CVaR confidence at 0.90. The current QR-DQN + CVaR network,
objective, observation, valid-action mask, independent User Vehicle
decision and MEC fallback are retained. The candidate weight is fixed
before the pilot results. There is one candidate and no weight sweep.
[Score margin results](sv_load_training_score_diagnostic.md)

Use the three verified frozen mixed-arm checkpoints for seeds 11, 29
and 47. For each, the pilot runs the 40 existing validation cases in
nominal and in each of the four SV stress profiles, for 600 new
validation rollouts. The original 0.50 score is represented by the
verified results on the same scenes and channel seeds. The original
ten-profile study remains archived. This is a bounded development check
on the five profiles used by the primary endpoint and nominal guard.

The script pins the input report and checkpoint hashes, matches the
runtime identity, checks each original case fingerprint and channel seed,
and verifies that the learner state remains frozen. Each output row
contains both policies' terminal metrics on the same case. Aggregation
retains mean cost, CVaR, vehicle energy per on-time result, deadline
compliance and completed MEC CPU-workload share. Existing greedy
results are available for the same validation cohort.

For the pilot to pass, require lower mean cost and lower MEC workload
under stress, with stress CVaR and nominal mean cost nonincreasing.
Differences are equal-weight seed/profile averages. Report all three
seeds, all five profiles, and the original greedy comparison alongside
the screen. This criterion applies to the deployment pilot and leaves
the completed training-mixture study's interpretation intact.

The pilot runs in Colab against the original `ad1580c` source and
the verified checkpoints on Drive. It creates a separate JSON output
and leaves training and the held-out split closed.
Local tests passed for the scorer and evaluator. A real validation case
with an earlier archived checkpoint confirmed that switching the
inference weight changes the selected actions and preserves learner
state. The three mixed-model results require the Colab pilot.
[Pilot runner](../notebooks/run_sv_load_risk_pilot.py)
