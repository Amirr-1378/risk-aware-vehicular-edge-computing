"""Verify shared V2V attenuation and the matched blockage-order control."""

import math
import unittest
from collections import Counter

from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.scenarios.v2v_blockage import BLOCKED_GAIN, PROFILES, TRAJECTORY_BLOCK_SLOTS, with_blockage


class V2VBlockageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = SVLoadEvaluation().case("nominal", 0)[0]
        cls.persistent, cls.shuffled = (with_blockage(cls.scene, p, seed=13) for p in PROFILES)

    def test_control_preserves_each_links_blockage_counts_and_reorders_states(self):
        persistent, shuffled = (dict(x.gain_trace) for x in (self.persistent, self.shuffled))
        self.assertEqual(persistent.keys(), shuffled.keys())
        self.assertEqual(Counter(uid for uid, _ in persistent), {u.vehicle_id: 2 for u in self.scene.users})
        self.assertEqual(self.persistent, with_blockage(self.scene, PROFILES[0], seed=13))
        self.assertNotEqual(persistent, shuffled)
        for key, levels in persistent.items():
            self.assertEqual(len(levels), self.scene.configuration.max_episode_slots)
            for start in range(0, len(levels), TRAJECTORY_BLOCK_SLOTS):
                stop = start + TRAJECTORY_BLOCK_SLOTS
                self.assertEqual(Counter(levels[start:stop]), Counter(shuffled[key][start:stop]))

    def test_both_directions_attenuate_and_v2i_and_rng_are_unchanged(self):
        normal, exposed = self.scene.environment(), self.persistent.environment()
        normal.reset(seed=51)
        exposed.reset(seed=51)
        self.assertAlmostEqual(10 * math.log10(BLOCKED_GAIN), -18.)
        traces = dict(self.persistent.gain_trace)
        for slot in range(10):
            for (uid, sid, direction), link in normal.wireless.links.items():
                altered = exposed.wireless.links[uid, sid, direction]
                scale = traces[uid, sid][slot] if (uid, sid) in traces else 1.
                self.assertEqual(link.fading_power_gain_linear, altered.fading_power_gain_linear)
                self.assertAlmostEqual(altered.sinr_linear, scale * link.sinr_linear)
                self.assertAlmostEqual(altered.large_scale_sinr_linear, scale * link.large_scale_sinr_linear)
            normal.step({uid: 0 for uid in normal.observations})
            exposed.step({uid: 0 for uid in exposed.observations})
