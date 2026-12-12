import unittest

import numpy as np

from detect_phases import intervals, sit_to_stand_phases, turn_bouts


class PhaseDetectionTests(unittest.TestCase):
    def test_opposite_turns_remain_separate(self):
        t = np.arange(0, 12, 1 / 128)
        yaw = np.interp(t, [0, 0.6, 4.5, 4.7, 8.2, 12], [0, 0, -350, -350, 10, 10])
        bouts = turn_bouts(yaw, t, 128, threshold=20, min_angle=110)
        self.assertEqual([direction for _, _, direction in bouts], ["right", "left"])
        self.assertLess(t[bouts[0][1]], t[bouts[1][0]])

    def test_sit_to_stand_cycles_end_in_standing(self):
        t = np.arange(0, 9, 1 / 128)
        thigh = np.interp(t, [0, 0.6, 1.5, 2.2, 3, 3.8, 4.5, 5.2, 6, 9],
                          [0, 0, 55, 55, 2, 2, 58, 58, 2, 2])
        angles = np.zeros((len(t), 4))
        angles[:, 3] = thigh
        trial = dict(t=t, fs=128, sensors={"6306": {"angles": angles},
                                            "6307": {"angles": angles}}, posture="standing")
        task, _, _ = sit_to_stand_phases(trial)
        phases = [r["phase"] for r in intervals(task, t, "task")]
        self.assertEqual(phases.count("lowering"), 2)
        self.assertEqual(phases.count("rising"), 2)
        self.assertEqual(phases[-1], "standing")


if __name__ == "__main__":
    unittest.main()
