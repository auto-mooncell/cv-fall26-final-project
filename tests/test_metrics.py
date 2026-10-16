import unittest

import numpy as np

from src.metrics import evaluate_rollout


def make_case():
    t, h, w = 4, 8, 8
    source = np.zeros((t, h, w, 3), dtype=np.uint8)
    for i in range(t):
        source[i, :, :, 0] = i * 10  # moving episode-specific background
        source[i, 3:5, 1:3] = (0, 0, 200)
    target = source.copy()
    target[2:, 3:5, 1:3] = 0
    target[2:, 3:5, 4:6] = (0, 200, 0)
    unaffected = np.ones((t, h, w), dtype=bool)
    unaffected[:, 3:5, 1:6] = False
    source_traj = np.tile([[1.5, 3.5]], (t, 1))
    target_traj = np.asarray([[1.5, 3.5], [1.5, 3.5], [4.5, 3.5], [4.5, 3.5]])
    contact = np.asarray([False, False, True, True])
    return source, target, unaffected, source_traj, target_traj, contact


class MetricOrderingTest(unittest.TestCase):
    def test_identity_source_copy_and_perfect_ordering(self):
        source, target, unaffected, source_traj, target_traj, contact = make_case()
        identity = np.repeat(source[:1], len(source), axis=0)
        identity_traj = np.zeros_like(source_traj)
        source_copy = source.copy()
        perfect = target.copy()

        identity_score = evaluate_rollout(
            identity, target, source, pred_trajectory=identity_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=None, gt_contact=contact, unaffected_mask=unaffected)
        copy_score = evaluate_rollout(
            source_copy, target, source, pred_trajectory=source_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=None, gt_contact=contact, unaffected_mask=unaffected)
        perfect_score = evaluate_rollout(
            perfect, target, source, pred_trajectory=target_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=contact, gt_contact=contact, unaffected_mask=unaffected)

        self.assertGreater(perfect_score["pes"], copy_score["pes"])
        self.assertGreater(copy_score["pes"], identity_score["pes"])
        self.assertGreater(perfect_score["cf_effect_iou"], copy_score["cf_effect_iou"])
        self.assertGreater(copy_score["unaffected_fidelity"], identity_score["unaffected_fidelity"])
        self.assertEqual(perfect_score["contact_time_error"], 0.0)
        self.assertEqual(copy_score["contact_time_error"], float("inf"))


if __name__ == "__main__":
    unittest.main()
