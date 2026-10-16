import unittest

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - fallback keeps the test portable
    cv2 = None

from src.metrics import (
    cf_effect_iou,
    cf_preserve_iou,
    evaluate_rollout,
    paired_cf_effect_iou,
    paired_cf_preserve_iou,
    region_cf_effect_iou,
)


def make_case():
    t, h, w = 4, 16, 16
    source = np.zeros((t, h, w, 3), dtype=np.uint8)
    for i in range(t):
        source[i, :, :, 0] = i * 10
        source[i, 6:10, 2:6] = (0, 0, 200)
    target = source.copy()
    target[2:, 6:10, 2:6] = 0
    target[2:, 6:10, 10:14] = (0, 200, 0)
    source_mask = np.zeros((t, h, w), dtype=bool)
    target_mask = np.zeros((t, h, w), dtype=bool)
    source_mask[:, 6:10, 2:6] = True
    target_mask[:2, 6:10, 2:6] = True
    target_mask[2:, 6:10, 10:14] = True
    unaffected = np.ones((t, h, w), dtype=bool)
    unaffected[:, 6:10, 2:14] = False
    source_traj = np.tile([[3.5, 7.5]], (t, 1))
    target_traj = np.asarray([[3.5, 7.5], [3.5, 7.5], [11.5, 7.5], [11.5, 7.5]])
    contact = np.asarray([False, False, True, True])
    return source, target, source_mask, target_mask, unaffected, source_traj, target_traj, contact


def box_blur(video):
    padded = np.pad(video.astype(np.float32), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    return sum(padded[:, dy:dy + video.shape[1], dx:dx + video.shape[2]]
               for dy in range(3) for dx in range(3)) / 9.0


def generated_perturbation(video, seed=5):
    rng = np.random.default_rng(seed)
    x = video.astype(np.float32) / 255.0
    noise = rng.normal(0, 3 / 255.0, x.shape).astype(np.float32)
    x = np.clip(x + noise, 0, 1)
    x = np.roll(x, 1, axis=2)
    x = np.clip(box_blur(x), 0, 1)
    if cv2 is not None:
        compressed = []
        for frame in (x * 255).astype(np.uint8):
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise AssertionError("JPEG test encoding failed")
            compressed.append(cv2.imdecode(encoded, cv2.IMREAD_COLOR).astype(np.float32) / 255.0)
        x = np.stack(compressed)
    else:
        x = np.round(x * 255 / 3) * 3 / 255.0
    return np.clip(x, 0, 1)


class MetricOrderingTest(unittest.TestCase):
    def test_identity_source_copy_and_perfect_ordering(self):
        source, target, source_mask, target_mask, unaffected, source_traj, target_traj, contact = make_case()
        identity = np.repeat(source[:1], len(source), axis=0)
        # Make the identity baseline physically wrong in its *motion*, rather
        # than merely shifted in absolute image coordinates. PES aligns the
        # first jointly tracked frame by definition, so a constant placement
        # offset must not change its score.
        identity_traj = np.asarray([[0.0, 0.0], [0.0, 0.0], [-8.0, 0.0], [-8.0, 0.0]])
        source_copy = source.copy()
        perfect = target.copy()

        identity_score = evaluate_rollout(
            identity, target, source, pred_trajectory=identity_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=None, gt_contact=contact, unaffected_mask=unaffected,
            pred_mask=source_mask, gt_mask=target_mask, gt_no_mask=source_mask)
        copy_score = evaluate_rollout(
            source_copy, target, source, pred_trajectory=source_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=None, gt_contact=contact, unaffected_mask=unaffected,
            pred_mask=source_mask, gt_mask=target_mask, gt_no_mask=source_mask)
        perfect_score = evaluate_rollout(
            perfect, target, source, pred_trajectory=target_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=contact, gt_contact=contact, unaffected_mask=unaffected,
            pred_mask=target_mask, gt_mask=target_mask, gt_no_mask=source_mask,
            pred_no_intervention_video=source)

        self.assertGreater(perfect_score["pes"], copy_score["pes"])
        self.assertGreater(copy_score["pes"], identity_score["pes"])
        self.assertGreater(perfect_score["region_cf_effect_iou"], copy_score["region_cf_effect_iou"])
        self.assertGreater(copy_score["unaffected_fidelity"], identity_score["unaffected_fidelity"])
        self.assertEqual(perfect_score["contact_time_error"], 0.0)
        self.assertTrue(copy_score["contact_missed"])

    def test_generated_noise_shift_blur_and_compression_keep_pair_order(self):
        source, target, _, _, _, _, _, _ = make_case()
        pred_int = generated_perturbation(target)
        pred_no = generated_perturbation(source)
        gt_int = target.astype(np.float32) / 255.0
        gt_no = source.astype(np.float32) / 255.0
        effect = paired_cf_effect_iou(pred_int, pred_no, gt_int, gt_no)
        preserve = paired_cf_preserve_iou(pred_int, pred_no, gt_int, gt_no)
        copy_effect = paired_cf_effect_iou(gt_no, gt_no, gt_int, gt_no)
        copy_preserve = paired_cf_preserve_iou(gt_no, gt_no, gt_int, gt_no)
        self.assertGreater(effect, copy_effect + 0.2)
        self.assertGreater(preserve, copy_preserve + 0.1)

    def test_appearance_only_edit_does_not_score_physical_effect(self):
        source, target, _, _, unaffected, source_traj, target_traj, contact = make_case()
        appearance_only = source.copy()
        appearance_only[2:, 6:10, 2:6] = (255, 255, 0)
        score = evaluate_rollout(
            appearance_only, target, source, pred_trajectory=source_traj, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=None, gt_contact=contact, unaffected_mask=unaffected)
        self.assertLessEqual(score["pes"], 0.0)

    def test_pes_uses_alignment_relative_motion(self):
        source, target, _, _, _, source_traj, target_traj, contact = make_case()
        shifted_target = target_traj + 100.0
        shifted_source = source_traj + 100.0
        score = evaluate_rollout(
            target, target, source, pred_trajectory=shifted_target,
            gt_trajectory=target_traj, null_trajectory=shifted_source,
            pred_contact=contact, gt_contact=contact,
        )
        self.assertEqual(score["pes"], 1.0)
        self.assertEqual(score["pes_objects_scored"], 1)

    def test_frame_mismatch_and_lost_object_are_explicit(self):
        _, target, _, _, _, source_traj, target_traj, contact = make_case()
        short = source_traj[:-1].copy()
        short[1] = np.nan
        score = evaluate_rollout(
            target, target, target, pred_trajectory=short, gt_trajectory=target_traj,
            null_trajectory=source_traj, pred_contact=None, gt_contact=contact)
        self.assertTrue(score["frame_length_mismatch"])
        self.assertEqual(score["frames_pred"], 3)
        self.assertGreater(score["trajectory_missing_frames"], 0)
        self.assertGreater(score["trajectory_lost_frames"], 0)
        self.assertEqual(score["contact_time_error"], 4.0)

    def test_default_threshold_regression_and_empty_effect_semantics(self):
        source, target, source_mask, target_mask, _, source_traj, target_traj, contact = make_case()
        gt_int = target.astype(np.float32) / 255.0
        gt_no = source.astype(np.float32) / 255.0
        common = dict(
            gt_intervention_video=gt_int,
            gt_no_intervention_video=gt_no,
            pred_trajectory=target_traj,
            gt_trajectory=target_traj,
            null_trajectory=source_traj,
            gt_contact=contact,
        )
        perfect = evaluate_rollout(gt_int, pred_no_intervention_video=gt_no, **common)
        no_effect = evaluate_rollout(gt_no, pred_no_intervention_video=gt_no, **common)
        rng = np.random.default_rng(17)
        random_int = np.clip(gt_int + rng.normal(0, 0.2, gt_int.shape), 0, 1)
        random_no = np.clip(gt_no + rng.normal(0, 0.2, gt_no.shape), 0, 1)
        random_noise = evaluate_rollout(random_int, pred_no_intervention_video=random_no, **common)

        self.assertFalse(perfect["gt_change_empty"])
        self.assertGreater(perfect["paired_cf_effect_iou"], 0.9)
        self.assertGreater(perfect["paired_cf_preserve_iou"], 0.9)
        self.assertLess(no_effect["paired_cf_effect_iou"], 0.1)
        self.assertLess(random_noise["paired_cf_preserve_iou"], 0.2)
        self.assertEqual(cf_effect_iou(gt_int, gt_int, gt_no), 1.0)
        self.assertEqual(cf_effect_iou(gt_no, gt_int, gt_no), 0.0)
        self.assertGreaterEqual(cf_preserve_iou(gt_int, gt_int, gt_no), 0.9)
        empty = np.zeros_like(source_mask)
        self.assertEqual(region_cf_effect_iou(empty, empty, empty), 1.0)
        self.assertEqual(region_cf_effect_iou(source_mask, empty, empty), 0.0)

    def test_change_threshold_is_normalized_and_validated(self):
        source, target, _, _, _, source_traj, target_traj, _ = make_case()
        with self.assertRaises(ValueError):
            evaluate_rollout(
                target, target, source, pred_trajectory=target_traj,
                gt_trajectory=target_traj, null_trajectory=source_traj, change_threshold=1.0)


if __name__ == "__main__":
    unittest.main()
