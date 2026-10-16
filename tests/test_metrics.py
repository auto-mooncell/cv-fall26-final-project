import unittest

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - fallback keeps the test portable
    cv2 = None

from src.metrics import evaluate_rollout, paired_cf_effect_iou, paired_cf_preserve_iou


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
        identity_traj = np.zeros_like(source_traj)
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


if __name__ == "__main__":
    unittest.main()
