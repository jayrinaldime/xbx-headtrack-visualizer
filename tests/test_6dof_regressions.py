"""Regression tests for audited 6DoF edge cases (ISSUE-03, ISSUE-06, ISSUE-07)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from track6dof import (  # noqa: E402
    Blob2D,
    HeadTracker6DoF,
    HeadTrackingPipeline,
    OneEuroConfig,
    compute_tracking_led_status,
    euler_to_mat3,
    load_model_config,
)
from track6dof.math3d import m_mul  # noqa: E402


class Test6DoFRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_model_config(REPO_ROOT / "config" / "trackir5_model.json")
        cls.cam = cfg.cameras["trackir5_rev1_rev2"]
        cls.clip = cfg.clips["trackclip_passive"]

    def _project_pose(self, r_pilot, t_pilot, area=500.0):
        pts = self.clip.transform_points(r_pilot, t_pilot)
        return [
            Blob2D(*self.cam.project_pilot_point(pt), area=area)
            for pt in pts
        ]

    def test_issue03_no_mirror_ghost_on_monitor_top_mount(self) -> None:
        """All 75 (tilt, y, yaw0) combinations including y=-100 mm must track +10 deg pitch cleanly."""
        failures = 0
        for tilt in (30.0, 40.0, 45.0, 50.0, 55.0):
            for y_mm in (-100.0, -50.0, 0.0, 50.0, 100.0):
                for yaw0 in (-10.0, 0.0, 10.0):
                    pipe = HeadTrackingPipeline(
                        self.cam, self.clip, enable_smoothing=False
                    )
                    r0 = euler_to_mat3(yaw0, tilt, 0.0)
                    t0 = (0.0, y_mm, 650.0)
                    b0 = self._project_pose(r0, t0)
                    out0 = pipe.update(b0, auto_center_first_frame=True)
                    self.assertIsNotNone(out0)

                    # Pitch head UP by +10 deg
                    r1 = m_mul(euler_to_mat3(0.0, 10.0, 0.0), r0)
                    b1 = self._project_pose(r1, t0)
                    out1 = pipe.update(b1)
                    self.assertIsNotNone(out1)
                    if abs(out1.pitch_deg - 10.0) > 1.0 or abs(out1.yaw_deg) > 1.0:
                        failures += 1
        self.assertEqual(failures, 0, f"Mirror-ghost failures: {failures}/75")

    def test_issue06_post_occlusion_dt_prevents_velocity_spike(self) -> None:
        """Recovering after k occluded frames must pass (k+1)*dt to OneEuro6DoF."""
        pipe = HeadTrackingPipeline(
            self.cam,
            self.clip,
            filter_config=OneEuroConfig(),
            enable_smoothing=True,
        )
        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -80.0, 650.0)
        dt = 1.0 / 120.0
        pipe.update(self._project_pose(r0, t0), dt=dt, auto_center_first_frame=True)

        # Hold 6 occluded frames (50 ms) while head rotates steadily at 60 deg/s (+3 deg total)
        for _ in range(6):
            out_occ = pipe.update([], dt=dt)
            self.assertIsNotNone(out_occ)
            self.assertFalse(out_occ.tracking_valid)

        r1 = m_mul(euler_to_mat3(3.0, 0.0, 0.0), r0)
        out_rec = pipe.update(self._project_pose(r1, t0), dt=dt)
        self.assertIsNotNone(out_rec)
        self.assertTrue(out_rec.tracking_valid)
        # With true dt = 7/120 s (v = 51.4 deg/s), cutoff is ~5.3 Hz; if dt had stayed 1/120 s,
        # false velocity would be 360 deg/s (cutoff ~30 Hz), causing almost no smoothing (yaw > 2.2).
        # Verify recovery is smooth and bounded cleanly between 0 and 3 deg.
        self.assertGreater(out_rec.yaw_deg, 0.8)
        self.assertLess(out_rec.yaw_deg, 2.2)

    def test_issue07_cold_start_rejects_huge_glare_blob(self) -> None:
        """Cold-start acquisition must find the true TrackClip even if a glare blob has 5x larger area."""
        tracker = HeadTracker6DoF(self.cam, self.clip)
        r0 = euler_to_mat3(5.0, 45.0, -3.0)
        t0 = (20.0, -60.0, 680.0)
        true_blobs = self._project_pose(r0, t0, area=400.0)
        glare = Blob2D(u=60.0, v=420.0, area=2500.0)  # 6.25x larger than true reflectors!

        pose = tracker.update([glare, true_blobs[2], true_blobs[0], true_blobs[1]])
        self.assertIsNotNone(pose)
        self.assertAlmostEqual(pose.yaw_deg, 5.0, delta=0.5)
        self.assertAlmostEqual(pose.pitch_deg, 45.0, delta=0.5)
        self.assertAlmostEqual(pose.roll_deg, -3.0, delta=0.5)
        self.assertAlmostEqual(pose.z_mm, 680.0, delta=2.0)

    def test_smart_led_status_feedback_states(self) -> None:
        """Verify smart side-LED bitmasks for locked, glare, missing-left, missing-right, and lost."""
        tracker = HeadTracker6DoF(self.cam, self.clip)
        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -50.0, 650.0)
        b_top, b_left, b_right = self._project_pose(r0, t0)
        pose = tracker.update([b_top, b_left, b_right])
        self.assertIsNotNone(pose)

        # Clean 3-dot lock -> Both Green (0x22)
        st_ok = compute_tracking_led_status([b_top, b_left, b_right], True, self.cam, self.clip, pose)
        self.assertEqual(st_ok.mask, 0x22)
        self.assertEqual(st_ok.code, "locked")

        # Glare (>3 blobs) -> Both Yellow-Green (0x33)
        glare = Blob2D(u=100.0, v=100.0, area=300.0)
        st_glare = compute_tracking_led_status(
            [b_top, b_left, b_right, glare], True, self.cam, self.clip, pose
        )
        self.assertEqual(st_glare.mask, 0x33)
        self.assertEqual(st_glare.code, "glare")

        # Left dot missing (only Top & Right visible) -> Left Red / Right Yellow (0x03)
        st_ml = compute_tracking_led_status([b_top, b_right], False, self.cam, self.clip, pose)
        self.assertEqual(st_ml.mask, 0x03)
        self.assertEqual(st_ml.code, "missing_left")

        # Right dot missing (only Top & Left visible) -> Left Yellow / Right Red (0x21)
        st_mr = compute_tracking_led_status([b_top, b_left], False, self.cam, self.clip, pose)
        self.assertEqual(st_mr.mask, 0x21)
        self.assertEqual(st_mr.code, "missing_right")

        # Off+Green alternative style
        st_ml_og = compute_tracking_led_status(
            [b_top, b_right], False, self.cam, self.clip, pose, partial_style="off_green"
        )
        self.assertEqual(st_ml_og.mask, 0x02)

        # Not detected (0 or 1 blobs) -> Both Red (0x01)
        st_lost = compute_tracking_led_status([], False, self.cam, self.clip, pose)
        self.assertEqual(st_lost.mask, 0x01)
        self.assertEqual(st_lost.code, "lost")

        # Cold-start 2-dot fallback (last_pose=None) must use camera.cx_px cleanly
        st_cold = compute_tracking_led_status(
            [Blob2D(u=150.0, v=200.0), Blob2D(u=200.0, v=240.0)],
            False,
            self.cam,
            self.clip,
            last_pose=None,
        )
        self.assertEqual(st_cold.mask, 0x03)
        self.assertEqual(st_cold.code, "missing_left")

    def test_3_second_occlusion_hold_and_clean_recovery(self) -> None:
        """Losing tracking must hold the last pose smoothly for 3.0 seconds, then expire cleanly."""
        pipe = HeadTrackingPipeline(
            self.cam,
            self.clip,
            enable_smoothing=False,
            max_occlusion_sec=3.0,
        )
        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -50.0, 650.0)
        pipe.update(self._project_pose(r0, t0), dt=1.0 / 120.0, auto_center_first_frame=True)

        # Turn head +28 deg yaw, +12 deg pitch
        r1 = m_mul(euler_to_mat3(28.0, 12.0, 0.0), r0)
        good = pipe.update(self._project_pose(r1, t0), dt=1.0 / 120.0)
        self.assertIsNotNone(good)
        assert good is not None
        self.assertAlmostEqual(good.yaw_deg, 28.0, delta=0.2)

        # Simulate 2.9 seconds of empty FOV (0 blobs, e.g. 58 ticks of 50 ms)
        held = None
        for _ in range(58):
            held = pipe.update([], dt=0.05)
            self.assertIsNotNone(held)
            assert held is not None
            self.assertFalse(held.tracking_valid)
            self.assertAlmostEqual(held.yaw_deg, good.yaw_deg, places=6)
            self.assertAlmostEqual(held.pitch_deg, good.pitch_deg, places=6)
        assert held is not None
        self.assertAlmostEqual(held.occluded_sec, 2.9, delta=0.02)
        self.assertAlmostEqual(held.hold_remaining_sec, 0.1, delta=0.02)

        # Exceed 3.0 s -> hold expires and returns None
        expired = pipe.update([], dt=0.2)
        self.assertIsNone(expired)

        # Re-enter view at neutral -> must lock cleanly onto upright pose (never mirror ghost!)
        recovered = pipe.update(self._project_pose(r0, t0), dt=1.0 / 120.0)
        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertTrue(recovered.tracking_valid)
        self.assertAlmostEqual(recovered.yaw_deg, 0.0, delta=0.2)
        self.assertAlmostEqual(recovered.pitch_deg, 0.0, delta=0.2)
        self.assertAlmostEqual(recovered.roll_deg, 0.0, delta=0.2)

    def test_indefinite_hold_until_3_seconds_continuous_reacquire(self) -> None:
        """Hold position & rotation indefinitely when lost, and only resume after 3.0 s of solid tracking."""
        pipe = HeadTrackingPipeline(
            self.cam,
            self.clip,
            enable_smoothing=False,
            max_occlusion_sec=None,
            reacquire_confirm_sec=3.0,
        )
        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -50.0, 650.0)
        pipe.update(self._project_pose(r0, t0), dt=1.0 / 120.0, auto_center_first_frame=True)

        # Turn to (+32 deg yaw, +10 deg pitch)
        r1 = m_mul(euler_to_mat3(32.0, 10.0, 0.0), r0)
        good = pipe.update(self._project_pose(r1, t0), dt=1.0 / 120.0)
        assert good is not None

        # Lose tracking for 8 full seconds -> must keep holding exact position & rotation!
        for _ in range(160):
            held = pipe.update([], dt=0.05)
            self.assertIsNotNone(held)
            assert held is not None
            self.assertFalse(held.tracking_valid)
            self.assertFalse(held.reacquiring)
            self.assertAlmostEqual(held.yaw_deg, good.yaw_deg, places=6)
            self.assertAlmostEqual(held.pitch_deg, good.pitch_deg, places=6)

        # Return to neutral (0, 0, 0) for only 1.5 s -> MUST STILL HOLD old (+32, +10) pose!
        neutral_blobs = self._project_pose(r0, t0)
        for _ in range(15):
            reacq = pipe.update(neutral_blobs, dt=0.1)
            assert reacq is not None
            self.assertFalse(reacq.tracking_valid)
            self.assertTrue(reacq.reacquiring)
            self.assertAlmostEqual(reacq.yaw_deg, good.yaw_deg, places=6)
            self.assertAlmostEqual(reacq.pitch_deg, good.pitch_deg, places=6)

        # Flicker out for 1 frame -> timer MUST reset back to 0!
        lost_again = pipe.update([], dt=0.05)
        assert lost_again is not None
        self.assertFalse(lost_again.reacquiring)
        self.assertAlmostEqual(lost_again.yaw_deg, good.yaw_deg, places=6)

        # Now track continuously for 2.9 s -> STILL holding
        for _ in range(29):
            reacq = pipe.update(neutral_blobs, dt=0.1)
            assert reacq is not None
            self.assertTrue(reacq.reacquiring)
            self.assertAlmostEqual(reacq.yaw_deg, good.yaw_deg, places=6)

        # Reach 3.0 s continuous valid tracking -> smoothly switches to confirmed live pose (0, 0, 0)!
        confirmed = pipe.update(neutral_blobs, dt=0.1)
        assert confirmed is not None
        self.assertTrue(confirmed.tracking_valid)
        self.assertFalse(confirmed.reacquiring)
        self.assertAlmostEqual(confirmed.yaw_deg, 0.0, delta=0.2)
        self.assertAlmostEqual(confirmed.pitch_deg, 0.0, delta=0.2)

    def test_rotation_only_3dof_zeros_position_preserves_rotation(self) -> None:
        """When rotation_only_3dof=True, X/Y/Z must be 0.0 while Yaw/Pitch/Roll track accurately."""
        pipe = HeadTrackingPipeline(
            self.cam,
            self.clip,
            enable_smoothing=False,
            rotation_only_3dof=True,
        )
        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -50.0, 650.0)
        pipe.update(self._project_pose(r0, t0), auto_center_first_frame=True)

        # Rotate (+22 yaw, +14 pitch, -8 roll) AND lean far (+120 X, +60 Y, -100 Z)
        r1 = m_mul(euler_to_mat3(22.0, 14.0, -8.0), r0)
        t1 = (120.0, 10.0, 550.0)
        out = pipe.update(self._project_pose(r1, t1))
        self.assertIsNotNone(out)
        assert out is not None
        self.assertAlmostEqual(out.yaw_deg, 22.0, delta=0.2)
        self.assertAlmostEqual(out.pitch_deg, 14.0, delta=0.2)
        self.assertAlmostEqual(out.roll_deg, -8.0, delta=0.2)
        self.assertEqual(out.x_mm, 0.0)
        self.assertEqual(out.y_mm, 0.0)
        self.assertEqual(out.z_mm, 0.0)

    def test_flip_x_and_flip_y_apply_to_both_3dof_and_6dof(self) -> None:
        """Flip X (Yaw/X) and Flip Y (Pitch/Y) must apply cleanly to both 3DoF and 6DoF."""
        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -50.0, 650.0)
        r1 = m_mul(euler_to_mat3(18.0, 12.0, -6.0), r0)
        t1 = (40.0, -20.0, 620.0)  # +40 X, +30 Y, -30 Z relative to t0

        # 6DoF with flip_x=True, flip_y=True
        p6 = HeadTrackingPipeline(self.cam, self.clip, enable_smoothing=False, flip_x=True, flip_y=True)
        p6.update(self._project_pose(r0, t0), auto_center_first_frame=True)
        o6 = p6.update(self._project_pose(r1, t1))
        assert o6 is not None
        self.assertAlmostEqual(o6.yaw_deg, -18.0, delta=0.2)
        self.assertAlmostEqual(o6.pitch_deg, -12.0, delta=0.2)
        self.assertAlmostEqual(o6.roll_deg, -6.0, delta=0.2)
        self.assertLess(o6.x_mm, 0.0)

        # 3DoF with flip_x=True, flip_y=True -> Yaw & Pitch inverted, X/Y/Z zeroed
        p3 = HeadTrackingPipeline(
            self.cam, self.clip, enable_smoothing=False, rotation_only_3dof=True, flip_x=True, flip_y=True
        )
        p3.update(self._project_pose(r0, t0), auto_center_first_frame=True)
        o3 = p3.update(self._project_pose(r1, t1))
        assert o3 is not None
        self.assertAlmostEqual(o3.yaw_deg, -18.0, delta=0.2)
        self.assertAlmostEqual(o3.pitch_deg, -12.0, delta=0.2)
        self.assertEqual(o3.x_mm, 0.0)
        self.assertEqual(o3.y_mm, 0.0)
        self.assertEqual(o3.z_mm, 0.0)


if __name__ == "__main__":
    unittest.main()
