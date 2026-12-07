"""Verification & benchmark suite for Story 3.3 (Recenter, Neck Pivot, One-Euro Filter)."""

from __future__ import annotations

import math
import random
import statistics
import sys
import time
import unittest
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from track6dof import (
    Blob2D,
    CameraIntrinsics,
    ClipModel,
    HeadTrackingPipeline,
    OneEuroConfig,
    euler_to_mat3,
    load_model_config,
)
from track6dof.math3d import m_mul, m_transpose, m_vec, rot_x, rot_y, v_add, v_sub


def project_head_with_neck_pivot(
    camera: CameraIntrinsics,
    clip_base: ClipModel,
    r_head: tuple,
    t_neck_delta: tuple,
    r_cap_mount: tuple,
    t_clip_neutral_world: tuple,
    pivot_offset_mm: tuple,
    camera_pitch_deg: float = 0.0,
    camera_yaw_deg: float = 0.0,
    noise_px: float = 0.0,
    rng: random.Random | None = None,
) -> List[Blob2D]:
    """Physically accurate simulator: rotates head around the neck pivot in World space,
    then transforms into a possibly tilted camera mount and projects onto the 640x480 sensor.
    """
    # World pose of clip:
    #   R_clip_world = R_head @ R_cap_mount
    #   t_clip_world = t_clip_neutral_world + t_neck_delta + (I - R_head) @ pivot_offset_mm
    r_clip_world = m_mul(r_head, r_cap_mount)
    t_clip_world = v_add(
        v_add(t_clip_neutral_world, t_neck_delta),
        v_sub(pivot_offset_mm, m_vec(r_head, pivot_offset_mm)),
    )

    # Convert World -> Camera-mounted Pilot frame
    r_cam_mount = m_mul(
        rot_y(-math.radians(camera_yaw_deg)),
        rot_x(math.radians(camera_pitch_deg)),
    )
    r_cam_mount_inv = m_transpose(r_cam_mount)

    blobs = []
    for p_local in clip_base.points_mm:
        p_world = v_add(m_vec(r_clip_world, p_local), t_clip_world)
        p_cam_pilot = m_vec(r_cam_mount_inv, p_world)
        u, v = camera.project_pilot_point(p_cam_pilot)
        if noise_px > 0.0 and rng is not None:
            u += rng.gauss(0.0, noise_px)
            v += rng.gauss(0.0, noise_px)
        blobs.append(Blob2D(u=u, v=v, area=25.0))
    if rng is not None:
        rng.shuffle(blobs)
    return blobs


class TestRecenterAndSmoothing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_model_config()
        cls.cam = cls.cfg.cameras["trackir5_rev1_rev2"]
        cls.clip = cls.cfg.clips["trackclip_passive"]

    def test_recenter_from_crooked_posture_and_tilted_camera_zero_crosstalk(self) -> None:
        """Recentering from off-center seating + crooked cap + tilted camera must zero
        all 6 axes AND preserve pure uncoupled Yaw / Pitch / Roll without Euler crosstalk.
        """
        rng = random.Random(101)
        cam_pitch = 12.0  # camera tilted up 12 deg on monitor top
        # Cap sits tilted back 48 deg, slightly crooked 7 deg yaw & -5 deg roll on user's head
        r_cap_mount = euler_to_mat3(7.0, 48.0, -5.0)
        t_neutral = (-85.0, 40.0, 710.0)
        pivot = self.clip.pivot_offset_mm  # (0, -120, +160) mm

        pipe = HeadTrackingPipeline(
            self.cam,
            self.clip,
            pivot_offset_mm=pivot,
            camera_pitch_deg=cam_pitch,
            enable_smoothing=False,
        )

        # Frame 0: neutral head sitting comfortably
        blobs0 = project_head_with_neck_pivot(
            self.cam,
            self.clip,
            euler_to_mat3(0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            r_cap_mount,
            t_neutral,
            pivot,
            camera_pitch_deg=cam_pitch,
            rng=rng,
        )
        out0 = pipe.update(blobs0, auto_center_first_frame=True)
        self.assertIsNotNone(out0)
        assert out0 is not None
        self.assertTrue(pipe.is_centered)
        for val in (out0.yaw_deg, out0.pitch_deg, out0.roll_deg, out0.x_mm, out0.y_mm, out0.z_mm):
            self.assertAlmostEqual(val, 0.0, delta=1e-9)

        # Now rotate pure +45 deg Yaw around the REAL neck pivot (zero true head translation!)
        # Walk smoothly in 10 frames (~83 ms) so temporal correspondence stays locked
        for step in range(1, 11):
            yaw = 45.0 * (step / 10.0)
            blobs = project_head_with_neck_pivot(
                self.cam,
                self.clip,
                euler_to_mat3(yaw, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                r_cap_mount,
                t_neutral,
                pivot,
                camera_pitch_deg=cam_pitch,
                rng=rng,
            )
            out = pipe.update(blobs)
            self.assertIsNotNone(out)

        assert out is not None
        # Pure +45 deg Yaw: ZERO pitch/roll crosstalk AND ZERO fake neck-swing translation!
        self.assertAlmostEqual(out.yaw_deg, 45.0, delta=1e-4)
        self.assertAlmostEqual(out.pitch_deg, 0.0, delta=1e-4)
        self.assertAlmostEqual(out.roll_deg, 0.0, delta=1e-4)
        self.assertAlmostEqual(out.x_mm, 0.0, delta=1e-3)
        self.assertAlmostEqual(out.y_mm, 0.0, delta=1e-3)
        self.assertAlmostEqual(out.z_mm, 0.0, delta=1e-3)

        # Also test combined rotation + genuine head translation (+60 X, -30 Y, -80 Z forward)
        for step in range(1, 11):
            frac = step / 10.0
            blobs = project_head_with_neck_pivot(
                self.cam,
                self.clip,
                euler_to_mat3(45.0 - 75.0 * frac, 22.0 * frac, -18.0 * frac),
                (60.0 * frac, -30.0 * frac, -80.0 * frac),
                r_cap_mount,
                t_neutral,
                pivot,
                camera_pitch_deg=cam_pitch,
                rng=rng,
            )
            out = pipe.update(blobs)
            self.assertIsNotNone(out)

        assert out is not None
        self.assertAlmostEqual(out.yaw_deg, -30.0, delta=1e-4)
        self.assertAlmostEqual(out.pitch_deg, 22.0, delta=1e-4)
        self.assertAlmostEqual(out.roll_deg, -18.0, delta=1e-4)
        self.assertAlmostEqual(out.x_mm, 60.0, delta=1e-3)
        self.assertAlmostEqual(out.y_mm, -30.0, delta=1e-3)
        self.assertAlmostEqual(out.z_mm, -80.0, delta=1e-3)

    def test_stationary_jitter_suppression_and_fast_turn_responsiveness(self) -> None:
        """One-Euro filter must cut stationary noise dramatically while keeping fast turn lag tiny."""
        rng = random.Random(2026)
        dt = 1.0 / 120.0
        r_cap_mount = euler_to_mat3(0.0, 45.0, 0.0)
        t_neutral = (0.0, 0.0, 650.0)
        pivot = self.clip.pivot_offset_mm

        pipe = HeadTrackingPipeline(
            self.cam,
            self.clip,
            filter_config=OneEuroConfig(
                rot_min_cutoff_hz=1.2,
                rot_beta=0.08,
                pos_min_cutoff_hz=1.5,
                pos_beta=0.03,
            ),
            pivot_offset_mm=pivot,
            enable_smoothing=True,
        )

        # Phase 1: 600 stationary frames (5 seconds @ 120 Hz) with realistic 0.05 px subpixel noise
        raw_yaws, filt_yaws = [], []
        raw_xs, filt_xs = [], []
        for frame in range(600):
            blobs = project_head_with_neck_pivot(
                self.cam,
                self.clip,
                euler_to_mat3(0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                r_cap_mount,
                t_neutral,
                pivot,
                noise_px=0.05,
                rng=rng,
            )
            out = pipe.update(blobs, dt=dt, auto_center_first_frame=(frame == 0))
            self.assertIsNotNone(out)
            assert out is not None
            if frame >= 30:  # ignore initial 0.25 s warmup
                raw_yaws.append(out.raw_yaw_deg)
                filt_yaws.append(out.yaw_deg)
                raw_xs.append(out.raw_x_mm)
                filt_xs.append(out.x_mm)

        raw_yaw_std = statistics.stdev(raw_yaws)
        filt_yaw_std = statistics.stdev(filt_yaws)
        raw_x_std = statistics.stdev(raw_xs)
        filt_x_std = statistics.stdev(filt_xs)

        # Expect >= 3x jitter reduction while stationary
        self.assertLess(filt_yaw_std, raw_yaw_std / 3.0)
        self.assertLess(filt_x_std, raw_x_std / 3.0)

        # Phase 2: Quick 45 deg head turn at 225 deg/s (24 frames = 200 ms) — measure lag!
        lags_ms = []
        for step in range(1, 25):
            true_yaw = 45.0 * (step / 24.0)
            blobs = project_head_with_neck_pivot(
                self.cam,
                self.clip,
                euler_to_mat3(true_yaw, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                r_cap_mount,
                t_neutral,
                pivot,
                noise_px=0.0,
                rng=rng,
            )
            out = pipe.update(blobs, dt=dt)
            assert out is not None
            if step >= 8:  # steady ramp region
                angle_lag_deg = true_yaw - out.yaw_deg
                lag_ms = (angle_lag_deg / 225.0) * 1000.0
                lags_ms.append(lag_ms)

        mean_turn_lag_ms = statistics.mean(lags_ms)
        self.assertLess(mean_turn_lag_ms, 12.0)  # < 12 ms algorithmic lag during fast turn!

        print(
            f"\n[Smoothing] Stationary jitter (sigma=0.05 px): "
            f"Yaw std {raw_yaw_std:.4f} -> {filt_yaw_std:.4f} deg ({raw_yaw_std/filt_yaw_std:.1f}x quieter), "
            f"X std {raw_x_std:.3f} -> {filt_x_std:.3f} mm ({raw_x_std/filt_x_std:.1f}x quieter)"
        )
        print(f"[Responsiveness] Fast 225 deg/s turn mean filter lag: {mean_turn_lag_ms:.2f} ms")

    def test_brief_occlusion_hold_and_recovery(self) -> None:
        """Dropping to 2 blobs for 5 frames (~42 ms) must hold steady and resume smoothly."""
        rng = random.Random(303)
        r_cap_mount = euler_to_mat3(0.0, 45.0, 0.0)
        t_neutral = (0.0, 0.0, 650.0)
        pivot = self.clip.pivot_offset_mm

        pipe = HeadTrackingPipeline(self.cam, self.clip, pivot_offset_mm=pivot, max_occlusion_frames=10)
        blobs0 = project_head_with_neck_pivot(
            self.cam, self.clip, euler_to_mat3(0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
            r_cap_mount, t_neutral, pivot, rng=rng,
        )
        pipe.update(blobs0, auto_center_first_frame=True)

        # Turn to 15 deg
        for s in range(1, 11):
            b = project_head_with_neck_pivot(
                self.cam, self.clip, euler_to_mat3(1.5 * s, 0.0, 0.0), (0.0, 0.0, 0.0),
                r_cap_mount, t_neutral, pivot, rng=rng,
            )
            last_good = pipe.update(b)
        assert last_good is not None

        # 5 frames of occlusion (only 2 dots visible)
        for k in range(1, 6):
            held = pipe.update(b[:2])
            self.assertIsNotNone(held)
            assert held is not None
            self.assertFalse(held.tracking_valid)
            self.assertEqual(held.occluded_frames, k)
            self.assertAlmostEqual(held.yaw_deg, last_good.yaw_deg, places=9)

        # Resume with all 3 dots
        resumed = pipe.update(b)
        self.assertIsNotNone(resumed)
        assert resumed is not None
        self.assertTrue(resumed.tracking_valid)
        self.assertEqual(resumed.occluded_frames, 0)

    def test_sustained_120hz_pipeline_benchmark(self) -> None:
        """Benchmark full end-to-end pipeline over 2,400 frames (20 s @ 120 Hz)."""
        rng = random.Random(555)
        r_cap_mount = euler_to_mat3(0.0, 45.0, 0.0)
        t_neutral = (0.0, 0.0, 650.0)
        pivot = self.clip.pivot_offset_mm
        pipe = HeadTrackingPipeline(self.cam, self.clip, pivot_offset_mm=pivot)

        # Pre-generate 2,400 synthetic frames so we benchmark ONLY the tracking pipeline
        frames: List[List[Blob2D]] = []
        for i in range(2400):
            t = i / 120.0
            blobs = project_head_with_neck_pivot(
                self.cam,
                self.clip,
                euler_to_mat3(40.0 * math.sin(1.4 * t), 22.0 * math.sin(1.9 * t), 18.0 * math.sin(1.1 * t)),
                (70.0 * math.sin(0.8 * t), 35.0 * math.sin(1.0 * t), 90.0 * math.sin(0.6 * t)),
                r_cap_mount,
                t_neutral,
                pivot,
                noise_px=0.05,
                rng=rng,
            )
            frames.append(blobs)

        latencies_ms = []
        t_start = time.perf_counter()
        for idx, blobs in enumerate(frames):
            f0 = time.perf_counter()
            out = pipe.update(blobs, dt=1.0 / 120.0, auto_center_first_frame=(idx == 0))
            f1 = time.perf_counter()
            self.assertIsNotNone(out)
            latencies_ms.append((f1 - f0) * 1000.0)
        total_s = time.perf_counter() - t_start

        latencies_ms.sort()
        p50 = latencies_ms[len(latencies_ms) // 2]
        p95 = latencies_ms[int(len(latencies_ms) * 0.95)]
        p99 = latencies_ms[int(len(latencies_ms) * 0.99)]
        fps = len(frames) / total_s

        self.assertGreater(fps, 120.0)
        self.assertLess(p99, 5.0)  # well under 8.33 ms frame budget and 20 ms latency target
        print(
            f"[Benchmark 2400 frames] Sustained throughput: {fps:.0f} Hz | "
            f"per-frame latency p50={p50:.3f} ms, p95={p95:.3f} ms, p99={p99:.3f} ms"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
