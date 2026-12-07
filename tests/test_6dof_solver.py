"""Synthetic 3D -> 2D -> 6DoF validation suite for Story 3.2."""

from __future__ import annotations

import math
import random
import sys
import time
import unittest
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from track6dof import (
    Blob2D,
    CameraIntrinsics,
    ClipModel,
    HeadTracker6DoF,
    euler_to_mat3,
    load_model_config,
    mat3_to_euler,
    rotation_angle_deg,
    solve_p3p,
)
from track6dof.math3d import R_CAM_TO_PILOT, m_mul, m_vec, v_dist


def synthesize_blobs(
    camera: CameraIntrinsics,
    clip: ClipModel,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    x_mm: float,
    y_mm: float,
    z_mm: float,
    shuffle: bool = False,
    rng: random.Random | None = None,
    noise_px: float = 0.0,
) -> List[Blob2D]:
    r_pilot = euler_to_mat3(yaw_deg, pitch_deg, roll_deg)
    t_pilot = (x_mm, y_mm, z_mm)
    world_pts = clip.transform_points(r_pilot, t_pilot)
    blobs = []
    for pt in world_pts:
        u, v = camera.project_pilot_point(pt)
        if noise_px > 0.0 and rng is not None:
            u += rng.gauss(0.0, noise_px)
            v += rng.gauss(0.0, noise_px)
        blobs.append(Blob2D(u=u, v=v, area=25.0))
    if shuffle and rng is not None:
        rng.shuffle(blobs)
    return blobs


class TestTrack6DoFSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_model_config()
        cls.cam_rev1 = cls.cfg.cameras["trackir5_rev1_rev2"]
        cls.cam_rev3 = cls.cfg.cameras["trackir5_rev3"]
        # Realistic passive TrackClip tilted back 45 deg on a baseball cap brim
        cls.clip_cap = cls.cfg.clips["trackclip_passive"].with_visor_tilt(45.0)
        cls.clip_flat = cls.cfg.clips["trackclip_passive"]
        cls.clip_pro = cls.cfg.clips["trackclip_pro"]

    def test_euler_roundtrip_all_axes(self) -> None:
        cases = [
            (0.0, 0.0, 0.0),
            (35.0, 0.0, 0.0),
            (-42.5, 0.0, 0.0),
            (0.0, 28.0, 0.0),
            (0.0, -25.0, 0.0),
            (0.0, 0.0, 30.0),
            (0.0, 0.0, -33.0),
            (48.0, -22.0, 19.5),
            (-55.0, 31.0, -27.0),
        ]
        for y, p, r in cases:
            mat = euler_to_mat3(y, p, r)
            y2, p2, r2 = mat3_to_euler(mat)
            self.assertAlmostEqual(y, y2, places=9)
            self.assertAlmostEqual(p, p2, places=9)
            self.assertAlmostEqual(r, r2, places=9)

    def test_individual_6dof_axis_signs_and_scale(self) -> None:
        """Verify each of the 6 axes independently has exact sign and scale."""
        base = (0.0, 0.0, 0.0, 0.0, 0.0, 650.0)
        axis_tests: List[Tuple[str, Tuple[float, float, float, float, float, float]]] = [
            ("+Yaw (turn right)", (25.0, 0.0, 0.0, 0.0, 0.0, 650.0)),
            ("-Yaw (turn left)", (-25.0, 0.0, 0.0, 0.0, 0.0, 650.0)),
            ("+Pitch (look up)", (0.0, 20.0, 0.0, 0.0, 0.0, 650.0)),
            ("-Pitch (look down)", (0.0, -20.0, 0.0, 0.0, 0.0, 650.0)),
            ("+Roll (tilt right)", (0.0, 0.0, 22.0, 0.0, 0.0, 650.0)),
            ("-Roll (tilt left)", (0.0, 0.0, -22.0, 0.0, 0.0, 650.0)),
            ("+X (move right)", (0.0, 0.0, 0.0, 100.0, 0.0, 650.0)),
            ("-X (move left)", (0.0, 0.0, 0.0, -100.0, 0.0, 650.0)),
            ("+Y (move up)", (0.0, 0.0, 0.0, 0.0, 80.0, 650.0)),
            ("-Y (move down)", (0.0, 0.0, 0.0, 0.0, -80.0, 650.0)),
            ("+Z (lean back)", (0.0, 0.0, 0.0, 0.0, 0.0, 800.0)),
            ("-Z (lean forward)", (0.0, 0.0, 0.0, 0.0, 0.0, 500.0)),
        ]
        rng = random.Random(42)
        for label, target in axis_tests:
            with self.subTest(axis=label):
                tracker = HeadTracker6DoF(self.cam_rev1, self.clip_cap)
                # Prime with neutral pose first (as in live usage)
                blobs0 = synthesize_blobs(self.cam_rev1, self.clip_cap, *base, shuffle=True, rng=rng)
                p0 = tracker.update(blobs0)
                self.assertIsNotNone(p0)

                # Interpolate smoothly to target in 5 steps (~40 ms at 120 Hz)
                for step in range(1, 6):
                    frac = step / 5.0
                    cur = tuple(b + frac * (t - b) for b, t in zip(base, target))
                    blobs = synthesize_blobs(self.cam_rev1, self.clip_cap, *cur, shuffle=True, rng=rng)
                    pose = tracker.update(blobs)
                    self.assertIsNotNone(pose)

                assert pose is not None
                self.assertAlmostEqual(pose.yaw_deg, target[0], delta=1e-4)
                self.assertAlmostEqual(pose.pitch_deg, target[1], delta=1e-4)
                self.assertAlmostEqual(pose.roll_deg, target[2], delta=1e-4)
                self.assertAlmostEqual(pose.x_mm, target[3], delta=1e-3)
                self.assertAlmostEqual(pose.y_mm, target[4], delta=1e-3)
                self.assertAlmostEqual(pose.z_mm, target[5], delta=1e-3)
                self.assertLess(pose.reproj_err_px, 1e-6)

    def test_p3p_exact_recovery_100_random_poses_rev1_and_rev3(self) -> None:
        """Verify Grunert P3P recovers the exact ground-truth pose among its candidates."""
        rng = random.Random(12345)
        for cam in (self.cam_rev1, self.cam_rev3):
            for clip in (self.clip_cap, self.clip_pro):
                with self.subTest(camera=cam.name, clip=clip.name):
                    for _ in range(100):
                        yaw = rng.uniform(-65.0, 65.0)
                        pitch = rng.uniform(-45.0, 45.0)
                        roll = rng.uniform(-45.0, 45.0)
                        x = rng.uniform(-160.0, 160.0)
                        y = rng.uniform(-120.0, 120.0)
                        z = rng.uniform(420.0, 1000.0)

                        r_gt = euler_to_mat3(yaw, pitch, roll)
                        t_gt = (x, y, z)
                        blobs = synthesize_blobs(cam, clip, yaw, pitch, roll, x, y, z)
                        rays = tuple(cam.unproject_ray_cam(b.u, b.v) for b in blobs)
                        sols = solve_p3p(clip.points_mm, (rays[0], rays[1], rays[2]))
                        self.assertGreaterEqual(len(sols), 1)

                        # At least one candidate must match ground truth to sub-millimeter / sub-millidegree
                        best_ang = float("inf")
                        best_pos = float("inf")
                        for s in sols:
                            rp = m_mul(R_CAM_TO_PILOT, s.r_cam)
                            tp = m_vec(R_CAM_TO_PILOT, s.t_cam)
                            ang = rotation_angle_deg(r_gt, rp)
                            pos = v_dist(t_gt, tp)
                            if ang + pos < best_ang + best_pos:
                                best_ang, best_pos = ang, pos
                        self.assertLess(best_ang, 1e-4)
                        self.assertLess(best_pos, 1e-3)

    def test_continuous_120hz_trajectory_extreme_roll_yaw_and_glare(self) -> None:
        """Test 600-frame (5 s @ 120 Hz) pilot scan with large angles, shuffled blobs & 4th glare dot."""
        rng = random.Random(777)
        tracker = HeadTracker6DoF(self.cam_rev1, self.clip_cap)

        max_ang_err = 0.0
        max_pos_err = 0.0
        t0 = time.perf_counter()

        for frame in range(600):
            t = frame / 120.0
            # Realistic aggressive cockpit check (check 6, overhead panel, steep roll)
            yaw = 58.0 * math.sin(1.7 * t)
            pitch = 34.0 * math.sin(2.3 * t)
            roll = 48.0 * math.sin(1.3 * t)  # exceeds naive min-y / left-right assumptions!
            x = 120.0 * math.sin(0.9 * t)
            y = 70.0 * math.sin(1.1 * t)
            z = 650.0 + 140.0 * math.sin(0.7 * t)

            blobs = synthesize_blobs(
                self.cam_rev1, self.clip_cap, yaw, pitch, roll, x, y, z, shuffle=True, rng=rng
            )
            # Inject a stray 4th IR glare blob every 3rd frame (far from the real clip)
            if frame > 0 and frame % 3 == 0:
                blobs.append(Blob2D(u=50.0 + (frame % 40), v=420.0, area=40.0))
                rng.shuffle(blobs)

            pose = tracker.update(blobs)
            self.assertIsNotNone(pose, f"Tracking dropped on frame {frame}")
            assert pose is not None

            r_gt = euler_to_mat3(yaw, pitch, roll)
            ang_err = rotation_angle_deg(r_gt, pose.r_pilot)
            pos_err = v_dist((x, y, z), pose.t_pilot)
            max_ang_err = max(max_ang_err, ang_err)
            max_pos_err = max(max_pos_err, pos_err)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_frame_ms = elapsed_ms / 600.0
        self.assertLess(max_ang_err, 1e-4)
        self.assertLess(max_pos_err, 1e-3)
        print(
            f"\n[Benchmark] 600-frame 120Hz trajectory (with extreme roll & 4th glare blob): "
            f"max_ang_err={max_ang_err:.2e} deg, max_pos_err={max_pos_err:.2e} mm, "
            f"avg={per_frame_ms:.3f} ms/frame ({1000.0/per_frame_ms:.0f} Hz)"
        )

    def test_subpixel_sensor_noise_stability(self) -> None:
        """Verify solver stays accurate under realistic Mode 5 subpixel noise (sigma=0.05 px)."""
        rng = random.Random(999)
        tracker = HeadTracker6DoF(self.cam_rev1, self.clip_cap)

        ang_errs = []
        pos_errs = []
        for frame in range(200):
            t = frame / 120.0
            yaw = 30.0 * math.sin(1.5 * t)
            pitch = 18.0 * math.sin(2.0 * t)
            roll = 15.0 * math.sin(1.2 * t)
            x, y, z = 40.0 * math.sin(t), 20.0 * math.cos(t), 650.0

            blobs = synthesize_blobs(
                self.cam_rev1,
                self.clip_cap,
                yaw,
                pitch,
                roll,
                x,
                y,
                z,
                shuffle=True,
                rng=rng,
                noise_px=0.05,
            )
            pose = tracker.update(blobs)
            self.assertIsNotNone(pose)
            assert pose is not None
            ang_errs.append(rotation_angle_deg(euler_to_mat3(yaw, pitch, roll), pose.r_pilot))
            pos_errs.append(v_dist((x, y, z), pose.t_pilot))

        rms_ang = math.sqrt(sum(e * e for e in ang_errs) / len(ang_errs))
        rms_pos = math.sqrt(sum(e * e for e in pos_errs) / len(pos_errs))
        self.assertLess(rms_ang, 0.25)  # < 0.25 deg RMS under 0.05 px sensor noise
        self.assertLess(rms_pos, 1.5)   # < 1.5 mm RMS under 0.05 px sensor noise
        print(
            f"[Noise Test] sigma=0.05 px over 200 frames: "
            f"RMS_ang={rms_ang:.4f} deg, RMS_pos={rms_pos:.4f} mm"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
