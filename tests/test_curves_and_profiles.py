"""Unit tests for Story 3.4 configurable per-axis response curves & multi-profile manager."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from track6dof import (  # noqa: E402
    AxisCurve,
    Blob2D,
    HardwareSettings,
    HeadTrackingPipeline,
    ProfileManager,
    StatusLedConfig,
    TrackingProfile,
    euler_to_mat3,
    load_model_config,
    save_hardware_settings,
)
from track6dof.math3d import m_mul  # noqa: E402


class TestCurvesAndProfiles(unittest.TestCase):
    def test_axis_curve_deadzone_symmetry_scale_and_clamp(self) -> None:
        c = AxisCurve(
            enabled=True,
            invert=False,
            deadzone=2.0,
            scale=1.5,
            points=((0.0, 0.0), (10.0, 20.0), (30.0, 90.0)),
            min_out=-100.0,
            max_out=120.0,
        )
        # Inside deadzone -> exactly 0
        self.assertEqual(c.evaluate(0.0), 0.0)
        self.assertEqual(c.evaluate(1.99), 0.0)
        self.assertEqual(c.evaluate(-2.0), 0.0)
        # Continuous right past deadzone (no step jump!)
        self.assertAlmostEqual(c.evaluate(2.01), 0.01 * 2.0 * 1.5, places=5)
        # Mid-segment interpolation: eff = 12 - 2 = 10 -> 20 * 1.5 = 30
        self.assertAlmostEqual(c.evaluate(12.0), 30.0, places=5)
        self.assertAlmostEqual(c.evaluate(-12.0), -30.0, places=5)
        # Asymmetric clamping
        self.assertEqual(c.evaluate(50.0), 120.0)
        self.assertEqual(c.evaluate(-50.0), -100.0)

        # Disabled axis -> always 0
        c_off = AxisCurve(enabled=False, scale=5.0)
        self.assertEqual(c_off.evaluate(25.0), 0.0)

        # Inverted axis
        c_inv = AxisCurve(invert=True, scale=2.0)
        self.assertAlmostEqual(c_inv.evaluate(10.0), -20.0, places=5)

    def test_default_profiles_xreal_vs_desk_monitor(self) -> None:
        pm = ProfileManager.load(REPO_ROOT / "config" / "profiles")
        self.assertIn("xreal_xbx_1to1", pm.names())
        self.assertIn("desk_monitor", pm.names())
        self.assertIn("xplane12_desk", pm.names())
        self.assertTrue((REPO_ROOT / "config" / "profiles" / "xreal_xbx_1to1.json").is_file())
        self.assertTrue((REPO_ROOT / "config" / "profiles" / "desk_monitor.json").is_file())
        self.assertTrue((REPO_ROOT / "config" / "profiles" / "xplane12_desk.json").is_file())
        self.assertTrue((REPO_ROOT / "config" / "profiles" / "_active.json").is_file())

        xreal = pm.get("xreal_xbx_1to1")
        desk = pm.get("desk_monitor")

        # XREAL xbx profile is close to 1:1 on yaw/pitch and gentle on roll
        y_xr, p_xr, r_xr, _, _, _ = xreal.map_6dof(15.0, 10.0, 10.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(y_xr, 14.5, delta=0.5)
        self.assertAlmostEqual(p_xr, 9.5, delta=0.5)
        self.assertLess(r_xr, 5.0)

        # Desk monitor amplifies a 31 deg head turn to > 105 deg cockpit look
        y_dk, p_dk, _, x_dk, _, _ = desk.map_6dof(31.0, 20.0, 0.0, 50.0, 0.0, 0.0)
        self.assertGreater(y_dk, 105.0)
        self.assertGreater(p_dk, 35.0)
        self.assertGreater(x_dk, 65.0)

    def test_profile_activate_deactivate_duplicate_and_persist(self) -> None:
        pm = ProfileManager.load(REPO_ROOT / "config" / "profiles")
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td) / "profiles"
            pm.save(tmp_dir)
            self.assertTrue((tmp_dir / "desk_monitor.json").is_file())
            self.assertTrue((tmp_dir / "_active.json").is_file())

            pm2 = ProfileManager.load(tmp_dir)
            pm2.duplicate("desk_monitor", "dcs_world", game="DCS World", description="Fighter jet 6DoF")
            pm2.activate("dcs_world")
            pm2.save(tmp_dir)
            self.assertTrue((tmp_dir / "dcs_world.json").is_file())

            pm3 = ProfileManager.load(tmp_dir)
            self.assertEqual(pm3.active_name, "dcs_world")
            self.assertEqual(pm3.get("dcs_world").game, "DCS World")

            # Deactivate -> raw 1:1 bypass (active_profile is None)
            pm3.deactivate()
            pm3.save(tmp_dir)
            pm4 = ProfileManager.load(tmp_dir)
            self.assertIsNone(pm4.active_name)
            self.assertIsNone(pm4.active_profile)

            # Delete custom profile -> removes its standalone JSON file too
            self.assertTrue(pm4.delete("dcs_world"))
            pm4.save(tmp_dir)
            self.assertNotIn("dcs_world", pm4.names())
            self.assertFalse((tmp_dir / "dcs_world.json").exists())

    def test_pipeline_applies_and_deactivates_profile_cleanly(self) -> None:
        cfg = load_model_config(REPO_ROOT / "config" / "trackir5_model.json")
        cam = cfg.cameras["trackir5_rev1_rev2"]
        clip = cfg.clips["trackclip_passive"]
        pm = ProfileManager.load(REPO_ROOT / "config" / "profiles")

        def project(r, t):
            return [Blob2D(*cam.project_pilot_point(pt), area=400.0) for pt in clip.transform_points(r, t)]

        r0 = euler_to_mat3(0.0, 45.0, 0.0)
        t0 = (0.0, -50.0, 650.0)
        r_turn = m_mul(euler_to_mat3(25.0, 0.0, 0.0), r0)

        pipe = HeadTrackingPipeline(cam, clip, enable_smoothing=False, profile=pm.get("desk_monitor"))
        pipe.update(project(r0, t0), auto_center_first_frame=True)
        out_desk = pipe.update(project(r_turn, t0))
        self.assertIsNotNone(out_desk)
        # Raw head yaw is ~25 deg, desk_monitor amplifies it to ~75-85 deg
        self.assertAlmostEqual(out_desk.raw_yaw_deg, 25.0, delta=0.5)
        self.assertGreater(out_desk.yaw_deg, 70.0)

        # Deactivate profile -> immediate raw 1:1 output
        pipe.set_profile(None)
        out_raw = pipe.update(project(r_turn, t0))
        self.assertIsNotNone(out_raw)
        self.assertAlmostEqual(out_raw.yaw_deg, 25.0, delta=0.5)

    def test_hardware_settings_and_status_leds_persist_roundtrip(self) -> None:
        src = REPO_ROOT / "config" / "trackir5_model.json"
        with tempfile.TemporaryDirectory() as td:
            tmp_cfg = Path(td) / "trackir5_model.json"
            tmp_cfg.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

            hw = HardwareSettings(
                ir_threshold=175,
                cmos_exposure=320,
                ir_led_intensity=14,
                camera_mount_pitch_deg=-12.5,
                enable_smoothing=False,
            )
            leds = StatusLedConfig(enabled=True, brightness=2, partial_occlusion_style="off_green")
            save_hardware_settings(hw, leds, tmp_cfg)

            loaded = load_model_config(tmp_cfg)
            self.assertEqual(loaded.hardware_settings, hw)
            self.assertEqual(loaded.status_leds, leds)

            # Verify per-profile save/overwrite with hardware & status_leds snapshot in directory mode
            pm = ProfileManager.load(REPO_ROOT / "config" / "profiles")
            tmp_prof = Path(td) / "profiles"
            overwritten = pm.get("xreal_xbx_1to1").with_overrides(
                scales={"yaw": 1.4, "pitch": 1.2},
                hardware_settings=hw,
                status_leds=leds,
            )
            pm.upsert(overwritten, activate=True)
            pm.save(tmp_prof)
            pm2 = ProfileManager.load(tmp_prof)
            p2 = pm2.get("xreal_xbx_1to1")
            self.assertAlmostEqual(p2.yaw.scale, 1.4)
            self.assertEqual(p2.hardware_settings, hw)
            self.assertEqual(p2.status_leds, leds)


if __name__ == "__main__":
    unittest.main()
