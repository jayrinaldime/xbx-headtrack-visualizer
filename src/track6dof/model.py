"""TrackIR 5 camera intrinsics & TrackClip 3D geometry model loader."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from .math3d import (
    R_PILOT_TO_CAM,
    Mat3,
    Vec3,
    m_vec,
    rot_x,
    v_add,
    v_unit,
)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pure pinhole camera model verified from TrackIR5.exe (Story 3.1)."""

    name: str
    width_px: int
    height_px: int
    cx_px: float
    cy_px: float
    fx_px: float
    fy_px: float
    frame_rate_hz: int = 120
    flip_x: bool = False
    flip_y: bool = False

    def unproject_ray_cam(self, u: float, v: float) -> Vec3:
        """Convert 2D image pixel (u, v) to unit ray in OpenCV camera frame."""
        du = (self.cx_px - u) if self.flip_x else (u - self.cx_px)
        dv = (self.cy_px - v) if self.flip_y else (v - self.cy_px)
        return v_unit((du / self.fx_px, dv / self.fy_px, 1.0))

    def project_cam_point(self, q_cam: Vec3) -> Tuple[float, float]:
        """Project a 3D point in OpenCV camera frame (Z > 0) to image pixel (u, v)."""
        x, y, z = q_cam
        if z <= 1e-9:
            raise ValueError(f"Point behind camera (z={z})")
        du = self.fx_px * (x / z)
        dv = self.fy_px * (y / z)
        u = (self.cx_px - du) if self.flip_x else (self.cx_px + du)
        v = (self.cy_px - dv) if self.flip_y else (self.cy_px + dv)
        return (u, v)

    def project_pilot_point(self, q_pilot: Vec3) -> Tuple[float, float]:
        """Project a 3D point in Pilot/X-Plane frame directly to image pixel (u, v)."""
        return self.project_cam_point(m_vec(R_PILOT_TO_CAM, q_pilot))


@dataclass(frozen=True)
class ClipModel:
    """3-point rigid marker geometry in local Pilot-aligned clip coordinates (mm).

    Points are ordered consistently as (p0, p1, p2):
      - Passive TrackClip: (Top, Left_in_pilot, Right_in_pilot)
      - TrackClip PRO:     (Top, Mid, Bottom)
    """

    name: str
    points_mm: Tuple[Vec3, Vec3, Vec3]
    pivot_offset_mm: Vec3

    def with_visor_tilt(self, tilt_back_deg: float) -> "ClipModel":
        """Rotate passive clip local points backward by tilt_back_deg around +X_pilot.

        On a real baseball cap brim, the passive TrackClip sits tilted back
        ~35-55 deg so the Top reflector is both higher (+Y) and further back (+Z)
        than the two front brim reflectors.
        """
        rt = rot_x(math.radians(tilt_back_deg))
        rotated = tuple(m_vec(rt, p) for p in self.points_mm)
        return ClipModel(
            name=f"{self.name}_tilt{tilt_back_deg:g}",
            points_mm=(rotated[0], rotated[1], rotated[2]),
            pivot_offset_mm=self.pivot_offset_mm,
        )

    def transform_points(self, r_pilot: Mat3, t_pilot: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
        """Transform local clip points into Pilot/World 3D space via R @ P + t."""
        return (
            v_add(m_vec(r_pilot, self.points_mm[0]), t_pilot),
            v_add(m_vec(r_pilot, self.points_mm[1]), t_pilot),
            v_add(m_vec(r_pilot, self.points_mm[2]), t_pilot),
        )


@dataclass(frozen=True)
class StatusLedConfig:
    """User-configurable side status LED feedback settings (see docs/status_leds.md)."""

    enabled: bool = True
    brightness: int = 0  # 0 (max) .. 3 (dimmest)
    partial_occlusion_style: str = "red_yellow"  # "red_yellow" | "off_green"


@dataclass(frozen=True)
class HardwareSettings:
    """User-configurable TrackIR 5 camera & pipeline runtime settings."""

    ir_threshold: int = 150            # 0..255
    cmos_exposure: int = 479           # 0..479
    ir_led_intensity: int = 10         # 0..15
    camera_mount_pitch_deg: float = 0.0  # -30..+30 deg
    enable_smoothing: bool = True
    flip_x: bool = False               # Mirror camera X axis for 6DoF solver
    flip_y: bool = False               # Mirror camera Y axis for 6DoF solver (e.g. inverted mount)
    reacquire_confirm_sec: float = 3.0  # Hold pose until tracking is continuously valid for N seconds
    rotation_only_3dof: bool = False   # Ignore X/Y/Z translation (output Yaw/Pitch/Roll only)


@dataclass(frozen=True)
class TrackIRModelConfig:
    cameras: Dict[str, CameraIntrinsics]
    clips: Dict[str, ClipModel]
    status_leds: StatusLedConfig = StatusLedConfig()
    hardware_settings: HardwareSettings = HardwareSettings()


def _triangle_from_distances(d01: float, d02: float, d12: float) -> Tuple[Vec3, Vec3, Vec3]:
    """Construct planar 3D triangle (P0, P1, P2) from pairwise edge lengths (mm).

    Places P1 and P2 symmetrically or along a vertical/horizontal axis depending on
    whether the triangle is isosceles (d01 == d02, cap clip) or scalene (Clip Pro).
    """
    if abs(d01 - d02) < 1e-6:
        # Isosceles passive TrackClip: P1 (left), P2 (right) on X axis; P0 (top) on +Y
        half_base = 0.5 * d12
        alt = math.sqrt(max(0.0, d01 * d01 - half_base * half_base))
        return (
            (0.0, alt, 0.0),
            (-half_base, 0.0, 0.0),
            (half_base, 0.0, 0.0),
        )
    # Scalene triangle (e.g., TrackClip PRO): P0 at top, P2 straight down along -Y,
    # P1 offset forward (-Z) and down (-Y) in the Y-Z plane.
    # Use law of cosines at P0: cos(angle) = (d01^2 + d02^2 - d12^2) / (2 * d01 * d02)
    cos_a = max(-1.0, min(1.0, (d01 * d01 + d02 * d02 - d12 * d12) / (2.0 * d01 * d02)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    p0 = (0.0, 0.0, 0.0)
    p2 = (0.0, -d02, 0.0)
    p1 = (0.0, -d01 * cos_a, -d01 * sin_a)
    return (p0, p1, p2)


def load_model_config(config_path: Optional[Path] = None) -> TrackIRModelConfig:
    """Load TrackIR 5 camera intrinsics and clip geometry from JSON config."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "trackir5_model.json"
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))

    cameras: Dict[str, CameraIntrinsics] = {}
    for name, c in raw["cameras"].items():
        cameras[name] = CameraIntrinsics(
            name=name,
            width_px=int(c["sensor_width_px"]),
            height_px=int(c["sensor_height_px"]),
            cx_px=float(c["principal_x_px"]),
            cy_px=float(c["principal_y_px"]),
            fx_px=float(c["fx_px"]),
            fy_px=float(c["fy_px"]),
            frame_rate_hz=int(c.get("frame_rate_hz", 120)),
        )

    clips: Dict[str, ClipModel] = {}
    for name, cl in raw["clips"].items():
        piv = cl["default_pivot_offset_mm"]
        pivot = (float(piv["x"]), float(piv["y"]), float(piv["z"]))
        if "local_points_mm" in cl:
            lp = cl["local_points_mm"]
            pts = (
                tuple(float(v) for v in lp["top"]),
                tuple(float(v) for v in lp["left"]),
                tuple(float(v) for v in lp["right"]),
            )
            points_mm = (pts[0], pts[1], pts[2])
        else:
            pw = cl["pairwise_distances_mm"]
            vals = list(pw.values())
            points_mm = _triangle_from_distances(float(vals[0]), float(vals[1]), float(vals[2]))
        clips[name] = ClipModel(name=name, points_mm=points_mm, pivot_offset_mm=pivot)

    led_raw = raw.get("status_leds", {})
    status_leds = StatusLedConfig(
        enabled=bool(led_raw.get("enabled", True)),
        brightness=max(0, min(3, int(led_raw.get("brightness", 0)))),
        partial_occlusion_style=str(led_raw.get("partial_occlusion_style", "red_yellow")),
    )

    hw_raw = raw.get("hardware_settings", {})
    hardware_settings = HardwareSettings(
        ir_threshold=max(0, min(255, int(hw_raw.get("ir_threshold", 150)))),
        cmos_exposure=max(0, min(479, int(hw_raw.get("cmos_exposure", 479)))),
        ir_led_intensity=max(0, min(15, int(hw_raw.get("ir_led_intensity", 10)))),
        camera_mount_pitch_deg=max(-45.0, min(45.0, float(hw_raw.get("camera_mount_pitch_deg", 0.0)))),
        enable_smoothing=bool(hw_raw.get("enable_smoothing", True)),
        flip_x=bool(hw_raw.get("flip_x", False)),
        flip_y=bool(hw_raw.get("flip_y", False)),
        reacquire_confirm_sec=max(0.0, min(10.0, float(hw_raw.get("reacquire_confirm_sec", 3.0)))),
        rotation_only_3dof=bool(hw_raw.get("rotation_only_3dof", False)),
    )

    return TrackIRModelConfig(
        cameras=cameras,
        clips=clips,
        status_leds=status_leds,
        hardware_settings=hardware_settings,
    )


def save_hardware_settings(
    hw_cfg: HardwareSettings,
    led_cfg: Optional[StatusLedConfig] = None,
    config_path: Optional[Path] = None,
) -> None:
    """Persist camera, smoothing, and optional status-LED settings into `config/trackir5_model.json`."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "trackir5_model.json"
    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["hardware_settings"] = {
        "ir_threshold": max(0, min(255, int(hw_cfg.ir_threshold))),
        "cmos_exposure": max(0, min(479, int(hw_cfg.cmos_exposure))),
        "ir_led_intensity": max(0, min(15, int(hw_cfg.ir_led_intensity))),
        "camera_mount_pitch_deg": round(max(-45.0, min(45.0, float(hw_cfg.camera_mount_pitch_deg))), 2),
        "enable_smoothing": bool(hw_cfg.enable_smoothing),
        "flip_x": bool(hw_cfg.flip_x),
        "flip_y": bool(hw_cfg.flip_y),
        "reacquire_confirm_sec": round(max(0.0, min(10.0, float(hw_cfg.reacquire_confirm_sec))), 2),
        "rotation_only_3dof": bool(hw_cfg.rotation_only_3dof),
    }
    if led_cfg is not None:
        raw["status_leds"] = {
            "enabled": bool(led_cfg.enabled),
            "brightness": max(0, min(3, int(led_cfg.brightness))),
            "partial_occlusion_style": (
                "off_green" if led_cfg.partial_occlusion_style == "off_green" else "red_yellow"
            ),
        }
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


def save_status_led_config(
    led_cfg: StatusLedConfig, config_path: Optional[Path] = None
) -> None:
    """Persist side status LED preferences back into `config/trackir5_model.json`."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "trackir5_model.json"
    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["status_leds"] = {
        "enabled": bool(led_cfg.enabled),
        "brightness": max(0, min(3, int(led_cfg.brightness))),
        "partial_occlusion_style": (
            "off_green" if led_cfg.partial_occlusion_style == "off_green" else "red_yellow"
        ),
    }
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
