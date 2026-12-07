"""Configurable per-axis response curves & multi-profile manager (Story 3.4).

Supports:
  - Per-axis deadzone (continuous, zero jump at edge), piecewise-linear response
    curve points, sensitivity multiplier (`scale`), invert, enable/disable, and
    asymmetric min/max output limits.
  - Named profiles (e.g., XREAL xbx 1:1, Desk Monitor amplified, per-game profiles
    like X-Plane 12) stored as standalone JSON files in `config/profiles/`.
  - Activating, switching, deactivating (raw 1:1 bypass), creating, editing, and
    persisting profiles without recompiling.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .filters import OneEuroConfig
from .model import HardwareSettings, StatusLedConfig

AXIS_NAMES: Tuple[str, ...] = ("yaw", "pitch", "roll", "x", "y", "z")


@dataclass(frozen=True)
class AxisCurve:
    """Single-axis response curve mapping physical head movement to cockpit output."""

    enabled: bool = True
    invert: bool = False
    deadzone: float = 0.0
    scale: float = 1.0
    # Control points (input_abs, output_abs) sorted ascending by input_abs >= 0.
    # Empty tuple means linear 1:1 before `scale`.
    points: Tuple[Tuple[float, float], ...] = ()
    min_out: float = -180.0
    max_out: float = 180.0

    def evaluate(self, value: float) -> float:
        if not self.enabled:
            return 0.0

        sign = -1.0 if value < 0.0 else 1.0
        mag = abs(value)
        dz = max(0.0, self.deadzone)
        if mag <= dz:
            return 0.0

        # Shift by deadzone so output rises smoothly from 0 at |x| == deadzone.
        eff = mag - dz

        if not self.points:
            mapped = eff
        else:
            pts = sorted(self.points, key=lambda p: p[0])
            if pts[0][0] > 0.0:
                pts = [(0.0, 0.0)] + pts
            if eff <= pts[0][0]:
                mapped = pts[0][1]
            elif eff >= pts[-1][0]:
                if len(pts) >= 2 and pts[-1][0] > pts[-2][0]:
                    slope = (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0])
                    mapped = pts[-1][1] + slope * (eff - pts[-1][0])
                else:
                    mapped = pts[-1][1]
            else:
                mapped = eff
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    if x0 <= eff <= x1:
                        t = (eff - x0) / (x1 - x0) if x1 > x0 else 0.0
                        mapped = y0 + t * (y1 - y0)
                        break

        out = sign * mapped * self.scale
        if self.invert:
            out = -out
        return max(self.min_out, min(self.max_out, out))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "invert": self.invert,
            "deadzone": self.deadzone,
            "scale": self.scale,
            "points": [[p[0], p[1]] for p in self.points],
            "min_out": self.min_out,
            "max_out": self.max_out,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], default_limit: float = 180.0) -> "AxisCurve":
        pts_raw = raw.get("points", [])
        pts = tuple((float(p[0]), float(p[1])) for p in pts_raw)
        return cls(
            enabled=bool(raw.get("enabled", True)),
            invert=bool(raw.get("invert", False)),
            deadzone=float(raw.get("deadzone", 0.0)),
            scale=float(raw.get("scale", 1.0)),
            points=pts,
            min_out=float(raw.get("min_out", -default_limit)),
            max_out=float(raw.get("max_out", default_limit)),
        )


@dataclass(frozen=True)
class TrackingProfile:
    """Complete per-game / per-display 6DoF response profile."""

    name: str
    description: str = ""
    game: str = "General"
    yaw: AxisCurve = field(default_factory=lambda: AxisCurve(min_out=-175.0, max_out=175.0))
    pitch: AxisCurve = field(default_factory=lambda: AxisCurve(min_out=-85.0, max_out=85.0))
    roll: AxisCurve = field(default_factory=lambda: AxisCurve(min_out=-45.0, max_out=45.0))
    x: AxisCurve = field(default_factory=lambda: AxisCurve(min_out=-300.0, max_out=300.0))
    y: AxisCurve = field(default_factory=lambda: AxisCurve(min_out=-200.0, max_out=200.0))
    z: AxisCurve = field(default_factory=lambda: AxisCurve(min_out=-300.0, max_out=300.0))
    smoothing: Optional[OneEuroConfig] = None
    hardware_settings: Optional[HardwareSettings] = None
    status_leds: Optional[StatusLedConfig] = None

    def axis(self, axis_name: str) -> AxisCurve:
        return getattr(self, axis_name)

    def map_6dof(
        self,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        x_mm: float,
        y_mm: float,
        z_mm: float,
    ) -> Tuple[float, float, float, float, float, float]:
        return (
            self.yaw.evaluate(yaw_deg),
            self.pitch.evaluate(pitch_deg),
            self.roll.evaluate(roll_deg),
            self.x.evaluate(x_mm),
            self.y.evaluate(y_mm),
            self.z.evaluate(z_mm),
        )

    def with_overrides(
        self,
        scales: Optional[Dict[str, float]] = None,
        hardware_settings: Optional[HardwareSettings] = None,
        status_leds: Optional[StatusLedConfig] = None,
        game: Optional[str] = None,
        description: Optional[str] = None,
    ) -> "TrackingProfile":
        updated: Dict[str, AxisCurve] = {}
        scales = scales or {}
        for ax in AXIS_NAMES:
            cur = self.axis(ax)
            if ax in scales:
                updated[ax] = AxisCurve(
                    enabled=cur.enabled,
                    invert=cur.invert,
                    deadzone=cur.deadzone,
                    scale=float(scales[ax]),
                    points=cur.points,
                    min_out=cur.min_out,
                    max_out=cur.max_out,
                )
            else:
                updated[ax] = cur
        return TrackingProfile(
            name=self.name,
            description=self.description if description is None else description,
            game=self.game if game is None else game,
            yaw=updated["yaw"],
            pitch=updated["pitch"],
            roll=updated["roll"],
            x=updated["x"],
            y=updated["y"],
            z=updated["z"],
            smoothing=self.smoothing,
            hardware_settings=(
                self.hardware_settings if hardware_settings is None else hardware_settings
            ),
            status_leds=self.status_leds if status_leds is None else status_leds,
        )

    def with_axis_scales(self, scales: Dict[str, float]) -> "TrackingProfile":
        return self.with_overrides(scales=scales)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "description": self.description,
            "game": self.game,
            "axes": {ax: self.axis(ax).to_dict() for ax in AXIS_NAMES},
        }
        if self.smoothing is not None:
            d["smoothing"] = {
                "rot_min_cutoff_hz": self.smoothing.rot_min_cutoff_hz,
                "rot_beta": self.smoothing.rot_beta,
                "rot_d_cutoff_hz": self.smoothing.rot_d_cutoff_hz,
                "pos_min_cutoff_hz": self.smoothing.pos_min_cutoff_hz,
                "pos_beta": self.smoothing.pos_beta,
                "pos_d_cutoff_hz": self.smoothing.pos_d_cutoff_hz,
            }
        if self.hardware_settings is not None:
            hw = self.hardware_settings
            d["hardware_settings"] = {
                "ir_threshold": hw.ir_threshold,
                "cmos_exposure": hw.cmos_exposure,
                "ir_led_intensity": hw.ir_led_intensity,
                "camera_mount_pitch_deg": hw.camera_mount_pitch_deg,
                "enable_smoothing": hw.enable_smoothing,
                "flip_x": hw.flip_x,
                "flip_y": hw.flip_y,
                "reacquire_confirm_sec": hw.reacquire_confirm_sec,
                "rotation_only_3dof": hw.rotation_only_3dof,
            }
        if self.status_leds is not None:
            sl = self.status_leds
            d["status_leds"] = {
                "enabled": sl.enabled,
                "brightness": sl.brightness,
                "partial_occlusion_style": sl.partial_occlusion_style,
            }
        return d

    @classmethod
    def from_dict(cls, name: str, raw: Dict[str, Any]) -> "TrackingProfile":
        axes = raw.get("axes", {})
        sm_raw = raw.get("smoothing")
        sm = (
            OneEuroConfig(
                rot_min_cutoff_hz=float(sm_raw.get("rot_min_cutoff_hz", 1.2)),
                rot_beta=float(sm_raw.get("rot_beta", 0.08)),
                rot_d_cutoff_hz=float(sm_raw.get("rot_d_cutoff_hz", sm_raw.get("d_cutoff_hz", 1.0))),
                pos_min_cutoff_hz=float(sm_raw.get("pos_min_cutoff_hz", sm_raw.get("trans_min_cutoff_hz", 1.5))),
                pos_beta=float(sm_raw.get("pos_beta", sm_raw.get("trans_beta", 0.03))),
                pos_d_cutoff_hz=float(sm_raw.get("pos_d_cutoff_hz", sm_raw.get("d_cutoff_hz", 1.0))),
            )
            if isinstance(sm_raw, dict)
            else None
        )
        hw_raw = raw.get("hardware_settings")
        hw = (
            HardwareSettings(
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
            if isinstance(hw_raw, dict)
            else None
        )
        sl_raw = raw.get("status_leds")
        sl = (
            StatusLedConfig(
                enabled=bool(sl_raw.get("enabled", True)),
                brightness=max(0, min(3, int(sl_raw.get("brightness", 0)))),
                partial_occlusion_style=str(sl_raw.get("partial_occlusion_style", "red_yellow")),
            )
            if isinstance(sl_raw, dict)
            else None
        )
        return cls(
            name=name,
            description=str(raw.get("description", "")),
            game=str(raw.get("game", "General")),
            yaw=AxisCurve.from_dict(axes.get("yaw", {}), default_limit=175.0),
            pitch=AxisCurve.from_dict(axes.get("pitch", {}), default_limit=85.0),
            roll=AxisCurve.from_dict(axes.get("roll", {}), default_limit=45.0),
            x=AxisCurve.from_dict(axes.get("x", {}), default_limit=300.0),
            y=AxisCurve.from_dict(axes.get("y", {}), default_limit=200.0),
            z=AxisCurve.from_dict(axes.get("z", {}), default_limit=300.0),
            smoothing=sm,
            hardware_settings=hw,
            status_leds=sl,
        )


def default_profiles_path() -> Path:
    """Default directory holding one JSON file per profile (`config/profiles/`)."""
    return Path(__file__).resolve().parents[2] / "config" / "profiles"


def sanitize_profile_name(name: str) -> str:
    """Normalize a profile ID into a safe filename stem (no slashes or leading '_')."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_-")
    if not cleaned:
        raise ValueError(f"Invalid profile name: {name!r}")
    return cleaned


class ProfileManager:
    """Manages named per-game / per-display profiles with per-profile JSON files in `config/profiles/`.

    Directory layout (default):
      - `config/profiles/<profile_name>.json` : standalone JSON file per profile
      - `config/profiles/_active.json`        : records the currently active profile name (or null)

    Also supports reading/writing a legacy monolithic `.json` file if explicitly passed.
    """

    def __init__(
        self,
        profiles: Dict[str, TrackingProfile],
        active_profile: Optional[str] = None,
        path: Optional[Path] = None,
    ) -> None:
        self._profiles: Dict[str, TrackingProfile] = dict(profiles)
        self._active_name: Optional[str] = (
            active_profile if (active_profile in self._profiles) else None
        )
        self.path: Path = Path(path) if path is not None else default_profiles_path()

    @classmethod
    def _load_legacy_file(cls, file_path: Path, target_path: Path) -> "ProfileManager":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        profiles = {
            name: TrackingProfile.from_dict(name, data)
            for name, data in raw.get("profiles", {}).items()
        }
        active = raw.get("active_profile")
        return cls(profiles=profiles, active_profile=active, path=target_path)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ProfileManager":
        p = Path(path) if path is not None else default_profiles_path()

        # Legacy single-file mode if caller explicitly points at a .json file
        if p.is_file():
            return cls._load_legacy_file(p, p)

        # Directory mode: one <name>.json file per profile + _active.json
        if p.is_dir():
            profiles: Dict[str, TrackingProfile] = {}
            for jf in sorted(p.glob("*.json")):
                if jf.name.startswith("_"):
                    continue
                raw = json.loads(jf.read_text(encoding="utf-8"))
                prof_name = str(raw.get("name") or jf.stem)
                profiles[prof_name] = TrackingProfile.from_dict(prof_name, raw)

            active: Optional[str] = None
            active_file = p / "_active.json"
            if active_file.is_file():
                active_raw = json.loads(active_file.read_text(encoding="utf-8"))
                active = active_raw.get("active_profile")
            return cls(profiles=profiles, active_profile=active, path=p)

        # Auto-migrate from legacy sibling `profiles.json` if directory doesn't exist yet
        legacy = p.with_suffix(".json")
        if p.suffix == "" and legacy.is_file():
            return cls._load_legacy_file(legacy, p)

        raise FileNotFoundError(f"Profiles directory or file not found: {p}")

    def save(self, path: Optional[Path] = None) -> None:
        p = Path(path) if path is not None else self.path

        # Legacy single-file mode only when caller passes a `.json` path
        if p.suffix.lower() == ".json":
            payload = {
                "schema_version": 1,
                "active_profile": self._active_name,
                "profiles": {name: prof.to_dict() for name, prof in self._profiles.items()},
            }
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return

        # Directory mode: write one JSON file per profile + _active.json
        p.mkdir(parents=True, exist_ok=True)
        written_files = set()
        for name, prof in self._profiles.items():
            safe = sanitize_profile_name(name)
            fpath = p / f"{safe}.json"
            body: Dict[str, Any] = {"schema_version": 2, "name": name}
            body.update(prof.to_dict())
            fpath.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
            written_files.add(fpath.name)

        # Remove JSON files belonging to deleted profiles (never touch `_*.json`)
        for existing in p.glob("*.json"):
            if existing.name.startswith("_"):
                continue
            if existing.name not in written_files:
                existing.unlink()

        active_payload = {
            "schema_version": 2,
            "active_profile": self._active_name,
        }
        (p / "_active.json").write_text(
            json.dumps(active_payload, indent=2) + "\n", encoding="utf-8"
        )

    @property
    def active_name(self) -> Optional[str]:
        return self._active_name

    @property
    def active_profile(self) -> Optional[TrackingProfile]:
        if self._active_name is None:
            return None
        return self._profiles.get(self._active_name)

    def names(self) -> List[str]:
        return list(self._profiles.keys())

    def get(self, name: str) -> TrackingProfile:
        if name not in self._profiles:
            raise KeyError(f"Unknown profile: {name}")
        return self._profiles[name]

    def activate(self, name: str) -> TrackingProfile:
        if name not in self._profiles:
            raise KeyError(f"Unknown profile: {name}")
        self._active_name = name
        return self._profiles[name]

    def deactivate(self) -> None:
        """Disable curve profiles (falls back to raw 1:1 passthrough)."""
        self._active_name = None

    def upsert(self, profile: TrackingProfile, activate: bool = False) -> TrackingProfile:
        self._profiles[profile.name] = profile
        if activate:
            self._active_name = profile.name
        return profile

    def duplicate(
        self, source_name: str, new_name: str, game: Optional[str] = None, description: Optional[str] = None
    ) -> TrackingProfile:
        src = self.get(source_name)
        safe_name = sanitize_profile_name(new_name)
        clone = TrackingProfile(
            name=safe_name,
            description=description if description is not None else src.description,
            game=game if game is not None else src.game,
            yaw=src.yaw,
            pitch=src.pitch,
            roll=src.roll,
            x=src.x,
            y=src.y,
            z=src.z,
            smoothing=src.smoothing,
            hardware_settings=src.hardware_settings,
            status_leds=src.status_leds,
        )
        self._profiles[safe_name] = clone
        return clone

    def delete(self, name: str) -> bool:
        if name not in self._profiles:
            return False
        del self._profiles[name]
        if self._active_name == name:
            self._active_name = None
        return True

    def summary_list(self) -> List[Dict[str, Any]]:
        out = []
        for name, p in self._profiles.items():
            out.append(
                {
                    "name": name,
                    "file": f"{sanitize_profile_name(name)}.json",
                    "game": p.game,
                    "description": p.description,
                    "active": name == self._active_name,
                    "scales": {ax: p.axis(ax).scale for ax in AXIS_NAMES},
                    "enabled": {ax: p.axis(ax).enabled for ax in AXIS_NAMES},
                }
            )
        return out
