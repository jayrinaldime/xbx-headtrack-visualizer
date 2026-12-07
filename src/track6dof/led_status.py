"""Smart side-status LED feedback for TrackIR 5 Rev 2 (`0x0158`) hardware.

Verified physical LED bitmask on EnShiRan 5V2 / TrackIR 5 Rev 2 (camera facing user):
  - 0x20 : User's Left side GREEN
  - 0x02 : User's Right side GREEN
  - 0x22 : Both sides GREEN
  - 0x01 / 0x10 : Both sides RED (red LEDs on left & right share one hardware channel)
  - 0x23 / 0x33 : Both sides YELLOW-GREEN (Red + both Greens)
  - 0x03 : User's Left RED, User's Right YELLOW-GREEN
  - 0x21 : User's Left YELLOW-GREEN, User's Right RED
  - 0x00 : All side LEDs OFF

Status semantics (for eyes-free feedback while wearing XREAL xbx glasses):
  - Clean 3-dot tracking lock (`blobs == 3` & valid pose) -> 0x22 (Both Green)
  - Glare detected (`blobs > 3`)                          -> 0x33 (Both Yellow-Green)
  - Partial 2-dot occlusion (`blobs == 2`):
      * Missing user's Left dot  -> 0x03 (Left Red, Right Yellow-Green) [or 0x02 in off_green mode]
      * Missing user's Right dot -> 0x21 (Left Yellow-Green, Right Red) [or 0x20 in off_green mode]
      * Missing Top dot          -> 0x01 (Both Red)
  - Not detected (`blobs < 2` or no lock)                 -> 0x01 (Both Red)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .model import CameraIntrinsics, ClipModel
from .tracker import Blob2D, Pose6DoF

LED_OFF = 0x00
LED_BOTH_RED = 0x01
LED_RIGHT_GREEN = 0x02
LED_LEFT_RED_RIGHT_YELLOW = 0x03
LED_LEFT_GREEN = 0x20
LED_LEFT_YELLOW_RIGHT_RED = 0x21
LED_BOTH_GREEN = 0x22
LED_BOTH_YELLOW = 0x33


@dataclass(frozen=True)
class LedStatus:
    mask: int
    code: str   # "locked" | "glare" | "missing_left" | "missing_right" | "missing_top" | "lost"
    label: str  # Human-readable status string


def _dist_sq(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    du = a[0] - b[0]
    dv = a[1] - b[1]
    return du * du + dv * dv


def detect_missing_marker_index(
    blobs: Sequence[Blob2D],
    camera: CameraIntrinsics,
    clip: ClipModel,
    last_pose: Optional[Pose6DoF],
) -> int:
    """When exactly 2 blobs are visible, return which marker index is missing:
       0 = Top, 1 = Pilot's Left, 2 = Pilot's Right.
    """
    if last_pose is not None:
        try:
            world_pts = clip.transform_points(last_pose.r_pilot, last_pose.t_pilot)
            preds = [camera.project_pilot_point(pt) for pt in world_pts]
            # Evaluate every 2-of-3 assignment of visible blobs to predicted markers
            best_cost = float("inf")
            best_missing = 0
            for missing_idx in (0, 1, 2):
                kept = [i for i in (0, 1, 2) if i != missing_idx]
                for p0, p1 in itertools.permutations(kept, 2):
                    cost = _dist_sq((blobs[0].u, blobs[0].v), preds[p0]) + _dist_sq(
                        (blobs[1].u, blobs[1].v), preds[p1]
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_missing = missing_idx
            return best_missing
        except ValueError:
            pass

    # Fallback without prior pose: compare average blob X against principal point.
    # When camera faces user (flip_x=False), larger u = user's Left, smaller u = user's Right.
    avg_u = 0.5 * (blobs[0].u + blobs[1].u)
    if camera.flip_x:
        return 1 if avg_u > camera.cx_px else 2
    return 1 if avg_u < camera.cx_px else 2


def compute_tracking_led_status(
    blobs: Sequence[Blob2D],
    tracking_locked: bool,
    camera: CameraIntrinsics,
    clip: ClipModel,
    last_pose: Optional[Pose6DoF] = None,
    partial_style: str = "red_yellow",
) -> LedStatus:
    """Compute the hardware `reg 0x04` side-LED bitmask from live tracking state.

    `partial_style`:
      - "red_yellow": missing side Red, detected side Yellow-Green (0x03 / 0x21)
      - "off_green" : missing side Off, detected side Green (0x02 / 0x20)
    """
    n = len(blobs)

    # 1. Glare detected: more than 3 IR blobs visible
    if n > 3:
        return LedStatus(
            mask=LED_BOTH_YELLOW,
            code="glare",
            label=f"Both Yellow (Glare: {n} blobs)",
        )

    # 2. Clean 3-dot lock
    if n == 3 and tracking_locked:
        return LedStatus(
            mask=LED_BOTH_GREEN,
            code="locked",
            label="Both Green (Tracked)",
        )

    # 3. Partial 2-dot detection: identify which side is missing
    if n == 2:
        missing = detect_missing_marker_index(blobs, camera, clip, last_pose)
        if missing == 1:  # Pilot's Left missing
            mask = LED_RIGHT_GREEN if partial_style == "off_green" else LED_LEFT_RED_RIGHT_YELLOW
            desc = (
                "Left Off / Right Green (Left dot missing)"
                if partial_style == "off_green"
                else "Left Red / Right Yellow (Left dot missing)"
            )
            return LedStatus(mask=mask, code="missing_left", label=desc)
        if missing == 2:  # Pilot's Right missing
            mask = LED_LEFT_GREEN if partial_style == "off_green" else LED_LEFT_YELLOW_RIGHT_RED
            desc = (
                "Left Green / Right Off (Right dot missing)"
                if partial_style == "off_green"
                else "Left Yellow / Right Red (Right dot missing)"
            )
            return LedStatus(mask=mask, code="missing_right", label=desc)
        return LedStatus(
            mask=LED_BOTH_RED,
            code="missing_top",
            label="Both Red (Top dot missing)",
        )

    # 4. 0 or 1 dots (or 3 blobs that failed to solve)
    return LedStatus(
        mask=LED_BOTH_RED,
        code="lost",
        label=f"Both Red (Not detected: {n} blobs)",
    )
