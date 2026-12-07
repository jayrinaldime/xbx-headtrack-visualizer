"""Explicit 3D vector and 3x3 rotation matrix helpers (stdlib only).

Coordinate convention (Pilot / X-Plane right-handed frame):
  +X : Right (starboard)
  +Y : Up
  +Z : Aft / backward (away from monitor/camera, toward pilot)

Euler angles (intrinsic Yaw -> Pitch -> Roll, matching X-Plane pilots_head_*):
  yaw_deg   (+) : Turn head right  -> Ry(-yaw)
  pitch_deg (+) : Look up          -> Rx(+pitch)
  roll_deg  (+) : Tilt right ear down -> Rz(-roll)
  R = Ry(-yaw) @ Rx(+pitch) @ Rz(-roll)
"""

from __future__ import annotations

import math
from typing import Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

IDENTITY_MAT3: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)

# OpenCV camera frame (+X right in image, +Y down in image, +Z forward toward pilot)
# mapped into Pilot/X-Plane frame (+X pilot right, +Y pilot up, +Z pilot aft):
#   X_pilot = -X_cam, Y_pilot = -Y_cam, Z_pilot = +Z_cam  (proper Rz(180 deg), det = +1)
R_CAM_TO_PILOT: Mat3 = (
    (-1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
)
R_PILOT_TO_CAM: Mat3 = R_CAM_TO_PILOT  # self-inverse


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_dist(a: Vec3, b: Vec3) -> float:
    return v_norm(v_sub(a, b))


def v_unit(a: Vec3) -> Vec3:
    n = v_norm(a)
    if n < 1e-15:
        raise ValueError("Cannot normalize near-zero vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def m_transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def m_mul(a: Mat3, b: Mat3) -> Mat3:
    bt = m_transpose(b)
    return (
        (v_dot(a[0], bt[0]), v_dot(a[0], bt[1]), v_dot(a[0], bt[2])),
        (v_dot(a[1], bt[0]), v_dot(a[1], bt[1]), v_dot(a[1], bt[2])),
        (v_dot(a[2], bt[0]), v_dot(a[2], bt[1]), v_dot(a[2], bt[2])),
    )


def m_vec(m: Mat3, v: Vec3) -> Vec3:
    return (v_dot(m[0], v), v_dot(m[1], v), v_dot(m[2], v))


def m_det(m: Mat3) -> float:
    return v_dot(m[0], v_cross(m[1], m[2]))


def m_from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Mat3:
    return (
        (c0[0], c1[0], c2[0]),
        (c0[1], c1[1], c2[1]),
        (c0[2], c1[2], c2[2]),
    )


def rot_x(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return (
        (1.0, 0.0, 0.0),
        (0.0, c, -s),
        (0.0, s, c),
    )


def rot_y(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return (
        (c, 0.0, s),
        (0.0, 1.0, 0.0),
        (-s, 0.0, c),
    )


def rot_z(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return (
        (c, -s, 0.0),
        (s, c, 0.0),
        (0.0, 0.0, 1.0),
    )


def euler_to_mat3(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Mat3:
    """Build Pilot-frame rotation matrix R = Ry(-yaw) @ Rx(+pitch) @ Rz(-roll)."""
    ry = rot_y(-math.radians(yaw_deg))
    rx = rot_x(math.radians(pitch_deg))
    rz = rot_z(-math.radians(roll_deg))
    return m_mul(m_mul(ry, rx), rz)


def mat3_to_euler(r: Mat3) -> Tuple[float, float, float]:
    """Extract (yaw_deg, pitch_deg, roll_deg) from R = Ry(-yaw) @ Rx(+pitch) @ Rz(-roll)."""
    sp = max(-1.0, min(1.0, -r[1][2]))
    pitch = math.asin(sp)
    if abs(math.cos(pitch)) > 1e-7:
        yaw = math.atan2(-r[0][2], r[2][2])
        roll = math.atan2(-r[1][0], r[1][1])
    else:
        # Gimbal lock fallback (pitch ~= +-90 deg)
        yaw = math.atan2(r[2][0], r[0][0])
        roll = 0.0
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def rotation_angle_rad(r1: Mat3, r2: Mat3) -> float:
    """Geodesic angle (radians, 0..pi) between two rotation matrices."""
    rel = m_mul(m_transpose(r1), r2)
    tr = rel[0][0] + rel[1][1] + rel[2][2]
    cos_theta = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.acos(cos_theta)


def rotation_angle_deg(r1: Mat3, r2: Mat3) -> float:
    return math.degrees(rotation_angle_rad(r1, r2))
