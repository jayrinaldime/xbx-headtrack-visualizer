"""Exact algebraic Perspective-3-Point (P3P) pose solver (Grunert's method).

Given 3 known 3D model points (P0, P1, P2) and their corresponding 3 unit
camera rays (f0, f1, f2), finds ALL geometrically valid rigid poses (R, t)
with positive ray depths (s0, s1, s2 > 0) such that:

    s_i * f_i = R @ P_i + t    (in OpenCV camera coordinates)

Because 3 points can admit up to 4 valid poses (commonly 2 physically plausible
poses: the true pose and a mirror/ghost pose), this module returns every valid
candidate so the tracker can cleanly disambiguate using the previous frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from .math3d import (
    Mat3,
    Vec3,
    m_det,
    m_from_cols,
    m_mul,
    m_transpose,
    m_vec,
    v_add,
    v_cross,
    v_dist,
    v_dot,
    v_norm,
    v_scale,
    v_sub,
    v_unit,
)


@dataclass(frozen=True)
class P3PSolution:
    """One exact candidate rigid pose in OpenCV camera coordinates."""

    r_cam: Mat3
    t_cam: Vec3
    depths_mm: Tuple[float, float, float]
    max_distance_err_mm: float


def _poly_mul(a: List[float], b: List[float]) -> List[float]:
    """Multiply two polynomials in ascending degree order: c[k] * x^k."""
    out = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def _poly_add(a: List[float], b: List[float]) -> List[float]:
    n = max(len(a), len(b))
    out = [0.0] * n
    for i in range(n):
        if i < len(a):
            out[i] += a[i]
        if i < len(b):
            out[i] += b[i]
    return out


def _poly_eval_complex(coeffs_asc: List[float], z: complex) -> complex:
    # Horner's method from highest degree down
    acc = 0j
    for c in reversed(coeffs_asc):
        acc = acc * z + c
    return acc


def _solve_real_positive_roots(coeffs_asc: List[float]) -> List[float]:
    """Find all real positive roots of a polynomial (degree <= 4) via Durand-Kerner."""
    # Strip trailing near-zero high-degree coefficients
    c = list(coeffs_asc)
    while len(c) > 1 and abs(c[-1]) < 1e-14:
        c.pop()
    deg = len(c) - 1
    if deg <= 0:
        return []
    if deg == 1:
        root = -c[0] / c[1]
        return [root] if root > 1e-9 else []
    if deg == 2:
        disc = c[1] * c[1] - 4.0 * c[2] * c[0]
        if disc < -1e-10:
            return []
        sq = math.sqrt(max(0.0, disc))
        roots = [(-c[1] - sq) / (2.0 * c[2]), (-c[1] + sq) / (2.0 * c[2])]
        return [r for r in roots if r > 1e-9]

    # Normalize monic polynomial
    lead = c[-1]
    monic = [ci / lead for ci in c]

    # Asymmetric initial guesses on a Cauchy-scaled circle to avoid symmetry traps
    radius = 1.0 + max(abs(x) for x in monic[:-1])
    radius = min(radius, 10.0)
    z = [
        radius * complex(math.cos(0.37 + 2.0 * math.pi * k / deg), math.sin(0.37 + 2.0 * math.pi * k / deg))
        for k in range(deg)
    ]

    for _ in range(120):
        max_step = 0.0
        for i in range(deg):
            zi = z[i]
            denom = 1.0 + 0j
            for j in range(deg):
                if i != j:
                    diff = zi - z[j]
                    if abs(diff) < 1e-15:
                        diff = complex(1e-12, 1e-12)
                    denom *= diff
            step = _poly_eval_complex(monic, zi) / denom
            z[i] = zi - step
            if abs(step) > max_step:
                max_step = abs(step)
        if max_step < 1e-13:
            break

    # Polish real roots with 4 real Newton steps & filter positive real roots
    roots_out: List[float] = []
    deriv = [k * monic[k] for k in range(1, deg + 1)]
    for zk in z:
        if abs(zk.imag) < 1e-5 and zk.real > 1e-7:
            x = zk.real
            for _ in range(6):
                fx = _poly_eval_complex(monic, x).real
                dfx = _poly_eval_complex(deriv, x).real
                if abs(dfx) < 1e-15:
                    break
                x -= fx / dfx
            if x > 1e-7 and abs(_poly_eval_complex(monic, x).real) < 1e-6:
                if not any(abs(x - prev) < 1e-6 for prev in roots_out):
                    roots_out.append(x)
    return roots_out


def _solve_3x3(a: List[List[float]], b: List[float]) -> List[float] | None:
    """Solve 3x3 linear system A x = b with partial pivoting."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-15:
            return None
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        diag = m[col][col]
        for r in range(col + 1, 3):
            factor = m[r][col] / diag
            for k in range(col, 4):
                m[r][k] -= factor * m[col][k]
    x = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][k] * x[k] for k in range(r + 1, 3))
        x[r] = s / m[r][r]
    return x


def _refine_depths(
    s: Tuple[float, float, float],
    a2: float,
    b2: float,
    c2: float,
    cos_a: float,
    cos_b: float,
    cos_g: float,
) -> Tuple[float, float, float]:
    """Polish (s0, s1, s2) with 3 Newton-Raphson iterations against Law of Cosines."""
    s0, s1, s2 = s
    for _ in range(4):
        f1 = s1 * s1 + s2 * s2 - 2.0 * s1 * s2 * cos_a - a2
        f2 = s0 * s0 + s2 * s2 - 2.0 * s0 * s2 * cos_b - b2
        f3 = s0 * s0 + s1 * s1 - 2.0 * s0 * s1 * cos_g - c2
        if max(abs(f1), abs(f2), abs(f3)) < 1e-10:
            break
        jac = [
            [0.0, 2.0 * (s1 - s2 * cos_a), 2.0 * (s2 - s1 * cos_a)],
            [2.0 * (s0 - s2 * cos_b), 0.0, 2.0 * (s2 - s0 * cos_b)],
            [2.0 * (s0 - s1 * cos_g), 2.0 * (s1 - s0 * cos_g), 0.0],
        ]
        delta = _solve_3x3(jac, [-f1, -f2, -f3])
        if delta is None:
            break
        ns0, ns1, ns2 = s0 + delta[0], s1 + delta[1], s2 + delta[2]
        if ns0 <= 0.0 or ns1 <= 0.0 or ns2 <= 0.0:
            break
        s0, s1, s2 = ns0, ns1, ns2
    return (s0, s1, s2)


def _align_triangle_rigid(
    model_pts: Tuple[Vec3, Vec3, Vec3],
    cam_pts: Tuple[Vec3, Vec3, Vec3],
) -> Tuple[Mat3, Vec3]:
    """Recover exact right-handed (R, t) mapping model_pts -> cam_pts via triad alignment."""
    p0, p1, p2 = model_pts
    q0, q1, q2 = cam_pts

    e1 = v_unit(v_sub(p1, p0))
    e3 = v_unit(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
    e2 = v_cross(e3, e1)
    m_model = m_from_cols(e1, e2, e3)

    n1 = v_unit(v_sub(q1, q0))
    n3 = v_unit(v_cross(v_sub(q1, q0), v_sub(q2, q0)))
    n2 = v_cross(n3, n1)
    m_cam = m_from_cols(n1, n2, n3)

    r_cam = m_mul(m_cam, m_transpose(m_model))
    # Centroid alignment for optimal translation accuracy
    p_bar = v_scale(v_add(v_add(p0, p1), p2), 1.0 / 3.0)
    q_bar = v_scale(v_add(v_add(q0, q1), q2), 1.0 / 3.0)
    t_cam = v_sub(q_bar, m_vec(r_cam, p_bar))
    return r_cam, t_cam


def solve_p3p(
    model_pts: Tuple[Vec3, Vec3, Vec3],
    unit_rays_cam: Tuple[Vec3, Vec3, Vec3],
    max_dist_err_mm: float = 1e-4,
) -> List[P3PSolution]:
    """Solve P3P via Grunert's quartic and return all valid camera-frame poses.

    Args:
        model_pts: (P0, P1, P2) known 3D rigid marker coordinates in mm.
        unit_rays_cam: (f0, f1, f2) corresponding unit camera rays (Z > 0).
        max_dist_err_mm: Reject spurious roots whose pairwise edge lengths deviate
            more than this threshold.
    """
    p0, p1, p2 = model_pts
    f0, f1, f2 = (v_unit(unit_rays_cam[0]), v_unit(unit_rays_cam[1]), v_unit(unit_rays_cam[2]))

    a = v_dist(p1, p2)
    b = v_dist(p0, p2)
    c = v_dist(p0, p1)
    if min(a, b, c) < 1e-6:
        raise ValueError("Degenerate model triangle")

    a2, b2, c2 = a * a, b * b, c * c
    cos_a = max(-1.0, min(1.0, v_dot(f1, f2)))
    cos_b = max(-1.0, min(1.0, v_dot(f0, f2)))
    cos_g = max(-1.0, min(1.0, v_dot(f0, f1)))

    k1 = a2 / b2
    k2 = c2 / b2
    p = k1 - k2

    # u = N(v) / D(v), substituted into Eq(B):
    #   N(v)^2 - 2*cos_g * N(v)*D(v) + M(v)*D(v)^2 = 0
    poly_n = [-(1.0 + p), 2.0 * p * cos_b, 1.0 - p]
    poly_d = [-2.0 * cos_g, 2.0 * cos_a]
    poly_m = [1.0 - k2, 2.0 * k2 * cos_b, -k2]

    t1 = _poly_mul(poly_n, poly_n)
    t2 = [-2.0 * cos_g * x for x in _poly_mul(poly_n, poly_d)]
    t3 = _poly_mul(poly_m, _poly_mul(poly_d, poly_d))
    quartic = _poly_add(_poly_add(t1, t2), t3)

    v_roots = _solve_real_positive_roots(quartic)

    # Collect candidate (u, v) pairs
    uv_candidates: List[Tuple[float, float]] = []
    for v in v_roots:
        denom = poly_d[0] + poly_d[1] * v
        if abs(denom) > 1e-10:
            num = poly_n[0] + poly_n[1] * v + poly_n[2] * v * v
            u = num / denom
            if u > 1e-7:
                uv_candidates.append((u, v))

    # Handle rare degenerate case where BOTH D(v) == 0 and N(v) == 0 (0/0)
    if abs(cos_a) > 1e-9:
        v_deg = cos_g / cos_a
        n_deg = poly_n[0] + poly_n[1] * v_deg + poly_n[2] * v_deg * v_deg
        if v_deg > 1e-7 and abs(n_deg) < 1e-7:
            c_term = 1.0 - k2 + 2.0 * k2 * cos_b * v_deg - k2 * v_deg * v_deg
            disc = cos_g * cos_g - c_term
            if disc >= -1e-10:
                sq = math.sqrt(max(0.0, disc))
                for u in (cos_g - sq, cos_g + sq):
                    if u > 1e-7:
                        uv_candidates.append((u, v_deg))

    solutions: List[P3PSolution] = []
    for u, v in uv_candidates:
        denom_s0 = 1.0 + v * v - 2.0 * v * cos_b
        if denom_s0 <= 1e-12:
            continue
        s0 = math.sqrt(b2 / denom_s0)
        s1 = u * s0
        s2 = v * s0
        s0, s1, s2 = _refine_depths((s0, s1, s2), a2, b2, c2, cos_a, cos_b, cos_g)

        q0 = v_scale(f0, s0)
        q1 = v_scale(f1, s1)
        q2 = v_scale(f2, s2)

        # Verify rigid triangle side lengths
        err = max(
            abs(v_dist(q1, q2) - a),
            abs(v_dist(q0, q2) - b),
            abs(v_dist(q0, q1) - c),
        )
        if err > max_dist_err_mm:
            continue

        # Skip near-duplicate depth solutions
        if any(
            max(abs(s0 - ex.depths_mm[0]), abs(s1 - ex.depths_mm[1]), abs(s2 - ex.depths_mm[2])) < 1e-2
            for ex in solutions
        ):
            continue

        # Ensure non-collinear reconstructed points before triad alignment
        if v_norm(v_cross(v_sub(q1, q0), v_sub(q2, q0))) < 1e-6:
            continue

        r_cam, t_cam = _align_triangle_rigid(model_pts, (q0, q1, q2))
        if m_det(r_cam) < 0.99:
            continue
        solutions.append(
            P3PSolution(
                r_cam=r_cam,
                t_cam=t_cam,
                depths_mm=(s0, s1, s2),
                max_distance_err_mm=err,
            )
        )

    return solutions
