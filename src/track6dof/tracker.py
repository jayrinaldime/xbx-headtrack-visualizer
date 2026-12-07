"""Stateful 3-point correspondence + 6DoF head pose tracker.

Turns raw unlabeled 2D IR blobs from each TrackIR 5 frame into a continuous,
disambiguated 6DoF pose in Pilot / X-Plane coordinates using:
  1. Blob-to-marker correspondence (cold-start geometry + frame-to-frame
     reprojection matching, automatically rejecting stray glare blobs).
  2. Exact Grunert P3P solver returning all up to 4 geometric solutions.
  3. Temporal continuity disambiguation (picks the candidate closest to the
     previous frame in geodesic rotation + translation space).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .math3d import (
    IDENTITY_MAT3,
    R_CAM_TO_PILOT,
    Mat3,
    Vec3,
    euler_to_mat3,
    mat3_to_euler,
    m_mul,
    m_transpose,
    m_vec,
    rotation_angle_deg,
    v_add,
    v_dist,
    v_sub,
)
from .model import CameraIntrinsics, ClipModel
from .p3p import P3PSolution, solve_p3p


@dataclass(frozen=True)
class Blob2D:
    """One 2D IR dot centroid from a TrackIR 5 frame."""

    u: float
    v: float
    area: float = 0.0


@dataclass(frozen=True)
class Pose6DoF:
    """Solved 6DoF head/clip pose in Pilot / X-Plane coordinates.

    Axes:
      yaw_deg   (+): Turn head right
      pitch_deg (+): Look up
      roll_deg  (+): Tilt head right (right ear down)
      x_mm      (+): Move right
      y_mm      (+): Move up
      z_mm      (+): Move backward (away from camera / aft in cockpit)
    """

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    x_mm: float
    y_mm: float
    z_mm: float
    r_pilot: Mat3
    t_pilot: Vec3
    reproj_err_px: float
    num_candidates: int
    assigned_blobs: Tuple[Blob2D, Blob2D, Blob2D]


def _blob_dist_sq(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    du = a[0] - b[0]
    dv = a[1] - b[1]
    return du * du + dv * dv


class HeadTracker6DoF:
    """Tracks a 3-point rigid clip across sequential 2D IR blob frames."""

    def __init__(
        self,
        camera: CameraIntrinsics,
        clip: ClipModel,
        min_depth_mm: float = 150.0,
        max_depth_mm: float = 2500.0,
        max_match_px: float = 80.0,
        cold_start_ref_r: Optional[Mat3] = None,
    ) -> None:
        self.camera = camera
        self.clip = clip
        self.min_depth_mm = min_depth_mm
        self.max_depth_mm = max_depth_mm
        self.max_match_px = max_match_px
        if cold_start_ref_r is not None:
            self.cold_start_ref_r = cold_start_ref_r
        elif clip.name == "trackclip_passive" and abs(clip.points_mm[0][2]) < 1.0:
            # Passive TrackClip sits on a cap brim tilted backward ~45 deg; using a
            # realistic pitch prior prevents P3P cold-start mirror-ghost locks when
            # the camera is mounted above the cap (monitor-top mount, y < 0; ISSUE-03).
            self.cold_start_ref_r = euler_to_mat3(0.0, 45.0, 0.0)
        else:
            self.cold_start_ref_r = IDENTITY_MAT3
        self._last_pose: Optional[Pose6DoF] = None
        self._neutral_r: Optional[Mat3] = None
        self._neutral_t: Optional[Vec3] = None
        self._pivot_offset_mm: Vec3 = clip.pivot_offset_mm

    @property
    def last_pose(self) -> Optional[Pose6DoF]:
        return self._last_pose

    def set_neutral_reference(
        self,
        r_neutral_pilot: Optional[Mat3],
        t_neutral_pilot: Optional[Vec3],
        pivot_offset_mm: Optional[Vec3] = None,
    ) -> None:
        """Supply the recentered neutral clip pose so P3P disambiguation stays inside
        physically possible human head range and never locks upside-down onto mirror ghosts."""
        self._neutral_r = r_neutral_pilot
        self._neutral_t = t_neutral_pilot
        if pivot_offset_mm is not None:
            self._pivot_offset_mm = pivot_offset_mm

    def reset(self) -> None:
        """Clear temporal tracking state (forces cold-start acquisition on next frame)."""
        self._last_pose = None
        self._neutral_r = None
        self._neutral_t = None

    def _label_triplet_cold_start(
        self, selected: Sequence[Blob2D]
    ) -> Tuple[Blob2D, Blob2D, Blob2D]:
        # Highest point in image (smallest v unless flip_y=True)
        top_idx = min(range(3), key=lambda i: -selected[i].v if self.camera.flip_y else selected[i].v)
        rem = [selected[i] for i in range(3) if i != top_idx]

        # Remember R_CAM_TO_PILOT: X_pilot = -X_cam when flip_x=False.
        # So P1 = Left_pilot (X_pilot < 0) has LARGER u when flip_x=False,
        # and P2 = Right_pilot (X_pilot > 0) has SMALLER u when flip_x=False.
        if self.camera.flip_x:
            rem.sort(key=lambda b: b.u)  # smaller u -> Left_pilot, larger u -> Right_pilot
        else:
            rem.sort(key=lambda b: -b.u)  # larger u -> Left_pilot, smaller u -> Right_pilot

        return (selected[top_idx], rem[0], rem[1])

    def _associate_cold_start(self, blobs: Sequence[Blob2D]) -> Optional[Tuple[Blob2D, Blob2D, Blob2D]]:
        """Label 3 unlabeled blobs as (Top, Left_pilot, Right_pilot) without history.

        When more than 3 blobs are visible (e.g., stray IR glare from lamps or
        glasses lenses; ISSUE-07), evaluates candidate triplets via P3P geometry
        consistency instead of blindly trusting the 3 largest-area blobs.
        """
        if len(blobs) < 3:
            return None
        if len(blobs) == 3:
            return self._label_triplet_cold_start(blobs)

        # Cap candidate pool to at most 8 blobs so C(8,3)=56 triplets stays fast.
        pool = sorted(blobs, key=lambda b: b.area, reverse=True)[:8]
        best_cost = float("inf")
        best_triplet: Optional[Tuple[Blob2D, Blob2D, Blob2D]] = None

        for combo in itertools.combinations(pool, 3):
            assigned = self._label_triplet_cold_start(combo)
            rays = (
                self.camera.unproject_ray_cam(assigned[0].u, assigned[0].v),
                self.camera.unproject_ray_cam(assigned[1].u, assigned[1].v),
                self.camera.unproject_ray_cam(assigned[2].u, assigned[2].v),
            )
            raw_solutions = solve_p3p(self.clip.points_mm, rays)
            if not raw_solutions:
                continue
            candidates = [
                self._to_pilot_pose(sol, assigned, len(raw_solutions))
                for sol in raw_solutions
            ]
            best = self._select_best_candidate(candidates, None)
            if best is None:
                continue
            # Prefer geometrically plausible upright poses with low reprojection error.
            cost = (
                rotation_angle_deg(self.cold_start_ref_r, best.r_pilot)
                + 0.015 * abs(best.z_mm - 650.0)
                + 5.0 * best.reproj_err_px
            )
            if cost < best_cost:
                best_cost = cost
                best_triplet = assigned

        if best_triplet is not None:
            return best_triplet
        return self._label_triplet_cold_start(pool[:3])

    def _associate_from_previous(
        self,
        blobs: Sequence[Blob2D],
        prev_pose: Pose6DoF,
    ) -> Optional[Tuple[Blob2D, Blob2D, Blob2D]]:
        """Match detected blobs against predicted 2D projections from previous frame.

        Handles arbitrary head roll/yaw and automatically rejects extra glare blobs
        when len(blobs) > 3.
        """
        if len(blobs) < 3:
            return None
        world_pts = self.clip.transform_points(prev_pose.r_pilot, prev_pose.t_pilot)
        try:
            preds = tuple(self.camera.project_pilot_point(pt) for pt in world_pts)
        except ValueError:
            return None

        # Pre-filter to at most the 8 closest blobs if scene has heavy clutter
        if len(blobs) > 8:
            scored = sorted(
                blobs,
                key=lambda b: min(_blob_dist_sq((b.u, b.v), p) for p in preds),
            )[:8]
        else:
            scored = list(blobs)

        best_cost = float("inf")
        best_triplet: Optional[Tuple[Blob2D, Blob2D, Blob2D]] = None
        max_sq = self.max_match_px * self.max_match_px

        for b0, b1, b2 in itertools.permutations(scored, 3):
            d0 = _blob_dist_sq((b0.u, b0.v), preds[0])
            if d0 > max_sq:
                continue
            d1 = _blob_dist_sq((b1.u, b1.v), preds[1])
            if d1 > max_sq:
                continue
            d2 = _blob_dist_sq((b2.u, b2.v), preds[2])
            if d2 > max_sq:
                continue
            cost = d0 + d1 + d2
            if cost < best_cost:
                best_cost = cost
                best_triplet = (b0, b1, b2)

        return best_triplet

    def _to_pilot_pose(
        self,
        sol: P3PSolution,
        assigned: Tuple[Blob2D, Blob2D, Blob2D],
        num_candidates: int,
    ) -> Pose6DoF:
        r_pilot = m_mul(R_CAM_TO_PILOT, sol.r_cam)
        t_pilot = m_vec(R_CAM_TO_PILOT, sol.t_cam)
        yaw, pitch, roll = mat3_to_euler(r_pilot)

        # Compute RMS pixel reprojection error
        world_pts = self.clip.transform_points(r_pilot, t_pilot)
        sq_errs = []
        for pt, blob in zip(world_pts, assigned):
            pu, pv = self.camera.project_pilot_point(pt)
            sq_errs.append(_blob_dist_sq((pu, pv), (blob.u, blob.v)))
        reproj_err = math.sqrt(sum(sq_errs) / 3.0)

        return Pose6DoF(
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            x_mm=t_pilot[0],
            y_mm=t_pilot[1],
            z_mm=t_pilot[2],
            r_pilot=r_pilot,
            t_pilot=t_pilot,
            reproj_err_px=reproj_err,
            num_candidates=num_candidates,
            assigned_blobs=assigned,
        )

    def _select_best_candidate(
        self,
        candidates: List[Pose6DoF],
        prev_pose: Optional[Pose6DoF],
    ) -> Optional[Pose6DoF]:
        """Disambiguate among P3P solutions using temporal continuity, neck-pivot
        kinematics, and physical human head bounds around the neutral pose."""
        plausible = [
            c for c in candidates if self.min_depth_mm <= c.z_mm <= self.max_depth_mm
        ]
        if not plausible:
            return None

        ref_r = self._neutral_r if self._neutral_r is not None else self.cold_start_ref_r

        def _neck_delta(pose: Pose6DoF) -> Optional[Vec3]:
            if self._neutral_r is None or self._neutral_t is None:
                return None
            r_head = m_mul(pose.r_pilot, m_transpose(self._neutral_r))
            dt_clip = v_sub(pose.t_pilot, self._neutral_t)
            p = self._pivot_offset_mm
            return v_add(dt_clip, v_sub(m_vec(r_head, p), p))

        def _envelope_penalty(c: Pose6DoF) -> float:
            # When recentered, a human head facing a monitor cannot twist past ~95 deg yaw,
            # ~72 deg pitch, or ~65 deg roll; mirror-ghost upside-down poses violate this cleanly.
            if self._neutral_r is None:
                return 0.0
            hy, hp, hr = mat3_to_euler(m_mul(c.r_pilot, m_transpose(self._neutral_r)))
            if abs(hy) > 95.0 or abs(hp) > 72.0 or abs(hr) > 65.0:
                return 5000.0
            return 0.0

        if prev_pose is not None:
            prev_neck = _neck_delta(prev_pose)

            # Temporal continuity: weight 1 deg rotation ~ 3 mm translation, plus
            # neck-pivot kinematic continuity and physical head-range guard.
            def continuity_cost(c: Pose6DoF) -> float:
                ang = rotation_angle_deg(prev_pose.r_pilot, c.r_pilot)
                trans = v_dist(prev_pose.t_pilot, c.t_pilot)
                cost = ang * 3.0 + trans + _envelope_penalty(c)
                if prev_neck is not None:
                    cand_neck = _neck_delta(c)
                    if cand_neck is not None:
                        cost += 1.5 * v_dist(prev_neck, cand_neck)
                return cost

            return min(plausible, key=continuity_cost)

        # Cold start or post-occlusion re-acquisition: pick the solution closest to
        # the recentered neutral head pose (or default upright prior before recenter).
        def prior_cost(c: Pose6DoF) -> float:
            ang = rotation_angle_deg(ref_r, c.r_pilot)
            return ang + 0.01 * abs(c.z_mm - 650.0) + _envelope_penalty(c)

        return min(plausible, key=prior_cost)

    def update(self, blobs: Sequence[Blob2D]) -> Optional[Pose6DoF]:
        """Process one frame of unlabeled 2D IR blobs and return the 6DoF pose."""
        if len(blobs) < 3:
            return None

        assigned: Optional[Tuple[Blob2D, Blob2D, Blob2D]] = None
        if self._last_pose is not None:
            assigned = self._associate_from_previous(blobs, self._last_pose)

        used_cold_start = False
        if assigned is None:
            assigned = self._associate_cold_start(blobs)
            used_cold_start = True
        if assigned is None:
            return None

        rays = (
            self.camera.unproject_ray_cam(assigned[0].u, assigned[0].v),
            self.camera.unproject_ray_cam(assigned[1].u, assigned[1].v),
            self.camera.unproject_ray_cam(assigned[2].u, assigned[2].v),
        )
        raw_solutions = solve_p3p(self.clip.points_mm, rays)
        if not raw_solutions:
            return None

        candidates = [
            self._to_pilot_pose(sol, assigned, len(raw_solutions))
            for sol in raw_solutions
        ]
        ref_pose = None if used_cold_start else self._last_pose
        best = self._select_best_candidate(candidates, ref_pose)
        if best is not None:
            self._last_pose = best
        return best
