"""Full 6DoF head-tracking pipeline: P3P -> SO(3) Recenter -> Neck Pivot -> One-Euro Filter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from .curves import TrackingProfile
from .filters import OneEuro6DoF, OneEuroConfig
from .math3d import (
    IDENTITY_MAT3,
    Mat3,
    Vec3,
    mat3_to_euler,
    m_mul,
    m_transpose,
    m_vec,
    rot_x,
    rot_y,
    v_add,
    v_sub,
)
from .model import CameraIntrinsics, ClipModel
from .tracker import Blob2D, HeadTracker6DoF, Pose6DoF


@dataclass(frozen=True)
class HeadPoseOutput:
    """Recentered, pivot-compensated, smoothed 6DoF head pose ready for cockpit output.

    All axes are zeroed at the user's comfortable recentered neutral posture:
      yaw_deg   (+): Turn head right
      pitch_deg (+): Look up
      roll_deg  (+): Tilt head right (right ear down)
      x_mm      (+): Lean right
      y_mm      (+): Sit taller / move up
      z_mm      (+): Lean back / aft (negative = lean forward toward instruments)
    """

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    x_mm: float
    y_mm: float
    z_mm: float
    raw_yaw_deg: float
    raw_pitch_deg: float
    raw_roll_deg: float
    raw_x_mm: float
    raw_y_mm: float
    raw_z_mm: float
    tracking_valid: bool
    occluded_frames: int
    occluded_sec: float = 0.0
    hold_remaining_sec: float = 0.0
    reacquiring: bool = False
    reacquire_sec: float = 0.0
    reacquire_target_sec: float = 0.0


class HeadTrackingPipeline:
    """End-to-end 2D IR blobs -> recentered, pivot-compensated, filtered 6DoF output."""

    def __init__(
        self,
        camera: CameraIntrinsics,
        clip: ClipModel,
        filter_config: Optional[OneEuroConfig] = None,
        pivot_offset_mm: Optional[Vec3] = None,
        camera_pitch_deg: float = 0.0,
        camera_yaw_deg: float = 0.0,
        max_occlusion_frames: Optional[int] = None,
        max_occlusion_sec: Optional[float] = 3.0,
        reacquire_confirm_sec: float = 0.0,
        max_reproj_err_px: float = 6.0,
        rotation_only_3dof: bool = False,
        flip_x: bool = False,
        flip_y: bool = False,
        enable_smoothing: bool = True,
        profile: Optional[TrackingProfile] = None,
    ) -> None:
        self.camera = camera
        self.clip = clip
        self.tracker = HeadTracker6DoF(camera, clip)
        eff_filter = (
            profile.smoothing
            if (filter_config is None and profile is not None and profile.smoothing is not None)
            else filter_config
        )
        self.filter = OneEuro6DoF(eff_filter)
        self.profile: Optional[TrackingProfile] = profile
        self.pivot_offset_mm: Vec3 = (
            pivot_offset_mm if pivot_offset_mm is not None else clip.pivot_offset_mm
        )
        # Optional mounting alignment if the TrackIR 5 camera sits tilted up/down on the monitor
        self.r_cam_mount: Mat3 = m_mul(
            rot_y(-math.radians(camera_yaw_deg)),
            rot_x(math.radians(camera_pitch_deg)),
        )
        self.max_occlusion_frames = max_occlusion_frames
        # max_occlusion_sec=None means hold last valid position & rotation indefinitely while lost
        self.max_occlusion_sec = None if max_occlusion_sec is None else max(0.0, float(max_occlusion_sec))
        # When > 0, after any tracking loss keep holding the last valid pose until continuous
        # valid tracking has been re-established for reacquire_confirm_sec seconds.
        self.reacquire_confirm_sec = max(0.0, float(reacquire_confirm_sec))
        self.max_reproj_err_px = max(0.5, float(max_reproj_err_px))
        self.rotation_only_3dof = bool(rotation_only_3dof)
        self.flip_x = bool(flip_x)
        self.flip_y = bool(flip_y)
        self.enable_smoothing = enable_smoothing

        self._neutral_r: Optional[Mat3] = None
        self._neutral_t: Optional[Vec3] = None
        self._last_world_r: Optional[Mat3] = None
        self._last_world_t: Optional[Vec3] = None
        self._last_output: Optional[HeadPoseOutput] = None
        self._occluded_frames: int = 0
        self._accum_occluded_dt: float = 0.0
        self._needs_reacquire: bool = False
        self._reacquire_sec: float = 0.0

    @property
    def is_centered(self) -> bool:
        return self._neutral_r is not None

    def set_camera_flip(self, flip_x: bool, flip_y: bool) -> None:
        """Update CameraIntrinsics.flip_x / flip_y live and reset tracking state cleanly."""
        fx = bool(flip_x)
        fy = bool(flip_y)
        if fx == bool(self.camera.flip_x) and fy == bool(self.camera.flip_y):
            return
        c = self.camera
        new_cam = CameraIntrinsics(
            name=c.name,
            width_px=c.width_px,
            height_px=c.height_px,
            cx_px=c.cx_px,
            cy_px=c.cy_px,
            fx_px=c.fx_px,
            fy_px=c.fy_px,
            frame_rate_hz=c.frame_rate_hz,
            flip_x=fx,
            flip_y=fy,
        )
        self.camera = new_cam
        self.tracker.camera = new_cam
        self.reset()

    def set_camera_flip_x(self, flip_x: bool) -> None:
        """Update CameraIntrinsics.flip_x live while preserving flip_y."""
        self.set_camera_flip(flip_x, self.camera.flip_y)

    def set_camera_flip_y(self, flip_y: bool) -> None:
        """Update CameraIntrinsics.flip_y live while preserving flip_x."""
        self.set_camera_flip(self.camera.flip_x, flip_y)

    def set_profile(self, profile: Optional[TrackingProfile]) -> None:
        """Activate a response-curve profile, or pass None to deactivate (raw 1:1)."""
        self.profile = profile
        if profile is not None and profile.smoothing is not None:
            self.filter = OneEuro6DoF(profile.smoothing)

    def reset(self) -> None:
        """Reset solver, recenter reference, and smoothing state."""
        self.tracker.reset()
        self.filter.reset()
        self._neutral_r = None
        self._neutral_t = None
        self._last_world_r = None
        self._last_world_t = None
        self._last_output = None
        self._occluded_frames = 0
        self._accum_occluded_dt = 0.0
        self._needs_reacquire = False
        self._reacquire_sec = 0.0

    def _sync_tracker_neutral_reference(self) -> None:
        if self._neutral_r is None or self._neutral_t is None:
            self.tracker.set_neutral_reference(None, None, self.pivot_offset_mm)
            return
        r_inv = m_transpose(self.r_cam_mount)
        r0_cam = m_mul(r_inv, self._neutral_r)
        t0_cam = m_vec(r_inv, self._neutral_t)
        p_cam = m_vec(r_inv, self.pivot_offset_mm)
        self.tracker.set_neutral_reference(r0_cam, t0_cam, p_cam)

    def recenter(self) -> bool:
        """Capture the latest valid pose as the neutral (0, 0, 0, 0, 0, 0) reference."""
        if self._last_world_r is None or self._last_world_t is None:
            return False
        self._neutral_r = self._last_world_r
        self._neutral_t = self._last_world_t
        self._sync_tracker_neutral_reference()
        self._needs_reacquire = False
        self._reacquire_sec = 0.0
        self._occluded_frames = 0
        self._accum_occluded_dt = 0.0
        self.filter.reset((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self._last_output = HeadPoseOutput(
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            x_mm=0.0,
            y_mm=0.0,
            z_mm=0.0,
            raw_yaw_deg=0.0,
            raw_pitch_deg=0.0,
            raw_roll_deg=0.0,
            raw_x_mm=0.0,
            raw_y_mm=0.0,
            raw_z_mm=0.0,
            tracking_valid=True,
            occluded_frames=0,
            occluded_sec=0.0,
            hold_remaining_sec=0.0 if self.max_occlusion_sec is None else self.max_occlusion_sec,
            reacquiring=False,
            reacquire_sec=0.0,
            reacquire_target_sec=self.reacquire_confirm_sec,
        )
        return True

    def _apply_recenter_and_pivot(
        self, r_world: Mat3, t_world: Vec3
    ) -> tuple[float, float, float, float, float, float]:
        """Compute pure head rotation & neck-pivot-compensated translation relative to neutral.

        Because the clip is rigidly attached to the head:
            R_world = R_head @ R_neutral  =>  R_head = R_world @ R_neutral^T
        This cancels any arbitrary cap brim tilt or seating posture without cross-axis
        Euler coupling.

        For the neck pivot offset p_neck = (t_neck - t_clip) in neutral Pilot frame:
            t_world - t_neutral = delta_t_neck + (I - R_head) @ p_neck
        Therefore:
            delta_t_neck = (t_world - t_neutral) + (R_head - I) @ p_neck
        """
        r0 = self._neutral_r if self._neutral_r is not None else IDENTITY_MAT3
        t0 = self._neutral_t if self._neutral_t is not None else (0.0, 0.0, 0.0)

        r_head = m_mul(r_world, m_transpose(r0))
        yaw, pitch, roll = mat3_to_euler(r_head)

        dt_clip = v_sub(t_world, t0)
        p = self.pivot_offset_mm
        pivot_comp = v_sub(m_vec(r_head, p), p)  # (R_head - I) @ p_neck
        dt_neck = v_add(dt_clip, pivot_comp)

        return (yaw, pitch, roll, dt_neck[0], dt_neck[1], dt_neck[2])

    def update(
        self,
        blobs: Sequence[Blob2D],
        dt: Optional[float] = None,
        auto_center_first_frame: bool = False,
    ) -> Optional[HeadPoseOutput]:
        """Process one frame of 2D IR blobs and return smoothed, recentered 6DoF pose."""
        if dt is None:
            dt = 1.0 / float(self.camera.frame_rate_hz)

        pose: Optional[Pose6DoF] = self.tracker.update(blobs)
        # Reject poorly tracked frames (excessive reprojection residual) as lost tracking
        if pose is not None and pose.reproj_err_px > self.max_reproj_err_px:
            pose = None

        if pose is None:
            self._occluded_frames += 1
            self._accum_occluded_dt += dt
            if self._last_output is not None and self.reacquire_confirm_sec > 0.0:
                self._needs_reacquire = True
                self._reacquire_sec = 0.0
            within_hold = (
                self._occluded_frames <= self.max_occlusion_frames
                if self.max_occlusion_frames is not None
                else (
                    True
                    if self.max_occlusion_sec is None
                    else self._accum_occluded_dt <= self.max_occlusion_sec
                )
            )
            if self._last_output is not None and within_hold:
                # Hold last valid position & rotation cleanly while not tracked correctly
                o = self._last_output
                if self.max_occlusion_frames is not None:
                    rem_sec = max(
                        0.0,
                        (self.max_occlusion_frames / float(self.camera.frame_rate_hz)) - self._accum_occluded_dt,
                    )
                elif self.max_occlusion_sec is not None:
                    rem_sec = max(0.0, self.max_occlusion_sec - self._accum_occluded_dt)
                else:
                    rem_sec = float("inf")
                if self._accum_occluded_dt > 0.5:
                    # After sustained tracking loss, clear stale prev_pose so re-entry
                    # solves cleanly relative to the neutral cap orientation.
                    self.tracker._last_pose = None
                return HeadPoseOutput(
                    yaw_deg=o.yaw_deg,
                    pitch_deg=o.pitch_deg,
                    roll_deg=o.roll_deg,
                    x_mm=o.x_mm,
                    y_mm=o.y_mm,
                    z_mm=o.z_mm,
                    raw_yaw_deg=o.raw_yaw_deg,
                    raw_pitch_deg=o.raw_pitch_deg,
                    raw_roll_deg=o.raw_roll_deg,
                    raw_x_mm=o.raw_x_mm,
                    raw_y_mm=o.raw_y_mm,
                    raw_z_mm=o.raw_z_mm,
                    tracking_valid=False,
                    occluded_frames=self._occluded_frames,
                    occluded_sec=self._accum_occluded_dt,
                    hold_remaining_sec=rem_sec,
                    reacquiring=False,
                    reacquire_sec=0.0,
                    reacquire_target_sec=self.reacquire_confirm_sec,
                )
            # Hold window expired: clear stale frame-to-frame pose so next re-entry
            # acquires cleanly relative to the neutral cap orientation without ghost lock.
            self.tracker._last_pose = None
            return None

        # Account for total elapsed time across any held occluded frames so OneEuro6DoF
        # computes accurate velocity without a false cutoff spike on recovery (ISSUE-06).
        effective_dt = dt + self._accum_occluded_dt
        self._occluded_frames = 0
        self._accum_occluded_dt = 0.0

        # Apply optional camera mounting tilt calibration into level Pilot/World frame
        r_world = m_mul(self.r_cam_mount, pose.r_pilot)
        t_world = m_vec(self.r_cam_mount, pose.t_pilot)
        self._last_world_r = r_world
        self._last_world_t = t_world

        if auto_center_first_frame and self._neutral_r is None:
            self.recenter()
            return self._last_output

        raw_y, raw_p, raw_r, raw_tx, raw_ty, raw_tz = self._apply_recenter_and_pivot(
            r_world, t_world
        )

        # Hold the previous position & rotation after any tracking loss until continuous
        # valid tracking has been re-established for reacquire_confirm_sec (e.g., 3.0 s).
        if self._needs_reacquire and self._last_output is not None and self.reacquire_confirm_sec > 0.0:
            self._reacquire_sec += dt
            if self._reacquire_sec < self.reacquire_confirm_sec:
                o = self._last_output
                return HeadPoseOutput(
                    yaw_deg=o.yaw_deg,
                    pitch_deg=o.pitch_deg,
                    roll_deg=o.roll_deg,
                    x_mm=o.x_mm,
                    y_mm=o.y_mm,
                    z_mm=o.z_mm,
                    raw_yaw_deg=o.raw_yaw_deg,
                    raw_pitch_deg=o.raw_pitch_deg,
                    raw_roll_deg=o.raw_roll_deg,
                    raw_x_mm=o.raw_x_mm,
                    raw_y_mm=o.raw_y_mm,
                    raw_z_mm=o.raw_z_mm,
                    tracking_valid=False,
                    occluded_frames=0,
                    occluded_sec=0.0,
                    hold_remaining_sec=max(0.0, self.reacquire_confirm_sec - self._reacquire_sec),
                    reacquiring=True,
                    reacquire_sec=self._reacquire_sec,
                    reacquire_target_sec=self.reacquire_confirm_sec,
                )
            # Continuous tracking established for reacquire_confirm_sec! Resume cleanly.
            self._needs_reacquire = False
            self._reacquire_sec = 0.0
            self.filter.reset((raw_y, raw_p, raw_r, raw_tx, raw_ty, raw_tz))
            effective_dt = dt

        if self.enable_smoothing:
            fy, fp, fr, ftx, fty, ftz = self.filter.update(
                raw_y, raw_p, raw_r, raw_tx, raw_ty, raw_tz, effective_dt
            )
        else:
            fy, fp, fr, ftx, fty, ftz = raw_y, raw_p, raw_r, raw_tx, raw_ty, raw_tz

        # Apply user axis flips (applies cleanly to both 3DoF and 6DoF without disrupting P3P)
        if self.flip_x:
            raw_y, fy = -raw_y, -fy
            raw_tx, ftx = -raw_tx, -ftx
        if self.flip_y:
            raw_p, fp = -raw_p, -fp
            raw_ty, fty = -raw_ty, -fty

        if self.profile is not None:
            fy, fp, fr, ftx, fty, ftz = self.profile.map_6dof(fy, fp, fr, ftx, fty, ftz)

        if self.rotation_only_3dof:
            ftx, fty, ftz = 0.0, 0.0, 0.0

        out = HeadPoseOutput(
            yaw_deg=fy,
            pitch_deg=fp,
            roll_deg=fr,
            x_mm=ftx,
            y_mm=fty,
            z_mm=ftz,
            raw_yaw_deg=raw_y,
            raw_pitch_deg=raw_p,
            raw_roll_deg=raw_r,
            raw_x_mm=raw_tx,
            raw_y_mm=raw_ty,
            raw_z_mm=raw_tz,
            tracking_valid=True,
            occluded_frames=0,
            occluded_sec=0.0,
            hold_remaining_sec=0.0 if self.max_occlusion_sec is None else self.max_occlusion_sec,
            reacquiring=False,
            reacquire_sec=0.0,
            reacquire_target_sec=self.reacquire_confirm_sec,
        )
        self._last_output = out
        return out
