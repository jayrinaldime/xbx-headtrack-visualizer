"""Pure-Python 6DoF head-tracking math prototype for TrackIR 5."""

from .curves import AXIS_NAMES, AxisCurve, ProfileManager, TrackingProfile
from .filters import OneEuro6DoF, OneEuroConfig, OneEuroScalar
from .led_status import LedStatus, compute_tracking_led_status
from .math3d import (
    Mat3,
    Vec3,
    euler_to_mat3,
    mat3_to_euler,
    rotation_angle_deg,
)
from .model import (
    CameraIntrinsics,
    ClipModel,
    HardwareSettings,
    StatusLedConfig,
    TrackIRModelConfig,
    load_model_config,
    save_hardware_settings,
    save_status_led_config,
)
from .p3p import P3PSolution, solve_p3p
from .pipeline import HeadPoseOutput, HeadTrackingPipeline
from .tracker import Blob2D, HeadTracker6DoF, Pose6DoF
from .usb_driver import (
    TrackIR5Config,
    TrackIR5DeviceInfo,
    TrackIR5Driver,
    TrackIR5Frame,
)
from .xreal_imu import (
    XrealDeviceInfo,
    XrealPose,
    XrealXbxDriver,
)

__all__ = [
    "AXIS_NAMES",
    "AxisCurve",
    "Blob2D",
    "CameraIntrinsics",
    "ClipModel",
    "HardwareSettings",
    "HeadPoseOutput",
    "HeadTracker6DoF",
    "HeadTrackingPipeline",
    "LedStatus",
    "Mat3",
    "OneEuro6DoF",
    "OneEuroConfig",
    "OneEuroScalar",
    "P3PSolution",
    "Pose6DoF",
    "ProfileManager",
    "StatusLedConfig",
    "TrackIR5Config",
    "TrackIR5DeviceInfo",
    "TrackIR5Driver",
    "TrackIR5Frame",
    "TrackIRModelConfig",
    "TrackingProfile",
    "Vec3",
    "XrealDeviceInfo",
    "XrealPose",
    "XrealXbxDriver",
    "compute_tracking_led_status",
    "euler_to_mat3",
    "load_model_config",
    "mat3_to_euler",
    "rotation_angle_deg",
    "save_hardware_settings",
    "save_status_led_config",
    "solve_p3p",
]
