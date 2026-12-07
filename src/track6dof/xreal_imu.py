"""Python ctypes bridge to the native macOS arm64 C++17 XREAL xbx driver (`libxreal_xbx.dylib`).

Zero third-party Python dependencies. Wraps the C ABI (`xreal_driver/include/xreal_xbx/c_api.h`)
so Python tools and the TrackIR 5 Web Visualizer can stream live ~1000 Hz 3DoF AHRS orientation
directly from physical XREAL xbx a01 / a01+ glasses over Apple IOKit HID alongside active
DisplayPort Alt Mode video.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


class _CXrealPose(ctypes.Structure):
    _fields_ = [
        ("yaw_deg", ctypes.c_float),
        ("pitch_deg", ctypes.c_float),
        ("roll_deg", ctypes.c_float),
        ("qw", ctypes.c_float),
        ("qx", ctypes.c_float),
        ("qy", ctypes.c_float),
        ("qz", ctypes.c_float),
        ("bias_x_dps", ctypes.c_float),
        ("bias_y_dps", ctypes.c_float),
        ("bias_z_dps", ctypes.c_float),
        ("gyro_x_dps", ctypes.c_float),
        ("gyro_y_dps", ctypes.c_float),
        ("gyro_z_dps", ctypes.c_float),
        ("acc_x", ctypes.c_float),
        ("acc_y", ctypes.c_float),
        ("acc_z", ctypes.c_float),
        ("temperature_raw", ctypes.c_int16),
        ("centered", ctypes.c_uint8),
        ("bias_locked", ctypes.c_uint8),
        ("timestamp_ns", ctypes.c_uint64),
        ("sample_count", ctypes.c_uint64),
        ("heartbeat_count", ctypes.c_uint64),
        ("menu_clicks", ctypes.c_uint64),
    ]


class _CXrealDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("vid", ctypes.c_uint16),
        ("pid", ctypes.c_uint16),
        ("product", ctypes.c_char * 128),
        ("serial", ctypes.c_char * 64),
        ("firmware", ctypes.c_char * 64),
    ]


@dataclass(frozen=True)
class XrealDeviceInfo:
    vid: int
    pid: int
    product: str
    serial: str
    firmware: str


@dataclass(frozen=True)
class XrealPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    quat: Tuple[float, float, float, float]
    bias_dps: Tuple[float, float, float]
    gyro_dps: Tuple[float, float, float]
    acc: Tuple[float, float, float]
    temperature_raw: int
    centered: bool
    bias_locked: bool
    timestamp_ns: int
    sample_count: int
    heartbeat_count: int
    menu_clicks: int


def default_xreal_dylib_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    cand = repo_root / "deps" / "xbx-driver-macos" / "build" / "libxreal_xbx.dylib"
    return cand if cand.is_file() else repo_root / "xreal_driver" / "build" / "libxreal_xbx.dylib"


def _load_xreal_lib(dylib_path: Optional[Path] = None) -> ctypes.CDLL:
    path = Path(dylib_path) if dylib_path is not None else default_xreal_dylib_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Native XREAL xbx driver not found: {path}. Build it first with `make -C xreal_driver`."
        )
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p

    lib.xreal_xbx_count_interfaces.argtypes = []
    lib.xreal_xbx_count_interfaces.restype = ctypes.c_int
    lib.xreal_xbx_create.argtypes = []
    lib.xreal_xbx_create.restype = vp
    lib.xreal_xbx_destroy.argtypes = [vp]
    lib.xreal_xbx_destroy.restype = None
    lib.xreal_xbx_open_mcu.argtypes = [vp, ctypes.c_int]
    lib.xreal_xbx_open_mcu.restype = ctypes.c_int
    lib.xreal_xbx_start_3dof.argtypes = [vp]
    lib.xreal_xbx_start_3dof.restype = ctypes.c_int
    lib.xreal_xbx_get_pose.argtypes = [vp, ctypes.POINTER(_CXrealPose)]
    lib.xreal_xbx_get_pose.restype = ctypes.c_int
    lib.xreal_xbx_recenter.argtypes = [vp]
    lib.xreal_xbx_recenter.restype = None
    lib.xreal_xbx_get_info.argtypes = [vp, ctypes.POINTER(_CXrealDeviceInfo)]
    lib.xreal_xbx_get_info.restype = ctypes.c_int
    lib.xreal_xbx_stop_imu.argtypes = [vp]
    lib.xreal_xbx_stop_imu.restype = None
    lib.xreal_xbx_close.argtypes = [vp]
    lib.xreal_xbx_close.restype = None
    lib.xreal_xbx_firmware_version.argtypes = [vp]
    lib.xreal_xbx_firmware_version.restype = ctypes.c_char_p
    lib.xreal_xbx_last_error.argtypes = [vp]
    lib.xreal_xbx_last_error.restype = ctypes.c_char_p
    return lib


class XrealXbxDriver:
    """High-level Python interface to XREAL xbx a01 / a01+ 3DoF IMU streaming."""

    def __init__(self, dylib_path: Optional[Path] = None) -> None:
        self._lib = _load_xreal_lib(dylib_path)
        self._handle = self._lib.xreal_xbx_create()
        if not self._handle:
            raise RuntimeError("xreal_xbx_create() returned NULL")
        self._opened = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
        if getattr(self, "_handle", None):
            self._lib.xreal_xbx_destroy(self._handle)
            self._handle = None

    def last_error(self) -> str:
        raw = self._lib.xreal_xbx_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def open_and_start(self) -> XrealDeviceInfo:
        if self._lib.xreal_xbx_open_mcu(self._handle, 1) != 0:
            raise RuntimeError(f"XREAL xbx MCU open failed: {self.last_error()}")
        if self._lib.xreal_xbx_start_3dof(self._handle) != 0:
            err = self.last_error()
            self._lib.xreal_xbx_close(self._handle)
            raise RuntimeError(f"XREAL xbx IMU start failed: {err}")
        self._opened = True
        cinfo = _CXrealDeviceInfo()
        self._lib.xreal_xbx_get_info(self._handle, ctypes.byref(cinfo))
        return XrealDeviceInfo(
            vid=int(cinfo.vid),
            pid=int(cinfo.pid),
            product=cinfo.product.decode("utf-8", errors="replace"),
            serial=cinfo.serial.decode("utf-8", errors="replace"),
            firmware=cinfo.firmware.decode("utf-8", errors="replace"),
        )

    def get_pose(self) -> Optional[XrealPose]:
        if not self._opened:
            return None
        cp = _CXrealPose()
        rc = self._lib.xreal_xbx_get_pose(self._handle, ctypes.byref(cp))
        if rc <= 0:
            return None
        return XrealPose(
            yaw_deg=float(cp.yaw_deg),
            pitch_deg=float(cp.pitch_deg),
            roll_deg=float(cp.roll_deg),
            quat=(float(cp.qw), float(cp.qx), float(cp.qy), float(cp.qz)),
            bias_dps=(float(cp.bias_x_dps), float(cp.bias_y_dps), float(cp.bias_z_dps)),
            gyro_dps=(float(cp.gyro_x_dps), float(cp.gyro_y_dps), float(cp.gyro_z_dps)),
            acc=(float(cp.acc_x), float(cp.acc_y), float(cp.acc_z)),
            temperature_raw=int(cp.temperature_raw),
            centered=bool(cp.centered),
            bias_locked=bool(cp.bias_locked),
            timestamp_ns=int(cp.timestamp_ns),
            sample_count=int(cp.sample_count),
            heartbeat_count=int(cp.heartbeat_count),
            menu_clicks=int(cp.menu_clicks),
        )

    def recenter(self) -> None:
        if self._handle:
            self._lib.xreal_xbx_recenter(self._handle)

    def close(self) -> None:
        if self._handle and self._opened:
            self._lib.xreal_xbx_close(self._handle)
            self._opened = False
