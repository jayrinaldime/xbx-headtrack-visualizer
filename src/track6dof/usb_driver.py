"""Python ctypes bridge to the native macOS arm64 C++17 TrackIR 5 driver (`libtrackir5.dylib`).

Zero third-party Python dependencies. Wraps the C ABI (`driver/include/trackir5/c_api.h`)
so Python scripts, `HeadTrackingPipeline`, and future Web UI servers can read live
120 Hz 2D IR blobs directly from physical TrackIR 5 hardware with automatic reconnect
and guaranteed IR-LED shutdown on exit.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .tracker import Blob2D

TIR5_MAX_BLOBS = 32


class _CTir5DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("vid", ctypes.c_uint16),
        ("pid", ctypes.c_uint16),
        ("bcd_device", ctypes.c_uint16),
        ("ep_out", ctypes.c_uint8),
        ("ep_in", ctypes.c_uint8),
        ("ep_in_video", ctypes.c_uint8),
        ("product", ctypes.c_char * 128),
        ("serial", ctypes.c_char * 64),
    ]


class _CTir5Config(ctypes.Structure):
    _fields_ = [
        ("threshold", ctypes.c_uint8),
        ("exposure", ctypes.c_uint16),
        ("ir_intensity", ctypes.c_uint8),
        ("status_led_mask", ctypes.c_uint8),
        ("status_led_bright", ctypes.c_uint8),
        ("video_mode", ctypes.c_uint8),
        ("fps_percent", ctypes.c_uint8),
    ]


class _CTir5Blob(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("area", ctypes.c_int32),
        ("total_weight", ctypes.c_int64),
        ("min_x", ctypes.c_uint16),
        ("max_x", ctypes.c_uint16),
        ("min_y", ctypes.c_uint16),
        ("max_y", ctypes.c_uint16),
        ("segment_count", ctypes.c_uint32),
    ]


class _CTir5Frame(ctypes.Structure):
    _fields_ = [
        ("frame_id", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("mode", ctypes.c_uint8),
        ("raw_size", ctypes.c_uint32),
        ("segment_count", ctypes.c_uint32),
        ("timestamp_us", ctypes.c_uint64),
        ("blob_count", ctypes.c_uint32),
        ("blobs", _CTir5Blob * TIR5_MAX_BLOBS),
    ]


@dataclass(frozen=True)
class TrackIR5Config:
    threshold: int = 150
    exposure: int = 479
    ir_intensity: int = 10
    status_led_mask: int = 0
    status_led_bright: int = 2
    video_mode: int = 5
    fps_percent: int = 100

    def to_ctypes(self) -> _CTir5Config:
        return _CTir5Config(
            threshold=self.threshold,
            exposure=self.exposure,
            ir_intensity=self.ir_intensity,
            status_led_mask=self.status_led_mask,
            status_led_bright=self.status_led_bright,
            video_mode=self.video_mode,
            fps_percent=self.fps_percent,
        )


@dataclass(frozen=True)
class TrackIR5DeviceInfo:
    vid: int
    pid: int
    bcd_device: int
    ep_out: int
    ep_in: int
    ep_in_video: int
    product: str
    serial: str


@dataclass(frozen=True)
class TrackIR5Frame:
    frame_id: int
    flags: int
    mode: int
    raw_size: int
    segment_count: int
    timestamp_us: int
    blobs: Tuple[Blob2D, ...]


def default_dylib_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    cand = repo_root / "deps" / "trackir5-driver-macos" / "build" / "libtrackir5.dylib"
    return cand if cand.is_file() else repo_root / "driver" / "build" / "libtrackir5.dylib"


def _load_lib(dylib_path: Optional[Path] = None) -> ctypes.CDLL:
    path = Path(dylib_path) if dylib_path is not None else default_dylib_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Native driver library not found: {path}. Build it first with `make -C driver`."
        )
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p

    lib.tir5_create.argtypes = []
    lib.tir5_create.restype = vp
    lib.tir5_destroy.argtypes = [vp]
    lib.tir5_destroy.restype = None
    lib.tir5_set_verbose.argtypes = [vp, ctypes.c_int]
    lib.tir5_set_verbose.restype = None
    lib.tir5_open.argtypes = [vp, ctypes.c_uint16]
    lib.tir5_open.restype = ctypes.c_int
    lib.tir5_close.argtypes = [vp]
    lib.tir5_close.restype = None
    lib.tir5_get_info.argtypes = [vp, ctypes.POINTER(_CTir5DeviceInfo)]
    lib.tir5_get_info.restype = ctypes.c_int
    lib.tir5_ensure_firmware.argtypes = [vp, ctypes.c_char_p, ctypes.c_int]
    lib.tir5_ensure_firmware.restype = ctypes.c_int
    lib.tir5_configure.argtypes = [vp, ctypes.POINTER(_CTir5Config)]
    lib.tir5_configure.restype = ctypes.c_int
    lib.tir5_set_threshold.argtypes = [vp, ctypes.c_uint8]
    lib.tir5_set_threshold.restype = ctypes.c_int
    lib.tir5_set_exposure.argtypes = [vp, ctypes.c_uint16]
    lib.tir5_set_exposure.restype = ctypes.c_int
    lib.tir5_set_ir_intensity.argtypes = [vp, ctypes.c_uint8]
    lib.tir5_set_ir_intensity.restype = ctypes.c_int
    lib.tir5_set_status_leds.argtypes = [vp, ctypes.c_uint8, ctypes.c_uint8]
    lib.tir5_set_status_leds.restype = ctypes.c_int
    lib.tir5_start.argtypes = [vp]
    lib.tir5_start.restype = ctypes.c_int
    lib.tir5_read_frame.argtypes = [vp, ctypes.POINTER(_CTir5Frame), ctypes.c_int]
    lib.tir5_read_frame.restype = ctypes.c_int
    lib.tir5_reconnect_and_start.argtypes = [
        vp,
        ctypes.c_char_p,
        ctypes.POINTER(_CTir5Config),
        ctypes.c_int,
    ]
    lib.tir5_reconnect_and_start.restype = ctypes.c_int
    lib.tir5_stop_and_shutdown.argtypes = [vp, ctypes.c_int]
    lib.tir5_stop_and_shutdown.restype = ctypes.c_int
    lib.tir5_last_error.argtypes = [vp]
    lib.tir5_last_error.restype = ctypes.c_char_p
    return lib


class TrackIR5Driver:
    """High-level Python interface to the native `libtrackir5.dylib` macOS USB driver."""

    def __init__(
        self,
        config: Optional[TrackIR5Config] = None,
        firmware_path: Optional[str] = None,
        pid: int = 0,
        verbose: bool = False,
        dylib_path: Optional[Path] = None,
    ) -> None:
        self._lib = _load_lib(dylib_path)
        self._handle = self._lib.tir5_create()
        if not self._handle:
            raise RuntimeError("tir5_create() returned NULL")
        self._config = config or TrackIR5Config()
        self._firmware_path = firmware_path
        self._pid = pid
        self._opened = False
        self._lib.tir5_set_verbose(self._handle, 1 if verbose else 0)
        self._c_frame = _CTir5Frame()

    def _err(self) -> str:
        raw = self._lib.tir5_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"

    def open_and_start(self, force_upload: bool = False) -> TrackIR5DeviceInfo:
        if self._lib.tir5_open(self._handle, self._pid) != 0:
            raise RuntimeError(f"Failed to open TrackIR 5: {self._err()}")
        self._opened = True

        fw_bytes = self._firmware_path.encode("utf-8") if self._firmware_path else None
        if self._lib.tir5_ensure_firmware(self._handle, fw_bytes, 1 if force_upload else 0) != 0:
            self.close(shutdown=False)
            raise RuntimeError(f"Firmware init failed: {self._err()}")

        c_cfg = self._config.to_ctypes()
        if self._lib.tir5_configure(self._handle, ctypes.byref(c_cfg)) != 0:
            self.close(shutdown=True)
            raise RuntimeError(f"Configure failed: {self._err()}")

        if self._lib.tir5_start(self._handle) != 0:
            self.close(shutdown=True)
            raise RuntimeError(f"Start streaming failed: {self._err()}")

        return self.info()

    def info(self) -> TrackIR5DeviceInfo:
        ci = _CTir5DeviceInfo()
        if self._lib.tir5_get_info(self._handle, ctypes.byref(ci)) != 0:
            raise RuntimeError(f"tir5_get_info failed: {self._err()}")
        return TrackIR5DeviceInfo(
            vid=ci.vid,
            pid=ci.pid,
            bcd_device=ci.bcd_device,
            ep_out=ci.ep_out,
            ep_in=ci.ep_in,
            ep_in_video=ci.ep_in_video,
            product=ci.product.decode("utf-8", errors="replace"),
            serial=ci.serial.decode("utf-8", errors="replace"),
        )

    def read_frame(self, timeout_ms: int = 100) -> Tuple[int, Optional[TrackIR5Frame]]:
        """Read one frame.

        Returns `(rc, frame)`:
          rc ==  1: valid decoded `TrackIR5Frame`
          rc ==  0: timeout / non-frame packet (`frame is None`)
          rc == -1: USB disconnect / I/O error
          rc == -2: stream stall (e.g. macOS sleep/wake)
        """
        rc = self._lib.tir5_read_frame(self._handle, ctypes.byref(self._c_frame), timeout_ms)
        if rc != 1:
            return rc, None
        cf = self._c_frame
        blobs: List[Blob2D] = []
        for i in range(min(cf.blob_count, TIR5_MAX_BLOBS)):
            cb = cf.blobs[i]
            blobs.append(Blob2D(u=float(cb.x), v=float(cb.y), area=float(cb.area)))
        return 1, TrackIR5Frame(
            frame_id=int(cf.frame_id),
            flags=int(cf.flags),
            mode=int(cf.mode),
            raw_size=int(cf.raw_size),
            segment_count=int(cf.segment_count),
            timestamp_us=int(cf.timestamp_us),
            blobs=tuple(blobs),
        )

    def reconnect_and_start(self, max_wait_ms: int = 10000) -> bool:
        fw_bytes = self._firmware_path.encode("utf-8") if self._firmware_path else None
        c_cfg = self._config.to_ctypes()
        return (
            self._lib.tir5_reconnect_and_start(
                self._handle, fw_bytes, ctypes.byref(c_cfg), max_wait_ms
            )
            == 0
        )

    def set_threshold(self, threshold: int) -> None:
        if self._lib.tir5_set_threshold(self._handle, int(threshold)) != 0:
            raise RuntimeError(self._err())

    def set_exposure(self, exposure: int) -> None:
        if self._lib.tir5_set_exposure(self._handle, int(exposure)) != 0:
            raise RuntimeError(self._err())

    def set_ir_intensity(self, intensity: int) -> None:
        if self._lib.tir5_set_ir_intensity(self._handle, int(intensity)) != 0:
            raise RuntimeError(self._err())

    def set_status_leds(self, mask: int, brightness: int = 2) -> None:
        if self._lib.tir5_set_status_leds(self._handle, int(mask), int(brightness)) != 0:
            raise RuntimeError(self._err())

    def close(self, shutdown: bool = True, idle_fpga: bool = True) -> None:
        if self._handle and self._opened:
            if shutdown:
                self._lib.tir5_stop_and_shutdown(self._handle, 1 if idle_fpga else 0)
            self._lib.tir5_close(self._handle)
            self._opened = False

    def __enter__(self) -> "TrackIR5Driver":
        self.open_and_start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(shutdown=True, idle_fpga=True)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                self.close(shutdown=True, idle_fpga=True)
            except Exception:
                pass
            try:
                self._lib.tir5_destroy(handle)
            except Exception:
                pass
            self._handle = None
