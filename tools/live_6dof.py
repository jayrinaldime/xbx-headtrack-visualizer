#!/usr/bin/env python3
"""Live TrackIR 5 macOS 6DoF head tracker using native `libtrackir5.dylib` + `track6dof`.

Reads live 120 Hz 2D IR dots directly from the physical TrackIR 5 via ctypes,
runs the 3-point Grunert P3P solver + SO(3) recenter + neck-pivot compensation +
One-Euro smoothing, supports automatic USB reconnect, and guarantees IR LEDs turn
off cleanly on exit or Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from track6dof import (  # noqa: E402
    HeadTrackingPipeline,
    ProfileManager,
    TrackIR5Config,
    TrackIR5Driver,
    compute_tracking_led_status,
    load_model_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream live 6DoF head pose from physical TrackIR 5 on macOS."
    )
    parser.add_argument("--seconds", type=float, default=0.0, help="Auto-stop after N seconds (0 = Ctrl-C)")
    parser.add_argument("--threshold", type=int, default=None, help="IR threshold 0..255 (default: from config)")
    parser.add_argument("--exposure", type=int, default=None, help="CMOS exposure 0..479 (default: from config)")
    parser.add_argument("--ir", type=int, default=None, help="IR LED intensity 0..15 (default: from config)")
    parser.add_argument("--camera-pitch", type=float, default=None, help="Monitor-top camera pitch deg (default: from config)")
    parser.add_argument(
        "--smoothing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable One-Euro smoothing (default: from config)",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Named curve profile from config/profiles/ (default: active_profile)",
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Deactivate curve profiles (raw 1:1 passthrough)",
    )
    parser.add_argument(
        "--status-leds",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable smart side status LEDs (default: from config/trackir5_model.json)",
    )
    parser.add_argument("--no-reconnect", action="store_true", help="Exit on disconnect instead of reconnecting")
    parser.add_argument("--json", action="store_true", help="Emit JSON lines (blobs + 6DoF pose)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose USB driver logs")
    args = parser.parse_args()

    stop = False

    def _on_sig(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    model_cfg = load_model_config(REPO_ROOT / "config" / "trackir5_model.json")
    cam = model_cfg.cameras["trackir5_rev1_rev2"]
    clip = model_cfg.clips["trackclip_passive"]
    led_cfg = model_cfg.status_leds
    hw_cfg = model_cfg.hardware_settings
    leds_enabled = led_cfg.enabled if args.status_leds is None else bool(args.status_leds)
    cam_pitch = hw_cfg.camera_mount_pitch_deg if args.camera_pitch is None else args.camera_pitch
    enable_smoothing = hw_cfg.enable_smoothing if args.smoothing is None else bool(args.smoothing)

    pm = ProfileManager.load(REPO_ROOT / "config" / "profiles")
    if args.no_profile:
        active_profile = None
    elif args.profile is not None:
        active_profile = pm.get(args.profile)
    else:
        active_profile = pm.active_profile

    pipeline = HeadTrackingPipeline(
        camera=cam,
        clip=clip,
        camera_pitch_deg=cam_pitch,
        enable_smoothing=enable_smoothing,
        profile=active_profile,
    )

    usb_cfg = TrackIR5Config(
        threshold=hw_cfg.ir_threshold if args.threshold is None else args.threshold,
        exposure=hw_cfg.cmos_exposure if args.exposure is None else args.exposure,
        ir_intensity=hw_cfg.ir_led_intensity if args.ir is None else args.ir,
    )

    driver = TrackIR5Driver(config=usb_cfg, verbose=args.verbose)
    try:
        info = driver.open_and_start()
        if not args.json:
            print(
                f"Connected: {info.vid:04x}:{info.pid:04x} \"{info.product}\" "
                f"serial={info.serial} EP_OUT=0x{info.ep_out:02x} EP_IN=0x{info.ep_in:02x}"
            )
            print("Waiting for 3 passive TrackClip IR dots (auto-recentering on first lock)...")

        t_start = time.monotonic()
        t_last_print = t_start
        last_ts_us: int | None = None
        last_led_mask: int | None = None
        total_frames = 0
        solved_frames = 0
        window_frames = 0

        def _update_leds(blobs_seq, locked: bool) -> None:
            nonlocal last_led_mask
            if not leds_enabled:
                if last_led_mask != 0:
                    try:
                        driver.set_status_leds(0x00, 0)
                        last_led_mask = 0
                    except Exception:
                        pass
                return
            st = compute_tracking_led_status(
                blobs_seq,
                locked,
                cam,
                clip,
                pipeline.tracker.last_pose,
                partial_style=led_cfg.partial_occlusion_style,
            )
            if st.mask != last_led_mask:
                try:
                    driver.set_status_leds(st.mask, led_cfg.brightness)
                    last_led_mask = st.mask
                except Exception:
                    pass

        _update_leds([], False)

        while not stop:
            if args.seconds > 0.0 and (time.monotonic() - t_start) >= args.seconds:
                break

            rc, frame = driver.read_frame(timeout_ms=100)
            if rc < 0:
                if not args.json:
                    print(f"[usb] Disconnected/stalled (rc={rc}).", file=sys.stderr)
                if args.no_reconnect or stop:
                    break
                if not args.json:
                    print("[usb] Waiting to reconnect...", file=sys.stderr)
                if driver.reconnect_and_start(max_wait_ms=5000 if args.seconds > 0 else 0):
                    last_ts_us = None
                    if not args.json:
                        print("[usb] Reconnected and resumed.", file=sys.stderr)
                    continue
                break
            if rc == 0 or frame is None:
                continue

            total_frames += 1
            window_frames += 1
            if last_ts_us is not None and frame.timestamp_us > last_ts_us:
                dt = (frame.timestamp_us - last_ts_us) * 1e-6
                dt = max(1e-4, min(dt, 0.25))
            else:
                dt = 1.0 / 120.0
            last_ts_us = frame.timestamp_us

            pose = pipeline.update(frame.blobs, dt=dt, auto_center_first_frame=True)
            _update_leds(frame.blobs, bool(pose is not None and pose.tracking_valid))
            if pose is not None and pose.tracking_valid:
                solved_frames += 1

            if args.json:
                rec = {
                    "t_us": frame.timestamp_us,
                    "fid": frame.frame_id,
                    "blobs": [{"u": round(b.u, 3), "v": round(b.v, 3), "area": b.area} for b in frame.blobs],
                    "pose": None
                    if pose is None
                    else {
                        "yaw": round(pose.yaw_deg, 3),
                        "pitch": round(pose.pitch_deg, 3),
                        "roll": round(pose.roll_deg, 3),
                        "x": round(pose.x_mm, 2),
                        "y": round(pose.y_mm, 2),
                        "z": round(pose.z_mm, 2),
                        "valid": pose.tracking_valid,
                    },
                }
                print(json.dumps(rec), flush=True)
            else:
                now = time.monotonic()
                dt_win = now - t_last_print
                if dt_win >= 0.25:
                    fps = window_frames / dt_win
                    if pose is not None:
                        tag = "OK " if pose.tracking_valid else f"HLD({pose.occluded_frames})"
                        print(
                            f"FPS={fps:5.1f} | {tag:6s} | blobs={len(frame.blobs)} | "
                            f"Yaw={pose.yaw_deg:+6.2f}° Pitch={pose.pitch_deg:+6.2f}° Roll={pose.roll_deg:+6.2f}° | "
                            f"X={pose.x_mm:+6.1f} Y={pose.y_mm:+6.1f} Z={pose.z_mm:+6.1f} mm",
                            flush=True,
                        )
                    else:
                        print(
                            f"FPS={fps:5.1f} | NO_LOCK | blobs={len(frame.blobs)} "
                            f"{[(round(b.u, 1), round(b.v, 1)) for b in frame.blobs[:4]]}",
                            flush=True,
                        )
                    t_last_print = now
                    window_frames = 0

        elapsed = time.monotonic() - t_start
        if not args.json:
            print(
                f"Done. frames={total_frames} solved={solved_frames} "
                f"elapsed={elapsed:.2f}s avg_fps={total_frames / max(elapsed, 1e-6):.1f}"
            )
        return 0
    finally:
        driver.close(shutdown=True, idle_fpga=True)


if __name__ == "__main__":
    raise SystemExit(main())
