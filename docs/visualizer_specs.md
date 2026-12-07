# TrackIR 5 macOS Web Visualizer Specification (`docs/visualizer_specs.md`)

> **Implementation:** [`tools/visualizer_server.py`](../tools/visualizer_server.py)  
> **Runtime:** Zero third-party dependencies — Python 3 stdlib (`ThreadingHTTPServer` + Server-Sent Events) + native `arm64` `libtrackir5.dylib` via `ctypes` + self-contained offline HTML5 Canvas UI.  
> **Default URL:** `http://127.0.0.1:8765`

---

## 1. Architecture & Lifecycle

- **Backend thread (`TrackerBackend`):**
  - Connects to the physical TrackIR 5 (`0x131D:0x0158` / `0x0157`) through `TrackIR5Driver` (`src/track6dof/usb_driver.py` → `driver/build/libtrackir5.dylib`).
  - Streams 120 Hz Mode 5 IR blobs into `HeadTrackingPipeline` (`src/track6dof/pipeline.py`).
  - Automatically handles **USB unplug/replug & macOS sleep/wake reconnect** (re-uploading FPGA firmware if cold-booted).
  - Handles **TrackIR 5 empty-FOV packet suppression** (`rc == 0` when 0 pixels exceed threshold) by advancing the pipeline with `[]` using monotonic elapsed time so hold timers and side LEDs stay accurate.
  - Guarantees **clean IR & status LED shutdown** on `SIGINT`, `SIGTERM`, `Pause / LEDs Off`, or process exit (`D-006`).
- **Frontend transport:**
  - `GET /` — serves the offline HTML5/JS Canvas single-page app.
  - `GET /events` — Server-Sent Events (SSE) JSON state stream (~30–60 Hz UI refresh).
  - `POST /api/recenter` — captures current valid 3D clip pose as neutral `(0, 0, 0, 0, 0, 0)`.
  - `POST /api/power` — toggles live USB streaming vs. `Paused (IR LEDs OFF)` (hardware controls remain editable and auto-saved while paused).
  - `POST /api/config` — applies live hardware, tracking, and status LED settings and persists them to [`config/trackir5_model.json`](../config/trackir5_model.json).
  - `GET /api/profiles` & `POST /api/profiles` — lists, activates, deactivates (Raw 1:1), duplicates, saves/overwrites, updates per-axis scales, and deletes standalone profile files in [`config/profiles/`](../config/profiles/).

---

## 2. Visual Views

### 2.1 Top Status Bar & Global Actions
- **Connection badge:** `Streaming` (green), `Reconnecting…` (amber), `Paused (IR LEDs OFF)` (gray), or error (red).
- **Live telemetry badges:** Capture FPS (`Hz`), Smart Side-LED state, and USB device ID / serial / reconnect counter.
- **Global actions:**
  - **`Recenter (Space)`** — zeros all 6 axes (and immediately accepts live pose if tracking is currently visible).
  - **`Pause / LEDs Off`** / **`Resume Streaming`** — cleanly stops USB streaming and shuts off IR & side LEDs.

### 2.2 2D IR Sensor View (`640 × 480`)
- Renders every detected IR blob in native sensor space with circle size proportional to blob area and white subpixel centroid marker.
- Draws a green triangle connecting the 3 matched TrackClip reflectors labeled **`T`**, **`L`**, **`R`**; highlights extra stray reflections (glare) in **amber** (`G#`).
- Displays live per-blob coordinate/area pills and lock badge:
  - `6DoF LOCK` (green) — active live tracking
  - `LOCKING (Xs/Ys)` (cyan) — all 3 dots visible, confirming continuous lock before releasing hold
  - `HOLDING (Xs)` (amber) — tracking lost, holding last valid rotation & position
  - `NO LOCK` (gray) — waiting for initial 3-dot acquisition
- **`Mirror 2D Dots` checkbox:** Mirrors **only** the 2D dot preview (`640 - u`); does not alter tracking math (use `Flip X (Yaw / X)` / `Flip Y (Pitch / Y)` to invert tracking rotation/axes).

### 2.3 Live 6DoF Head Movement Preview (3rd-Person)
- Wireframe 3D head, AR visor band, TrackClip cap brim, and red gaze arrow showing real-time Yaw, Pitch, Roll, X, Y, Z.
- Displays live RMS pixel reprojection error (`reproj: X.XX px`) and 6 centered bipolar axis gauges (`Yaw`, `Pitch`, `Roll`, `X`, `Y`, `Z`).

### 2.4 First-Person 3D Calibration Room (Curve & Scaling Test)
Designed to test response curves, amplification scaling, and 3DoF vs. 6DoF feel in first person:
- **6 color-coded walls** (`Front`, `Left -90°`, `Right +90°`, `Rear 180°`, `Ceiling +90°`, `Floor -90°`) with spatial grids, 360° azimuth ticks every `15°`, and front pitch ladder (`-45°` to `+60°`).
- **Nearby 3D cockpit glare-shield & instrument panel** (`PFD`, `NAV`, `MFD` + canopy A-pillars at `82 cm`) providing clear X/Y/Z parallax when leaning in 6DoF mode.
- **Screen-center gaze reticle:**
  - **Red:** Live tracking active
  - **Amber:** Tracking lost — holding last valid position & rotation
  - **Cyan:** 3 dots re-acquired — confirming continuous lock (`Re-acquire Lock Delay`) before resuming
- **Top-left translucent HUD:** Live `Head (raw) → View (scaled)` angle comparison + effective multiplier ratio (`×`), `[6DoF]`/`[3DoF]` indicator, active profile name, Roll, and X/Y/Z position.
- **Top-right status banner (shown when holding/re-acquiring):**
  - Amber `⚠ NOT TRACKING — HOLDING POSE (Xs)`
  - Cyan `✓ TRACKING FOUND — CONFIRMING (Xs / Ys)` with live progress bar
- **Edge-to-Edge Fullscreen Mode:**
  - Trigger via **`Fullscreen (F)`** button, **`F`** key, or **double-clicking** the 3D canvas.
  - Hides the card header, borders, and padding so the 3D `<canvas>` fills **`100vw × 100vh`** dynamically at native Retina resolution (`devicePixelRatio`, capped at `2×`).
  - **Fullscreen shortcuts:** `Space` = Recenter, `[` / `]` = adjust FOV (`55°–100°`), `F` / `Esc` / double-click = Exit Fullscreen.

---

## 3. Tracking Stability, Hold & 3DoF Mode

Implemented in [`src/track6dof/tracker.py`](../src/track6dof/tracker.py) and [`src/track6dof/pipeline.py`](../src/track6dof/pipeline.py):

1. **Physical Human-Head Bounds & Neck-Pivot Disambiguation:**
   - Recentering shares the neutral cap pose `(R₀, t₀)` and neck-pivot offset with `HeadTracker6DoF`.
   - P3P candidate selection uses temporal continuity, neck-pivot kinematic consistency, and physical head-angle limits (`±95°` Yaw, `±72°` Pitch, `±65°` Roll relative to neutral) so mirror-ghost upside-down flips are rejected.
   - Frames with excessive reprojection error (`> 6.0 px`) are rejected as invalid tracking.
2. **Indefinite Hold + Re-acquire Lock Confirmation:**
   - When tracking is lost (fewer than 3 dots, empty FOV, or bad reprojection), the pipeline **holds the last valid position and rotation indefinitely** instead of snapping back to `(0, 0, 0)`.
   - After `> 0.5 s` of loss, stale frame-to-frame pose history is cleared so re-entry solves cleanly relative to the neutral cap orientation.
   - When 3-dot tracking returns, the pipeline **keeps holding** until continuous valid tracking is maintained for **`reacquire_confirm_sec`** (default **`3.0 s`**, configurable `0.0–10.0 s`). Any drop resets the confirmation timer to `0.0 s`.
   - Once confirmed, the One-Euro filter resets cleanly to the live pose and live tracking resumes.
3. **3DoF Only (Rotation Only) Mode:**
   - When **`3DoF Only (Rotation Only)`** is enabled (`rotation_only_3dof = true`), full 3D P3P still runs internally so Yaw/Pitch/Roll remain decoupled from head lean, while output `X`, `Y`, and `Z` translations are locked to `0.0 mm`.

---

## 4. Controls & Persistent Configuration

### 4.1 Hardware & Tracking Controls (`config/trackir5_model.json`)
All controls support live slider + exact numeric entry, work even while paused, and auto-save to `config/trackir5_model.json`:

| Control | Config Key | Range / Type | Default | Effect |
| --- | --- | --- | --- | --- |
| **IR Threshold** | `ir_threshold` | `0–255` | `150` | Hardware brightness cutoff (`0x15`) |
| **CMOS Exposure** | `cmos_exposure` | `0–479` | `479` | Sensor exposure via I2C `0x42` (`0x23`) |
| **IR LED Intensity** | `ir_led_intensity` | `0–15` | `10` | 4 front IR illumination LEDs (`reg 0x09`) |
| **Camera Mount Pitch (°)** | `camera_mount_pitch_deg` | `-45°..+45°` | `0.0°` | Compensates monitor-top camera tilt |
| **Re-acquire Lock Delay (s)** | `reacquire_confirm_sec` | `0.0–10.0 s` | `3.0 s` | Continuous lock time required before releasing hold |
| **One-Euro Smoothing** | `enable_smoothing` | bool | `true` | Velocity-adaptive jitter filter |
| **Flip X (Yaw / X)** | `flip_x` | bool | `false` | Inverts horizontal Yaw (and X in 6DoF) — applies to both 3DoF & 6DoF |
| **Flip Y (Pitch / Y)** | `flip_y` | bool | `false` | Inverts vertical Pitch (and Y in 6DoF) — applies to both 3DoF & 6DoF |
| **3DoF Only (Rotation Only)** | `rotation_only_3dof` | bool | `false` | Locks X/Y/Z output to `0.0 mm` |
| **Smart Side LEDs** | `status_leds.enabled` | bool | `true` | Automatic bezel LED feedback (see [`status_leds.md`](./status_leds.md)) |

- **`Reset Hardware Defaults`** restores factory defaults and persists them immediately.

### 4.2 Game & Display Response Profiles (`config/profiles/`)
Managed via `ProfileManager` (`src/track6dof/curves.py`, see `D-012`), with **one standalone JSON file per profile** inside [`config/profiles/`](../config/profiles/):
- **`config/profiles/<profile_name>.json`** — individual profile file (e.g. `xreal_xbx_1to1.json`, `desk_monitor.json`, `xplane12_desk.json`, or any custom game profile you create).
- **`config/profiles/_active.json`** — stores only the currently active profile ID (or `null` when deactivated).
- **Actions:**
  - **`Activate`** — enables the selected profile's curves (and restores its saved `hardware_settings` & `status_leds` snapshot if present, also updating `config/trackir5_model.json`), and updates `config/profiles/_active.json`.
  - **`Save / Overwrite Profile`** — snapshots **all** settings listed below into `config/profiles/<profile_name>.json`.
  - **`Deactivate (Raw 1:1)`** — bypasses all curves for raw unscaled tracking (sets `active_profile: null` in `_active.json`, keeping current hardware/LED settings).
  - **`+ New Game Profile`** — creates a new standalone file `config/profiles/<new_name>.json` duplicated from the selected profile and activates it.
  - **`Delete`** — deletes `config/profiles/<profile_name>.json`.
- **Per-axis Scale sliders (`0.0×–4.0×`):** Live-tune `Yaw`, `Pitch`, `Roll`, `X`, `Y`, `Z` multipliers with immediate persistence to `config/profiles/<profile_name>.json`.

#### Exact Settings Saved Inside Each Profile (`config/profiles/<profile_name>.json`)

| Category | Saved Fields | Restored on `Activate`? |
| --- | --- | --- |
| **Metadata** | `game`, `description` | Yes |
| **Per-Axis Response Curves** (`axes.yaw`, `pitch`, `roll`, `x`, `y`, `z`) | `scale`, `deadzone`, `points` (piecewise-linear curve), `invert`, `enabled`, `min_output`, `max_output` | Yes |
| **One-Euro Smoothing Tuning** (`smoothing`, optional) | `rot_min_cutoff_hz`, `rot_beta`, `rot_d_cutoff_hz`, `pos_min_cutoff_hz`, `pos_beta`, `pos_d_cutoff_hz` | Yes |
| **Hardware & Tracking Snapshot** (`hardware_settings`, saved via `Save / Overwrite Profile`) | `ir_threshold`, `cmos_exposure`, `ir_led_intensity`, `camera_mount_pitch_deg`, `enable_smoothing`, `flip_x`, `flip_y`, `reacquire_confirm_sec`, `rotation_only_3dof` | Yes (also applied live to hardware & synced to UI sliders) |
| **Side Status LEDs Snapshot** (`status_leds`, saved via `Save / Overwrite Profile`) | `enabled`, `brightness`, `partial_occlusion_style` | Yes (also applied live to hardware & synced to UI controls) |

#### Settings **Not** Saved in Profiles
- **Global live defaults** live in [`config/trackir5_model.json`](../config/trackir5_model.json) (`hardware_settings`, `status_leds`) and auto-save whenever you move a slider/checkbox even without overwriting a profile.
- **Session-only UI view preferences** (not written to disk): **`Mirror 2D Dots`** checkbox, **3D Calibration Room FOV slider**, **Fullscreen state**, and **Manual individual LED bit checkboxes**.

---

## 5. CLI Launch Options

```bash
python3 tools/visualizer_server.py [options]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8765` | HTTP server port |
| `--threshold` | *(config)* | Override `ir_threshold` (`0–255`) |
| `--exposure` | *(config)* | Override `cmos_exposure` (`0–479`) |
| `--ir-intensity` | *(config)* | Override `ir_led_intensity` (`0–15`) |
| `--camera-pitch` | *(config)* | Override `camera_mount_pitch_deg` |
| `--no-smooth` | *(config)* | Disable One-Euro smoothing for this session |
| `--status-leds` / `--no-status-leds` | *(config)* | Override Smart Side LEDs for this session |
| `-v` / `--verbose` | `false` | Print low-level C++ USB driver logs |
