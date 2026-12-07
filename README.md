# xbx-headtrack-visualizer

Live **3D Calibration Room**, **6DoF P3P solver**, **One-Euro smoothing**, and **per-game JSON response curve editor** for **XREAL `xbx a01+`** AR glasses and **TrackIR 5** on Apple Silicon macOS.

Built with pure **Python 3 stdlib** + Three.js Web UI, loading [`xbx-driver-macos`](https://github.com/jayrinaldime/xbx-driver-macos) and [`trackir5-driver-macos`](https://github.com/jayrinaldime/trackir5-driver-macos) via `ctypes`.

## Quick Start
```bash
git clone --recursive https://github.com/jayrinaldime/xbx-headtrack-visualizer.git
cd xbx-headtrack-visualizer
make drivers   # builds libtrackir5.dylib & libxreal_xbx.dylib
make run       # starts Web Visualizer at http://127.0.0.1:8765
```

## Run Unit Tests
```bash
make test
```

## Documentation
See [docs/visualizer_specs.md](./docs/visualizer_specs.md).

## License
[MIT](./LICENSE).
