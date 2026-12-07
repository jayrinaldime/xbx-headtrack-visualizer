#!/usr/bin/env python3
"""
TrackIR 5 macOS Live 2D IR Dot & 6DoF Web Visualizer (Story 2.6).

Zero third-party dependencies (Python 3 stdlib + native `libtrackir5.dylib` via ctypes
+ self-contained offline HTML5 Canvas UI).

Features:
  - Live 640x480 2D IR sensor view with TrackClip (T/L/R) triangle & glare highlights
  - Live 3D wireframe head/visor orientation & position preview + 6DoF axis gauges
  - Recenter button (Spacebar) and Pause / IR LEDs Off toggle
  - Live hardware sliders for Threshold, Exposure, IR LED Intensity, and Camera Pitch
  - Automatic USB unplug/replug & sleep/wake reconnect with status indicator
  - Guaranteed clean IR LED shutdown on Ctrl-C / SIGTERM
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from track6dof import (  # noqa: E402
    AXIS_NAMES,
    HardwareSettings,
    HeadTrackingPipeline,
    OneEuro6DoF,
    ProfileManager,
    StatusLedConfig,
    TrackIR5Config,
    TrackIR5Driver,
    XrealXbxDriver,
    compute_tracking_led_status,
    load_model_config,
    save_hardware_settings,
)
from track6dof.math3d import m_mul, rot_x, rot_y  # noqa: E402


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TrackIR 5 macOS — Live IR & 6DoF Visualizer</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --border: #233046;
    --text: #e6edf7;
    --muted: #8ea0b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 20px;
    border-bottom: 1px solid var(--border);
    background: #0f1520;
    gap: 12px;
    flex-wrap: wrap;
  }
  .title { font-weight: 700; font-size: 16px; letter-spacing: 0.2px; }
  .badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 11px; border-radius: 999px; font-size: 13px; font-weight: 600;
    background: #1b2435; border: 1px solid var(--border);
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .dot.warn { background: var(--warn); box-shadow: 0 0 8px var(--warn); }
  .dot.err { background: var(--err); }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    background: #1e293b; color: var(--text); border: 1px solid var(--border);
    padding: 7px 14px; border-radius: 8px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: background 0.15s, border-color 0.15s;
  }
  button:hover { background: #29384f; border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; }
  button.primary:hover { background: #0369a1; }
  button.danger { background: #7f1d1d; border-color: #ef4444; }
  button.danger:hover { background: #991b1b; }

  main {
    display: grid;
    grid-template-columns: minmax(340px, 1.15fr) minmax(340px, 1fr);
    gap: 16px;
    padding: 16px 20px;
    max-width: 1440px;
    margin: 0 auto;
  }
  @media (max-width: 960px) {
    main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 13px; font-weight: 700; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.6px;
  }
  canvas {
    width: 100%;
    border-radius: 8px;
    background: #06090f;
    border: 1px solid #1b2638;
    display: block;
  }
  .axes {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px 14px;
  }
  .axis {
    background: #0d131d;
    border: 1px solid #1d283a;
    border-radius: 8px;
    padding: 8px 10px;
  }
  .axis-top {
    display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 5px;
  }
  .axis-name { color: var(--muted); font-weight: 600; }
  .axis-val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; }
  .bar-track {
    position: relative; height: 6px; border-radius: 999px; background: #1e293b; overflow: hidden;
  }
  .bar-mid {
    position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: #475569;
  }
  .bar-fill {
    position: absolute; top: 0; bottom: 0; background: var(--accent); border-radius: 999px;
  }
  .controls {
    grid-column: 1 / -1;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px 18px;
  }
  .ctrl { display: flex; flex-direction: column; gap: 4px; font-size: 13px; }
  .ctrl-label { display: flex; justify-content: space-between; color: var(--muted); }
  .ctrl-label strong { color: var(--text); font-family: ui-monospace, Menlo, monospace; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .blob-list {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; color: var(--muted);
    display: flex; flex-wrap: wrap; gap: 8px; min-height: 20px;
  }
  .pill {
    padding: 2px 8px; border-radius: 6px; background: #0d131d; border: 1px solid #223047;
  }
  .pill.matched { border-color: #22c55e; color: #bbf7d0; }
  .pill.glare { border-color: #f59e0b; color: #fde68a; }
  label.toggle {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);
    text-transform: none; letter-spacing: 0; font-weight: 500; cursor: pointer;
  }
  #roomCanvas {
    width: 100%;
    height: auto;
    max-height: 560px;
  }
  /* Keep :fullscreen, :-webkit-full-screen, and JS-toggled .is-fullscreen in separate rules
     so an unrecognized pseudo-class never invalidates the selector list. */
  #roomCard:fullscreen {
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    max-height: none !important;
    margin: 0 !important;
    padding: 0 !important;
    gap: 0 !important;
    border: none !important;
    border-radius: 0 !important;
    background: #05080f !important;
    overflow: hidden !important;
  }
  #roomCard:-webkit-full-screen {
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    max-height: none !important;
    margin: 0 !important;
    padding: 0 !important;
    gap: 0 !important;
    border: none !important;
    border-radius: 0 !important;
    background: #05080f !important;
    overflow: hidden !important;
  }
  #roomCard.is-fullscreen {
    position: fixed !important;
    inset: 0 !important;
    z-index: 9999 !important;
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    max-height: none !important;
    margin: 0 !important;
    padding: 0 !important;
    gap: 0 !important;
    border: none !important;
    border-radius: 0 !important;
    background: #05080f !important;
    overflow: hidden !important;
  }
  #roomCard:fullscreen .card-head { display: none !important; }
  #roomCard:-webkit-full-screen .card-head { display: none !important; }
  #roomCard.is-fullscreen .card-head { display: none !important; }
  #roomCard:fullscreen #roomCanvas {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    max-height: none !important;
    border: none !important;
    border-radius: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: block !important;
  }
  #roomCard:-webkit-full-screen #roomCanvas {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    max-height: none !important;
    border: none !important;
    border-radius: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: block !important;
  }
  #roomCard.is-fullscreen #roomCanvas {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    max-width: none !important;
    max-height: none !important;
    border: none !important;
    border-radius: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    display: block !important;
  }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
    <span class="title" id="appTitle">Head Tracking macOS Visualizer</span>
    <select id="selSource" title="Switch tracking source live" style="background:#1b2435;color:var(--text);border:1px solid var(--border);border-radius:999px;padding:5px 12px;font-size:13px;font-weight:600;cursor:pointer;">
      <option value="trackir">Source: TrackIR 5 (6DoF IR)</option>
      <option value="xreal">Source: XREAL xbx (3DoF IMU)</option>
    </select>
    <span class="badge"><span id="statusDot" class="dot"></span><span id="statusText">Connecting…</span></span>
    <span class="badge" id="fpsBadge">0.0 Hz</span>
    <span class="badge" id="ledStatusBadge">LEDs: —</span>
    <span class="badge" id="devBadge">—</span>
  </div>
  <div class="actions">
    <button class="primary" id="recenterBtn" title="Shortcut: Spacebar">Recenter (Space)</button>
    <button id="powerBtn">Pause / LEDs Off</button>
  </div>
</header>

<main>
  <section class="card">
    <div class="card-head">
      <span id="sensorCardTitle">2D IR Sensor View (640 × 480)</span>
      <div style="display:flex;gap:12px;align-items:center;">
        <label class="toggle" id="mirrorXWrap" title="Mirrors only the 2D IR dot preview"><input type="checkbox" id="mirrorX" checked /> Mirror 2D Dots</label>
        <span id="lockBadge" style="color:var(--muted);">NO LOCK</span>
      </div>
    </div>
    <canvas id="irCanvas" width="640" height="480"></canvas>
    <div class="blob-list" id="blobList">Waiting for IR dots…</div>
  </section>

  <section class="card">
    <div class="card-head">
      <span>Live 6DoF Head Movement Preview</span>
      <span id="errBadge" style="font-family:ui-monospace,Menlo,monospace;">reproj: —</span>
    </div>
    <canvas id="headCanvas" width="560" height="340"></canvas>
    <div class="axes" id="axesGrid"></div>
  </section>

  <section class="card" id="roomCard" style="grid-column: 1 / -1;">
    <div class="card-head" style="flex-wrap:wrap;gap:10px;">
      <span>First-Person 3D Calibration Room (Curve &amp; Scaling Test)</span>
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
        <span id="curveCompareBadge" style="font-family:ui-monospace,Menlo,monospace;color:var(--accent);text-transform:none;font-size:12px;">Head → View: —</span>
        <label class="toggle">FOV:
          <input id="slRoomFov" type="range" min="55" max="100" step="1" value="75" style="width:90px;" />
          <span id="valRoomFov" style="font-family:ui-monospace,Menlo,monospace;color:var(--text);">75°</span>
        </label>
        <button type="button" id="btnRoomFullscreen" class="primary" style="padding:4px 11px;font-size:12px;">Fullscreen (F)</button>
      </div>
    </div>
    <canvas id="roomCanvas" width="1200" height="460"></canvas>
  </section>

  <section class="card controls">
    <div class="ctrl">
      <div class="ctrl-label">
        <span>IR Threshold (0–255)</span>
        <input id="numThreshold" type="number" min="0" max="255" step="1" value="150" style="width:64px;background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-family:ui-monospace,Menlo,monospace;text-align:right;" />
      </div>
      <input id="slThreshold" type="range" min="0" max="255" step="1" value="150" />
    </div>
    <div class="ctrl">
      <div class="ctrl-label">
        <span>CMOS Exposure (0–479)</span>
        <input id="numExposure" type="number" min="0" max="479" step="1" value="479" style="width:64px;background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-family:ui-monospace,Menlo,monospace;text-align:right;" />
      </div>
      <input id="slExposure" type="range" min="0" max="479" step="1" value="479" />
    </div>
    <div class="ctrl">
      <div class="ctrl-label">
        <span>IR LED Intensity (0–15)</span>
        <input id="numIR" type="number" min="0" max="15" step="1" value="10" style="width:64px;background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-family:ui-monospace,Menlo,monospace;text-align:right;" />
      </div>
      <input id="slIR" type="range" min="0" max="15" step="1" value="10" />
    </div>
    <div class="ctrl">
      <div class="ctrl-label">
        <span>Camera Mount Pitch (°)</span>
        <input id="numCamPitch" type="number" min="-45" max="45" step="0.5" value="0" style="width:64px;background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-family:ui-monospace,Menlo,monospace;text-align:right;" />
      </div>
      <input id="slCamPitch" type="range" min="-30" max="30" step="0.5" value="0" />
    </div>
    <div class="ctrl">
      <div class="ctrl-label">
        <span>Re-acquire Lock Delay (s)</span>
        <input id="numReacquire" type="number" min="0" max="10" step="0.5" value="3" style="width:64px;background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-family:ui-monospace,Menlo,monospace;text-align:right;" />
      </div>
      <input id="slReacquire" type="range" min="0" max="10" step="0.5" value="3" />
    </div>
    <div class="ctrl" style="justify-content:center;gap:8px;">
      <label class="toggle" style="font-size:13px;color:var(--text);font-weight:600;">
        <input type="checkbox" id="chkSmooth" checked /> One-Euro Smoothing
      </label>
      <label class="toggle" style="font-size:13px;color:var(--text);font-weight:600;" title="Inverts horizontal Yaw (and X in 6DoF) — applies to both 3DoF and 6DoF">
        <input type="checkbox" id="chkFlipX" /> Flip X (Yaw / X)
      </label>
      <label class="toggle" style="font-size:13px;color:var(--text);font-weight:600;" title="Inverts vertical Pitch (and Y in 6DoF) — applies to both 3DoF and 6DoF">
        <input type="checkbox" id="chkFlipY" /> Flip Y (Pitch / Y)
      </label>
      <label class="toggle" style="font-size:13px;color:var(--text);font-weight:600;" title="Ignore X/Y/Z head translation and output rotation (Yaw, Pitch, Roll) only">
        <input type="checkbox" id="chk3DoF" /> 3DoF Only (Rotation Only)
      </label>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <button type="button" id="btnResetHw" style="padding:4px 10px;font-size:12px;">Reset Hardware Defaults</button>
        <span id="savedHint" style="font-size:12px;color:var(--ok);">Auto-saved to config</span>
      </div>
    </div>
    <div class="ctrl" style="grid-column: 1 / -1; border-top: 1px solid var(--border); padding-top: 10px;">
      <div class="ctrl-label" style="align-items:center; flex-wrap:wrap; gap:8px;">
        <span>Side / Status LEDs (<code>reg 0x04</code>)</span>
        <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
          <label class="toggle" style="color:var(--text);font-weight:600;">
            <input type="checkbox" id="chkAutoLed" checked /> Smart Side LEDs (Enabled)
          </label>
          <span>2-Dot Style:</span>
          <select id="selPartialStyle" style="background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 6px;">
            <option value="red_yellow" selected>Missing=Red / OK=Yellow</option>
            <option value="off_green">Missing=Off / OK=Green</option>
          </select>
          <span>Brightness:</span>
          <select id="selLedBright" style="background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 6px;">
            <option value="0" selected>0 (Max)</option>
            <option value="1">1 (High)</option>
            <option value="2">2 (Med)</option>
            <option value="3">3 (Dim)</option>
          </select>
          <button type="button" id="btnLed22" style="padding:3px 9px;font-size:12px;">Both Green (0x22)</button>
          <button type="button" id="btnLedAll" style="padding:3px 9px;font-size:12px;">All Bits (0xFF)</button>
          <button type="button" id="btnLed33" style="padding:3px 9px;font-size:12px;">0x33</button>
          <button type="button" id="btnLedOff" style="padding:3px 9px;font-size:12px;">Off (0x00)</button>
        </div>
      </div>
      <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:6px; font-family:ui-monospace,Menlo,monospace; font-size:12px;">
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="32" /> 0x20 Left Green</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="2" /> 0x02 Right Green</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="1" /> 0x01 Both Red</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="16" /> 0x10 Both Red</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="4" /> 0x04</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="8" /> 0x08</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="64" /> 0x40</label>
        <label class="toggle"><input type="checkbox" class="ledBit" data-bit="128" /> 0x80</label>
        <span id="valLedMask" style="color:var(--accent);font-weight:700;">mask=auto</span>
      </div>
    </div>
    <div class="ctrl" style="grid-column: 1 / -1; border-top: 1px solid var(--border); padding-top: 10px;">
      <div class="ctrl-label" style="align-items:center; flex-wrap:wrap; gap:8px;">
        <span>Game &amp; Display Response Profiles (<code>config/profiles/*.json</code>)</span>
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <select id="selProfile" style="background:#1e293b;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 8px;min-width:190px;"></select>
          <button type="button" id="btnProfActivate" class="primary" style="padding:4px 10px;font-size:12px;">Activate</button>
          <button type="button" id="btnProfSave" style="padding:4px 10px;font-size:12px;border-color:#22c55e;color:#bbf7d0;">Save / Overwrite Profile</button>
          <button type="button" id="btnProfDeactivate" style="padding:4px 10px;font-size:12px;">Deactivate (Raw 1:1)</button>
          <button type="button" id="btnProfNew" style="padding:4px 10px;font-size:12px;">+ New Game Profile</button>
          <button type="button" id="btnProfDel" style="padding:4px 10px;font-size:12px;">Delete</button>
          <span id="profBadge" style="color:var(--ok);font-weight:700;font-family:ui-monospace,Menlo,monospace;">active: —</span>
        </div>
      </div>
      <div id="profDesc" style="font-size:12px;color:var(--muted);margin-top:4px;"></div>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:8px 14px; margin-top:8px;">
        <div class="ctrl"><div class="ctrl-label"><span>Yaw Scale</span><strong id="scVal_yaw">1.0×</strong></div><input class="profScale" data-axis="yaw" type="range" min="0" max="4" step="0.1" value="1" /></div>
        <div class="ctrl"><div class="ctrl-label"><span>Pitch Scale</span><strong id="scVal_pitch">1.0×</strong></div><input class="profScale" data-axis="pitch" type="range" min="0" max="4" step="0.1" value="1" /></div>
        <div class="ctrl"><div class="ctrl-label"><span>Roll Scale</span><strong id="scVal_roll">1.0×</strong></div><input class="profScale" data-axis="roll" type="range" min="0" max="4" step="0.1" value="1" /></div>
        <div class="ctrl"><div class="ctrl-label"><span>X Scale</span><strong id="scVal_x">1.0×</strong></div><input class="profScale" data-axis="x" type="range" min="0" max="4" step="0.1" value="1" /></div>
        <div class="ctrl"><div class="ctrl-label"><span>Y Scale</span><strong id="scVal_y">1.0×</strong></div><input class="profScale" data-axis="y" type="range" min="0" max="4" step="0.1" value="1" /></div>
        <div class="ctrl"><div class="ctrl-label"><span>Z Scale</span><strong id="scVal_z">1.0×</strong></div><input class="profScale" data-axis="z" type="range" min="0" max="4" step="0.1" value="1" /></div>
      </div>
    </div>
  </section>
</main>

<script>
const AXES = [
  { key: 'yaw',   label: 'Yaw (+Right)',   unit: '°',  max: 60 },
  { key: 'x',     label: 'X (+Right)',     unit: 'mm', max: 200 },
  { key: 'pitch', label: 'Pitch (+Up)',    unit: '°',  max: 45 },
  { key: 'y',     label: 'Y (+Up)',        unit: 'mm', max: 150 },
  { key: 'roll',  label: 'Roll (+Right)',  unit: '°',  max: 45 },
  { key: 'z',     label: 'Z (+Back)',      unit: 'mm', max: 250 },
];

const axesGrid = document.getElementById('axesGrid');
AXES.forEach(a => {
  const el = document.createElement('div');
  el.className = 'axis';
  el.innerHTML = `
    <div class="axis-top">
      <span class="axis-name">${a.label}</span>
      <span class="axis-val" id="ax_${a.key}">0.0</span>
    </div>
    <div class="bar-track">
      <div class="bar-mid"></div>
      <div class="bar-fill" id="bar_${a.key}" style="left:50%;width:0%;"></div>
    </div>`;
  axesGrid.appendChild(el);
});

const irCtx = document.getElementById('irCanvas').getContext('2d');
const headCtx = document.getElementById('headCanvas').getContext('2d');
const roomCanvas = document.getElementById('roomCanvas');
const roomCtx = roomCanvas.getContext('2d');
const mirrorXEl = document.getElementById('mirrorX');
let latestState = null;
let uiSyncedFromServer = false;

function drawIR(st) {
  const ctx = irCtx;
  const W = 640, H = 480;
  ctx.fillStyle = '#05080e';
  ctx.fillRect(0, 0, W, H);

  // Subtle grid
  ctx.strokeStyle = '#141e2e';
  ctx.lineWidth = 1;
  for (let x = 80; x < W; x += 80) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 80; y < H; y += 80) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  if (st.source === 'xreal') {
    const imu = st.imu || null;
    const pose = st.pose || null;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.font = '700 18px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('XREAL xbx a01+ — Native macOS 3DoF IMU', 28, 28);

    ctx.font = '600 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    if (!imu) {
      ctx.fillStyle = '#94a3b8';
      ctx.fillText('Waiting for XREAL xbx USB HID stream (VID 0x3318)…', 28, 72);
      document.getElementById('blobList').innerHTML =
        '<span style="color:var(--muted)">Waiting for XREAL xbx IMU packets…</span>';
      return;
    }

    const lines = [
      `IMU Sample Rate : ${(st.fps || 0).toFixed(1)} Hz  (total ${imu.samples} samples)`,
      `MCU Heartbeats  : ${imu.heartbeats}  (100 ms interval · Firmware ${st.device ? (st.device.firmware || '—') : '—'})`,
      `Gyro Bias Lock  : ${imu.bias_locked ? 'LOCKED' : 'CALIBRATING (hold still ~1.5s)'}`,
      `Bias (deg/s)    : X=${imu.bias[0] >= 0 ? '+' : ''}${imu.bias[0].toFixed(3)}  Y=${imu.bias[1] >= 0 ? '+' : ''}${imu.bias[1].toFixed(3)}  Z=${imu.bias[2] >= 0 ? '+' : ''}${imu.bias[2].toFixed(3)}`,
      `Gyro (deg/s)    : X=${imu.gyro[0] >= 0 ? '+' : ''}${imu.gyro[0].toFixed(2)}  Y=${imu.gyro[1] >= 0 ? '+' : ''}${imu.gyro[1].toFixed(2)}  Z=${imu.gyro[2] >= 0 ? '+' : ''}${imu.gyro[2].toFixed(2)}`,
      `Gravity (pilot) : X=${imu.acc[0] >= 0 ? '+' : ''}${imu.acc[0].toFixed(3)}  Y=${imu.acc[1] >= 0 ? '+' : ''}${imu.acc[1].toFixed(3)}  Z=${imu.acc[2] >= 0 ? '+' : ''}${imu.acc[2].toFixed(3)} g`,
      `Quaternion      : w=${imu.quat[0].toFixed(3)} x=${imu.quat[1].toFixed(3)} y=${imu.quat[2].toFixed(3)} z=${imu.quat[3].toFixed(3)}`,
      `Raw Temp        : ${imu.temp}   |   Glasses Menu Clicks (Recenter): ${imu.menu_clicks}`,
    ];
    lines.forEach((ln, i) => {
      ctx.fillStyle = i === 2 ? (imu.bias_locked ? '#22c55e' : '#f59e0b') : '#cbd5e1';
      ctx.fillText(ln, 28, 70 + i * 28);
    });

    // Artificial horizon / gravity indicator circle on bottom right
    const cx = 520, cy = 370, r = 74;
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.clip();
    const rollRad = (pose ? pose.roll : 0) * Math.PI / 180;
    const pitchPx = Math.max(-r, Math.min(r, (pose ? pose.pitch : 0) * 1.4));
    ctx.translate(cx, cy);
    ctx.rotate(-rollRad);
    ctx.fillStyle = 'rgba(14, 116, 144, 0.35)';
    ctx.fillRect(-r * 2, -r * 2 + pitchPx, r * 4, r * 2);
    ctx.fillStyle = 'rgba(120, 53, 15, 0.35)';
    ctx.fillRect(-r * 2, pitchPx, r * 4, r * 2);
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(-r * 2, pitchPx); ctx.lineTo(r * 2, pitchPx); ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx - 14, cy); ctx.lineTo(cx + 14, cy); ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 12px ui-monospace, Menlo, monospace';
    ctx.fillText('Tip: Press Spacebar or click the X button on the glasses to Recenter.', 28, 438);

    document.getElementById('blobList').innerHTML =
      `<span class="pill matched">IMU: ${(st.fps || 0).toFixed(0)} Hz</span>` +
      `<span class="pill ${imu.bias_locked ? 'matched' : 'glare'}">Bias: ${imu.bias_locked ? 'Locked' : 'Settling'}</span>` +
      `<span class="pill">Mode: 3DoF (X/Y/Z = 0)</span>`;
    return;
  }

  // Center crosshair
  ctx.strokeStyle = '#253752';
  ctx.beginPath(); ctx.moveTo(W/2, 0); ctx.lineTo(W/2, H); ctx.moveTo(0, H/2); ctx.lineTo(W, H/2); ctx.stroke();

  const mirror = mirrorXEl.checked;
  const mapX = u => mirror ? (W - u) : u;
  const blobs = st.blobs || [];
  const assigned = st.assigned || [];

  // Draw triangle between matched T/L/R blobs
  if (assigned.length === 3) {
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.75)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(mapX(assigned[0].u), assigned[0].v);
    ctx.lineTo(mapX(assigned[1].u), assigned[1].v);
    ctx.lineTo(mapX(assigned[2].u), assigned[2].v);
    ctx.closePath();
    ctx.stroke();
  }

  const labels = ['T', 'L', 'R'];
  const isAssigned = (b) => assigned.findIndex(a => Math.abs(a.u - b.u) < 0.05 && Math.abs(a.v - b.v) < 0.05);

  blobs.forEach((b, idx) => {
    const x = mapX(b.u), y = b.v;
    const r = Math.max(4, Math.min(28, Math.sqrt(Math.max(b.area, 1)) * 0.55));
    const roleIdx = isAssigned(b);
    const matched = roleIdx >= 0;

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = matched ? 'rgba(34, 197, 94, 0.32)' : 'rgba(245, 158, 11, 0.35)';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = matched ? '#22c55e' : '#f59e0b';
    ctx.stroke();

    // Centroid dot
    ctx.beginPath();
    ctx.arc(x, y, 2.5, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    // Label
    ctx.font = 'bold 13px ui-monospace, Menlo, monospace';
    ctx.fillStyle = matched ? '#86efac' : '#fde68a';
    const tag = matched ? labels[roleIdx] : `G${idx}`;
    ctx.fillText(`${tag} (${b.u.toFixed(0)},${b.v.toFixed(0)})`, x + r + 5, y + 4);
  });

  // Update blob pills
  const listEl = document.getElementById('blobList');
  if (blobs.length === 0) {
    listEl.innerHTML = '<span style="color:var(--muted)">0 IR blobs in view (point TrackClip at camera)</span>';
  } else {
    listEl.innerHTML = blobs.map((b, i) => {
      const roleIdx = isAssigned(b);
      const cls = roleIdx >= 0 ? 'pill matched' : 'pill glare';
      const tag = roleIdx >= 0 ? labels[roleIdx] : `Glare#${i}`;
      return `<span class="${cls}">${tag}: (${b.u.toFixed(1)}, ${b.v.toFixed(1)}) area=${Math.round(b.area)}</span>`;
    }).join('');
  }
}

function draw3DHead(pose) {
  const ctx = headCtx;
  const W = 560, H = 340;
  ctx.fillStyle = '#05080e';
  ctx.fillRect(0, 0, W, H);

  // Neutral reference grid box
  const yaw   = (pose ? pose.yaw : 0) * Math.PI / 180;
  const pitch = (pose ? pose.pitch : 0) * Math.PI / 180;
  const roll  = (pose ? pose.roll : 0) * Math.PI / 180;
  const tx = (pose ? pose.x : 0) * 0.45;
  const ty = (pose ? pose.y : 0) * 0.45;
  const tz = (pose ? pose.z : 0) * 0.45;

  // R = Ry(-yaw) * Rx(+pitch) * Rz(-roll) in Pilot frame (+X right, +Y up, +Z aft/toward viewer)
  function rotPoint([x, y, z]) {
    // Rz(-roll)
    let cr = Math.cos(-roll), sr = Math.sin(-roll);
    let x1 = cr*x - sr*y, y1 = sr*x + cr*y, z1 = z;
    // Rx(+pitch)
    let cp = Math.cos(pitch), sp = Math.sin(pitch);
    let x2 = x1, y2 = cp*y1 - sp*z1, z2 = sp*y1 + cp*z1;
    // Ry(-yaw)
    let cy = Math.cos(-yaw), sy = Math.sin(-yaw);
    let x3 = cy*x2 + sy*z2, y3 = y2, z3 = -sy*x2 + cy*z2;
    return [x3 + tx, y3 + ty, z3 + tz];
  }

  // Camera sits in front of pilot looking toward +Z (so pilot looking right = +X goes right on screen)
  function proj([x, y, z]) {
    const d = 520;
    const scale = d / (d + z + 180);
    return [W/2 + x * scale, H/2 - y * scale, scale];
  }

  // Draw subtle horizon reference crosshair
  ctx.strokeStyle = '#172235';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(W/2, 20); ctx.lineTo(W/2, H-20); ctx.moveTo(40, H/2); ctx.lineTo(W-40, H/2); ctx.stroke();

  // Head box vertices (width=110, height=130, depth=120; front face at z = -60 toward monitor)
  const hx = 55, hy = 65, hz = 60;
  const verts = [
    [-hx,-hy,-hz], [ hx,-hy,-hz], [ hx, hy,-hz], [-hx, hy,-hz], // front (0..3)
    [-hx,-hy, hz], [ hx,-hy, hz], [ hx, hy, hz], [-hx, hy, hz], // back  (4..7)
    // Cap brim sticking forward (z = -60 -> -115) at top
    [-48, hy-10, -hz], [48, hy-10, -hz], [38, hy+2, -115], [-38, hy+2, -115], // 8..11
    // Nose / gaze pointer
    [0, 0, -hz], [0, 0, -145], // 12..13
  ].map(v => proj(rotPoint(v)));

  const edges = [
    [0,1],[1,2],[2,3],[3,0], // front face
    [4,5],[5,6],[6,7],[7,4], // back face
    [0,4],[1,5],[2,6],[3,7], // sides
  ];

  // Back/side wireframe
  ctx.strokeStyle = pose && pose.valid ? '#38bdf8' : '#475569';
  ctx.lineWidth = 2;
  edges.forEach(([a, b], i) => {
    ctx.strokeStyle = i < 4 ? (pose && pose.valid ? '#38bdf8' : '#64748b') : '#1e3a5f';
    ctx.beginPath();
    ctx.moveTo(verts[a][0], verts[a][1]);
    ctx.lineTo(verts[b][0], verts[b][1]);
    ctx.stroke();
  });

  // Visor / glasses band across front face
  const visor = [
    [-46,  18, -hz-1], [46,  18, -hz-1],
    [ 46, -12, -hz-1], [-46, -12, -hz-1],
  ].map(v => proj(rotPoint(v)));
  ctx.fillStyle = pose && pose.valid ? 'rgba(56, 189, 248, 0.25)' : 'rgba(100, 116, 139, 0.2)';
  ctx.strokeStyle = pose && pose.valid ? '#7dd3fc' : '#64748b';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(visor[0][0], visor[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(visor[i][0], visor[i][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Cap brim (TrackClip)
  ctx.fillStyle = 'rgba(34, 197, 94, 0.22)';
  ctx.strokeStyle = '#22c55e';
  ctx.beginPath();
  ctx.moveTo(verts[8][0], verts[8][1]);
  ctx.lineTo(verts[9][0], verts[9][1]);
  ctx.lineTo(verts[10][0], verts[10][1]);
  ctx.lineTo(verts[11][0], verts[11][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Gaze vector arrow
  ctx.strokeStyle = '#f43f5e';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(verts[12][0], verts[12][1]);
  ctx.lineTo(verts[13][0], verts[13][1]);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(verts[13][0], verts[13][1], 4, 0, Math.PI * 2);
  ctx.fillStyle = '#f43f5e';
  ctx.fill();
}

function isRoomFullscreen() {
  const card = document.getElementById('roomCard');
  const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
  return fsEl === card || fsEl === roomCanvas || card.classList.contains('is-fullscreen');
}

function draw3DRoom(pose, st) {
  // Resize dynamically to fill 100% of the screen cleanly in fullscreen (Chrome & Safari)
  const isFs = isRoomFullscreen();
  const dpr = isFs ? Math.min(window.devicePixelRatio || 1, 2) : 1;
  const W = isFs ? Math.max(320, window.innerWidth) : 1200;
  const H = isFs ? Math.max(240, window.innerHeight) : 460;
  const bufW = Math.round(W * dpr);
  const bufH = Math.round(H * dpr);
  if (roomCanvas.width !== bufW || roomCanvas.height !== bufH) {
    roomCanvas.width = bufW;
    roomCanvas.height = bufH;
  }

  const ctx = roomCtx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#05080f';
  ctx.fillRect(0, 0, W, H);

  const fovDeg = Number(document.getElementById('slRoomFov').value) || 75;
  const focal = (W * 0.5) / Math.tan((fovDeg * Math.PI / 180) * 0.5);
  const NEAR = 0.06;

  // Pilot/Cockpit world frame: +X Right, +Y Up, -Z Forward (North/0 deg), +Z Aft (Rear/180 deg)
  const yaw   = (pose ? pose.yaw : 0) * Math.PI / 180;
  const pitch = (pose ? pose.pitch : 0) * Math.PI / 180;
  const roll  = (pose ? pose.roll : 0) * Math.PI / 180;
  // Convert mm -> meters (exaggerated gently 1.5x so X/Y/Z parallax over glare-shield is easy to feel)
  const px = (pose ? pose.x : 0) * 0.0015;
  const py = (pose ? pose.y : 0) * 0.0015;
  const pz = (pose ? pose.z : 0) * 0.0015;

  const cy = Math.cos(yaw),   sy = Math.sin(yaw);
  const cp = Math.cos(-pitch), sp = Math.sin(-pitch);
  const cr = Math.cos(roll),  sr = Math.sin(roll);

  // Transform world point -> camera space: c = Rz(+roll) * Rx(-pitch) * Ry(+yaw) * (W - p)
  // Camera looks along -Z_cam, so forward depth = -cz.
  function worldToCam(wx, wy, wz) {
    const dx = wx - px, dy = wy - py, dz = wz - pz;
    // Ry(+yaw)
    const x1 =  cy * dx + sy * dz;
    const y1 =  dy;
    const z1 = -sy * dx + cy * dz;
    // Rx(-pitch)
    const x2 = x1;
    const y2 = cp * y1 - sp * z1;
    const z2 = sp * y1 + cp * z1;
    // Rz(+roll)
    const cx = cr * x2 - sr * y2;
    const cy2 = sr * x2 + cr * y2;
    const cz = z2;
    return [cx, cy2, -cz]; // [right, up, depth_forward]
  }

  function projCam(c) {
    return [W * 0.5 + (c[0] / c[2]) * focal, H * 0.5 - (c[1] / c[2]) * focal];
  }

  // Sutherland-Hodgman clip against near plane depth >= NEAR
  function clipPolyNear(pts) {
    const out = [];
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      const aIn = a[2] >= NEAR, bIn = b[2] >= NEAR;
      if (aIn && bIn) {
        out.push(b);
      } else if (aIn && !bIn) {
        const t = (NEAR - a[2]) / (b[2] - a[2]);
        out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), NEAR]);
      } else if (!aIn && bIn) {
        const t = (NEAR - a[2]) / (b[2] - a[2]);
        out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), NEAR]);
        out.push(b);
      }
    }
    return out;
  }

  function drawQuad3D(worldPts, fill, stroke, lineW = 1.5) {
    const camPts = worldPts.map(p => worldToCam(p[0], p[1], p[2]));
    const clipped = clipPolyNear(camPts);
    if (clipped.length < 3) return;
    ctx.beginPath();
    const p0 = projCam(clipped[0]);
    ctx.moveTo(p0[0], p0[1]);
    for (let i = 1; i < clipped.length; i++) {
      const pi = projCam(clipped[i]);
      ctx.lineTo(pi[0], pi[1]);
    }
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineW; ctx.stroke(); }
  }

  function drawLine3D(a, b, stroke, lineW = 1.2) {
    let ca = worldToCam(a[0], a[1], a[2]);
    let cb = worldToCam(b[0], b[1], b[2]);
    if (ca[2] < NEAR && cb[2] < NEAR) return;
    if (ca[2] < NEAR) {
      const t = (NEAR - ca[2]) / (cb[2] - ca[2]);
      ca = [ca[0] + t * (cb[0] - ca[0]), ca[1] + t * (cb[1] - ca[1]), NEAR];
    } else if (cb[2] < NEAR) {
      const t = (NEAR - cb[2]) / (ca[2] - cb[2]);
      cb = [cb[0] + t * (ca[0] - cb[0]), cb[1] + t * (ca[1] - cb[1]), NEAR];
    }
    const pa = projCam(ca), pb = projCam(cb);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineW;
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
  }

  function drawLabel3D(wx, wy, wz, text, color, sizePx = 18, align = 'center') {
    const c = worldToCam(wx, wy, wz);
    if (c[2] < NEAR + 0.05) return;
    const [sx, sy] = projCam(c);
    if (sx < -200 || sx > W + 200 || sy < -100 || sy > H + 100) return;
    const scaled = Math.max(10, Math.min(44, sizePx * (2.2 / c[2])));
    ctx.font = `700 ${scaled.toFixed(0)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillText(text, sx, sy);
  }

  // --- 1. Six Color-Coded Room Walls (R = 2.6 m cube) ---
  const R = 2.6;
  // Floor (y = -R), Ceiling (y = +R), Front (z = -R), Rear (z = +R), Left (x = -R), Right (x = +R)
  drawQuad3D([[-R,-R,-R],[ R,-R,-R],[ R,-R, R],[-R,-R, R]], '#0b1019', null); // Floor
  drawQuad3D([[-R, R,-R],[ R, R,-R],[ R, R, R],[-R, R, R]], '#0b1526', null); // Ceiling
  drawQuad3D([[-R,-R,-R],[ R,-R,-R],[ R, R,-R],[-R, R,-R]], '#0b1a2e', null); // Front (0 deg)
  drawQuad3D([[-R,-R, R],[ R,-R, R],[ R, R, R],[-R, R, R]], '#1a1026', null); // Rear (180 deg)
  drawQuad3D([[-R,-R,-R],[-R,-R, R],[-R, R, R],[-R, R,-R]], '#1e160c', null); // Left (-90 deg)
  drawQuad3D([[ R,-R,-R],[ R,-R, R],[ R, R, R],[ R, R,-R]], '#0a1e1c', null); // Right (+90 deg)

  // --- 2. Room Grid Lines (every 0.65 m) ---
  const step = R / 4;
  for (let i = -4; i <= 4; i++) {
    const v = i * step;
    const isCenter = (i === 0);
    // Front wall grid (z = -R)
    drawLine3D([v, -R, -R], [v, R, -R], isCenter ? '#38bdf8' : '#18304d', isCenter ? 2 : 1);
    drawLine3D([-R, v, -R], [R, v, -R], isCenter ? '#22c55e' : '#18304d', isCenter ? 2.5 : 1);
    // Rear wall grid (z = +R)
    drawLine3D([v, -R, R], [v, R, R], isCenter ? '#c084fc' : '#2d1c42', isCenter ? 2 : 1);
    drawLine3D([-R, v, R], [R, v, R], isCenter ? '#c084fc' : '#2d1c42', isCenter ? 2 : 1);
    // Left wall grid (x = -R)
    drawLine3D([-R, -R, v], [-R, R, v], isCenter ? '#f59e0b' : '#3a2b16', isCenter ? 2 : 1);
    drawLine3D([-R, v, -R], [-R, v, R], isCenter ? '#f59e0b' : '#3a2b16', isCenter ? 2 : 1);
    // Right wall grid (x = +R)
    drawLine3D([R, -R, v], [R, R, v], isCenter ? '#2dd4bf' : '#133834', isCenter ? 2 : 1);
    drawLine3D([R, v, -R], [R, v, R], isCenter ? '#2dd4bf' : '#133834', isCenter ? 2 : 1);
    // Floor & ceiling grid
    drawLine3D([v, -R, -R], [v, -R, R], '#162033', 1);
    drawLine3D([-R, -R, v], [R, -R, v], '#162033', 1);
    drawLine3D([v,  R, -R], [v,  R, R], '#192944', 1);
    drawLine3D([-R, R, v],  [R,  R, v], '#192944', 1);
  }

  // --- 3. 360-deg Azimuth Ring & Pitch Ladder (at radius 2.52 m so it's crystal clear) ---
  const rad = 2.52;
  for (let deg = -165; deg <= 180; deg += 15) {
    const a = deg * Math.PI / 180;
    const x = Math.sin(a) * rad, z = -Math.cos(a) * rad;
    const major = (deg % 30 === 0);
    drawLine3D([x, major ? -0.14 : -0.07, z], [x, major ? 0.14 : 0.07, z],
               deg === 0 ? '#22c55e' : (major ? '#94a3b8' : '#475569'), major ? 2 : 1);
    if (major) {
      const txt = deg === 0 ? '0° FRONT' : (deg === 90 ? '+90° RIGHT' : (deg === -90 ? '-90° LEFT' : (deg === 180 ? '180° REAR' : `${deg > 0 ? '+' : ''}${deg}°`)));
      const col = deg === 0 ? '#4ade80' : (deg === 90 ? '#5eead4' : (deg === -90 ? '#fcd34d' : (deg === 180 ? '#d8b4fe' : '#cbd5e1')));
      drawLabel3D(x, 0.30, z, txt, col, deg % 90 === 0 ? 22 : 14);
    }
  }

  // Front Pitch Ladder (+60 down to -45 every 15 deg)
  for (let pdeg of [-45, -30, -15, 15, 30, 45, 60]) {
    const a = pdeg * Math.PI / 180;
    const y = Math.sin(a) * rad, z = -Math.cos(a) * rad;
    const hw = (pdeg % 30 === 0) ? 0.42 : 0.22;
    const col = pdeg > 0 ? '#38bdf8' : '#fb923c';
    drawLine3D([-hw, y, z], [-0.08, y, z], col, 2);
    drawLine3D([ 0.08, y, z], [ hw, y, z], col, 2);
    drawLabel3D(hw + 0.22, y, z, `${pdeg > 0 ? '+' : ''}${pdeg}°`, col, 13, 'left');
    drawLabel3D(-hw - 0.22, y, z, `${pdeg > 0 ? '+' : ''}${pdeg}°`, col, 13, 'right');
  }

  // Wall Big Signposts (Ceiling / Floor / Corners)
  drawLabel3D(0,  R - 0.05, 0, '+90° UP (CEILING)', '#7dd3fc', 22);
  drawLabel3D(0, -R + 0.05, 0, '-90° DOWN (FLOOR)', '#64748b', 20);
  drawLabel3D(0,  0.85, -R + 0.05, 'FRONT WALL', 'rgba(56,189,248,0.45)', 24);
  drawLabel3D(R - 0.05,  0.85, 0, 'RIGHT WALL (+90°)', 'rgba(45,212,191,0.55)', 24);
  drawLabel3D(-R + 0.05, 0.85, 0, 'LEFT WALL (-90°)',  'rgba(245,158,11,0.55)', 24);
  drawLabel3D(0,  0.85,  R - 0.05, 'REAR WALL (180°)', 'rgba(192,132,252,0.55)', 24);

  // --- 4. Nearby 3D Cockpit Glare-Shield & Instrument Panel (gives strong X/Y/Z 6DoF parallax!) ---
  const dz = -0.82; // 82 cm in front of pilot
  // Main cockpit dash face
  drawQuad3D([[-0.65, -0.70, dz], [0.65, -0.70, dz], [0.58, -0.26, dz], [-0.58, -0.26, dz]],
             'rgba(15, 23, 42, 0.92)', '#475569', 2);
  // Glare-shield top lip
  drawQuad3D([[-0.58, -0.26, dz], [0.58, -0.26, dz], [0.50, -0.26, dz - 0.26], [-0.50, -0.26, dz - 0.26]],
             'rgba(30, 41, 59, 0.92)', '#64748b', 1.5);
  // Canopy side pillars (left & right front A-pillars!)
  drawLine3D([-0.58, -0.26, dz], [-0.46, 0.55, dz + 0.15], '#475569', 5);
  drawLine3D([ 0.58, -0.26, dz], [ 0.46, 0.55, dz + 0.15], '#475569', 5);
  drawLine3D([-0.46,  0.55, dz + 0.15], [0.46, 0.55, dz + 0.15], '#334155', 4);
  // Three cockpit instrument displays on the dash (lean in Z to read!)
  drawQuad3D([[-0.46, -0.58, dz + 0.01], [-0.14, -0.58, dz + 0.01], [-0.14, -0.34, dz + 0.01], [-0.46, -0.34, dz + 0.01]],
             'rgba(14, 116, 144, 0.35)', '#38bdf8', 1.5);
  drawQuad3D([[-0.11, -0.58, dz + 0.01], [ 0.11, -0.58, dz + 0.01], [ 0.11, -0.34, dz + 0.01], [-0.11, -0.34, dz + 0.01]],
             'rgba(22, 163, 74, 0.25)', '#22c55e', 1.5);
  drawQuad3D([[ 0.14, -0.58, dz + 0.01], [ 0.46, -0.58, dz + 0.01], [ 0.46, -0.34, dz + 0.01], [ 0.14, -0.34, dz + 0.01]],
             'rgba(14, 116, 144, 0.35)', '#38bdf8', 1.5);
  drawLabel3D(-0.30, -0.46, dz + 0.02, 'PFD', '#7dd3fc', 11);
  drawLabel3D( 0.00, -0.46, dz + 0.02, 'NAV', '#86efac', 11);
  drawLabel3D( 0.30, -0.46, dz + 0.02, 'MFD', '#7dd3fc', 11);

  // --- 5. Fixed Screen-Center Pilot Gaze Reticle + Live Scaling HUD ---
  const isReacq = !!(pose && pose.reacquiring);
  const isHolding = !!(pose && !pose.valid && !isReacq);
  const isLost = !pose;
  ctx.strokeStyle = isReacq
    ? 'rgba(56, 189, 248, 0.95)'
    : (isHolding ? 'rgba(245, 158, 11, 0.95)' : (isLost ? 'rgba(148, 163, 184, 0.65)' : 'rgba(244, 63, 94, 0.85)'));
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(W * 0.5, H * 0.5, 10, 0, Math.PI * 2);
  ctx.moveTo(W * 0.5 - 18, H * 0.5); ctx.lineTo(W * 0.5 - 6, H * 0.5);
  ctx.moveTo(W * 0.5 + 6,  H * 0.5); ctx.lineTo(W * 0.5 + 18, H * 0.5);
  ctx.moveTo(W * 0.5, H * 0.5 - 18); ctx.lineTo(W * 0.5, H * 0.5 - 6);
  ctx.moveTo(W * 0.5, H * 0.5 + 6);  ctx.lineTo(W * 0.5, H * 0.5 + 18);
  ctx.stroke();

  // Prominent hold / re-acquire confirmation banner inside 3D view
  if (isReacq) {
    const cur = Math.max(0, Number(pose.reacquire_sec ?? 0));
    const tgt = Math.max(0.1, Number(pose.reacquire_target ?? 3.0));
    const frac = Math.min(1, cur / tgt);
    const msg = `✓ TRACKING FOUND — CONFIRMING (${cur.toFixed(1)}s / ${tgt.toFixed(1)}s)`;
    const bw = Math.min(W - 24, 430);
    const bx = Math.max(10, W - bw - 10);
    ctx.fillStyle = 'rgba(12, 74, 110, 0.90)';
    ctx.fillRect(bx, 10, bw, 42);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.fillRect(bx, 46, bw * frac, 6);
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, 10, bw, 42);
    ctx.fillStyle = '#e0f2fe';
    ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(msg, bx + bw * 0.5, 29);
  } else if (isHolding) {
    const lostSec = Math.max(0, Number(pose.occluded_sec ?? 0));
    const msg = `⚠ NOT TRACKING — HOLDING POSE (${lostSec.toFixed(1)}s)`;
    const bw = Math.min(W - 24, 410);
    const bx = Math.max(10, W - bw - 10);
    ctx.fillStyle = 'rgba(120, 53, 15, 0.88)';
    ctx.fillRect(bx, 10, bw, 36);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, 10, bw, 36);
    ctx.fillStyle = '#fde68a';
    ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(msg, bx + bw * 0.5, 28);
  } else if (isLost) {
    const msg = 'WAITING FOR 3-DOT LOCK — Move cap into camera view';
    const bw = Math.min(W - 24, 430);
    const bx = (W - bw) * 0.5;
    ctx.fillStyle = 'rgba(127, 29, 29, 0.85)';
    ctx.fillRect(bx, H - 54, bw, 36);
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, H - 54, bw, 36);
    ctx.fillStyle = '#fecaca';
    ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(msg, W * 0.5, H - 36);
  }

  // Top translucent HUD bar inside 3D view
  const hudW = Math.min(W - 20, 720);
  ctx.fillStyle = 'rgba(11, 15, 23, 0.72)';
  ctx.fillRect(10, 10, hudW, 46);
  ctx.strokeStyle = '#233046';
  ctx.lineWidth = 1;
  ctx.strokeRect(10, 10, hudW, 46);

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace';
  const fsHint = isFs ? 'Space=Recenter · [/]=FOV · F/Esc=Exit' : 'Space=Recenter · F=Fullscreen';
  if (pose) {
    const ry = pose.raw_yaw ?? pose.yaw, rp = pose.raw_pitch ?? pose.pitch;
    const yRatio = Math.abs(ry) > 2.0 ? `${(Math.abs(pose.yaw / ry)).toFixed(1)}×` : '—';
    const pRatio = Math.abs(rp) > 2.0 ? `${(Math.abs(pose.pitch / rp)).toFixed(1)}×` : '—';
    ctx.fillStyle = '#e6edf7';
    ctx.fillText(
      `YAW: Head ${ry >= 0 ? '+' : ''}${ry.toFixed(1)}° → View ${pose.yaw >= 0 ? '+' : ''}${pose.yaw.toFixed(1)}° (${yRatio})   |   PITCH: ${rp >= 0 ? '+' : ''}${rp.toFixed(1)}° → ${pose.pitch >= 0 ? '+' : ''}${pose.pitch.toFixed(1)}° (${pRatio})`,
      20, 25
    );
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, monospace';
    const profLabel = activeProfileName ? `Profile: ${activeProfileName}` : 'Profile: INACTIVE (Raw 1:1)';
    const dofTag = document.getElementById('chk3DoF').checked ? '[3DoF] ' : '[6DoF] ';
    ctx.fillText(
      `${dofTag}${profLabel}   |   Roll ${pose.roll >= 0 ? '+' : ''}${pose.roll.toFixed(1)}°   |   X:${pose.x >= 0 ? '+' : ''}${pose.x.toFixed(0)}  Y:${pose.y >= 0 ? '+' : ''}${pose.y.toFixed(0)}  Z:${pose.z >= 0 ? '+' : ''}${pose.z.toFixed(0)} mm   (${fsHint})`,
      20, 44
    );
    document.getElementById('curveCompareBadge').textContent =
      `Yaw ${ry >= 0 ? '+' : ''}${ry.toFixed(1)}° → ${pose.yaw >= 0 ? '+' : ''}${pose.yaw.toFixed(1)}° (${yRatio}) · Pitch ${rp >= 0 ? '+' : ''}${rp.toFixed(1)}° → ${pose.pitch >= 0 ? '+' : ''}${pose.pitch.toFixed(1)}°`;
  } else {
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(`Waiting for 3-dot TrackClip lock… (${fsHint})`, 20, 33);
  }
}

function updateUI(st) {
  latestState = st;
  const dot = document.getElementById('statusDot');
  const txt = document.getElementById('statusText');
  const powerBtn = document.getElementById('powerBtn');

  const isXreal = st.source === 'xreal';
  const selSrc = document.getElementById('selSource');
  if (selSrc && st.source && selSrc.value !== st.source) {
    selSrc.value = st.source;
  }
  document.getElementById('sensorCardTitle').textContent =
    isXreal ? 'XREAL xbx IMU Telemetry (1 kHz HID)' : '2D IR Sensor View (640 × 480)';
  document.getElementById('mirrorXWrap').style.display = isXreal ? 'none' : '';
  document.getElementById('ledStatusBadge').style.display = isXreal ? 'none' : '';

  if (st.state === 'streaming') {
    dot.className = 'dot ok';
    txt.textContent = 'Streaming';
    powerBtn.textContent = isXreal ? 'Pause IMU' : 'Pause / LEDs Off';
    powerBtn.className = 'danger';
  } else if (st.state === 'reconnecting') {
    dot.className = 'dot warn';
    txt.textContent = 'Reconnecting… (plug USB in)';
    powerBtn.textContent = isXreal ? 'Pause IMU' : 'Pause / LEDs Off';
    powerBtn.className = '';
  } else if (st.state === 'paused') {
    dot.className = 'dot';
    txt.textContent = isXreal ? 'Paused (IMU Stopped)' : 'Paused (IR LEDs OFF)';
    powerBtn.textContent = 'Resume Streaming';
    powerBtn.className = 'primary';
  } else {
    dot.className = 'dot err';
    txt.textContent = st.error || st.state;
  }

  document.getElementById('fpsBadge').textContent = `${(st.fps || 0).toFixed(1)} Hz`;
  if (st.led_status) {
    document.getElementById('ledStatusBadge').textContent = `LEDs: ${st.led_status}`;
  }
  if (!uiSyncedFromServer && st.led_cfg && st.hw_cfg) {
    uiSyncedFromServer = true;
    document.getElementById('slThreshold').value = st.hw_cfg.ir_threshold;
    document.getElementById('numThreshold').value = st.hw_cfg.ir_threshold;
    document.getElementById('slExposure').value = st.hw_cfg.cmos_exposure;
    document.getElementById('numExposure').value = st.hw_cfg.cmos_exposure;
    document.getElementById('slIR').value = st.hw_cfg.ir_led_intensity;
    document.getElementById('numIR').value = st.hw_cfg.ir_led_intensity;
    document.getElementById('slCamPitch').value = st.hw_cfg.camera_mount_pitch_deg;
    document.getElementById('numCamPitch').value = st.hw_cfg.camera_mount_pitch_deg;
    document.getElementById('chkSmooth').checked = !!st.hw_cfg.enable_smoothing;
    document.getElementById('chkFlipX').checked = !!st.hw_cfg.flip_x;
    document.getElementById('chkFlipY').checked = !!st.hw_cfg.flip_y;
    document.getElementById('chk3DoF').checked = !!st.hw_cfg.rotation_only_3dof;
    const ra = st.hw_cfg.reacquire_confirm_sec ?? 3.0;
    document.getElementById('slReacquire').value = ra;
    document.getElementById('numReacquire').value = ra;
    document.getElementById('chkAutoLed').checked = !!st.led_cfg.enabled;
    document.getElementById('selLedBright').value = String(st.led_cfg.brightness ?? 0);
    document.getElementById('selPartialStyle').value = st.led_cfg.partial_occlusion_style || 'red_yellow';
    document.getElementById('valLedMask').textContent = st.led_cfg.enabled ? 'smart=ON' : 'smart=OFF (0x00)';
  }
  if (st.device) {
    document.getElementById('devBadge').textContent =
      `${st.device.vid}:${st.device.pid} · ${st.device.serial || 'TrackIR5'} (reconn: ${st.reconnects || 0})`;
  }

  const lockEl = document.getElementById('lockBadge');
  if (st.pose && st.pose.valid) {
    lockEl.textContent = isXreal ? '3DoF IMU LOCK' : '6DoF LOCK';
    lockEl.style.color = '#22c55e';
  } else if (st.pose && st.pose.reacquiring) {
    const cur = Number(st.pose.reacquire_sec ?? 0);
    const tgt = Number(st.pose.reacquire_target ?? 3.0);
    lockEl.textContent = `LOCKING (${cur.toFixed(1)}s/${tgt.toFixed(1)}s)`;
    lockEl.style.color = '#38bdf8';
  } else if (st.pose) {
    const lost = Number(st.pose.occluded_sec ?? 0);
    lockEl.textContent = `HOLDING (${lost.toFixed(1)}s)`;
    lockEl.style.color = '#f59e0b';
  } else {
    lockEl.textContent = isXreal ? 'NO IMU STREAM' : `NO LOCK (${(st.blobs||[]).length} blobs)`;
    lockEl.style.color = '#8ea0b8';
  }

  document.getElementById('errBadge').textContent =
    isXreal
      ? (st.imu ? `bias: ${st.imu.bias_locked ? 'locked' : 'settling'}` : 'IMU: —')
      : (st.reproj_err_px != null ? `reproj: ${st.reproj_err_px.toFixed(2)} px` : 'reproj: —');

  AXES.forEach(a => {
    const v = st.pose ? st.pose[a.key] : 0;
    document.getElementById(`ax_${a.key}`).textContent =
      `${v >= 0 ? '+' : ''}${v.toFixed(a.unit === '°' ? 2 : 1)} ${a.unit}`;
    const frac = Math.max(-1, Math.min(1, v / a.max)) * 50;
    const bar = document.getElementById(`bar_${a.key}`);
    if (frac >= 0) {
      bar.style.left = '50%';
      bar.style.width = `${frac}%`;
    } else {
      bar.style.left = `${50 + frac}%`;
      bar.style.width = `${-frac}%`;
    }
  });

  drawIR(st);
  draw3DHead(st.pose);
  draw3DRoom(st.pose, st);
}

async function postJSON(url, body) {
  await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
}

document.getElementById('recenterBtn').addEventListener('click', () => postJSON('/api/recenter'));
document.getElementById('selSource').addEventListener('change', (e) => {
  postJSON('/api/source', { source: e.target.value });
});
document.getElementById('powerBtn').addEventListener('click', () => {
  const paused = latestState && latestState.state === 'paused';
  postJSON('/api/power', { active: paused });
});
window.addEventListener('keydown', (e) => {
  if (document.activeElement.tagName === 'INPUT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    postJSON('/api/recenter');
  } else if (e.code === 'KeyF') {
    e.preventDefault();
    toggleRoomFullscreen();
  } else if (e.code === 'Escape' && document.getElementById('roomCard').classList.contains('is-fullscreen')) {
    exitRoomFullscreen();
  } else if (e.code === 'BracketLeft' || e.code === 'BracketRight') {
    const sl = document.getElementById('slRoomFov');
    const step = e.code === 'BracketRight' ? 5 : -5;
    const next = Math.max(55, Math.min(100, Number(sl.value) + step));
    sl.value = String(next);
    document.getElementById('valRoomFov').textContent = `${next}°`;
    draw3DRoom(latestState ? latestState.pose : null, latestState);
  }
});

function syncFullscreenState() {
  const card = document.getElementById('roomCard');
  const btn = document.getElementById('btnRoomFullscreen');
  const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
  const active = fsEl === card || fsEl === roomCanvas;
  card.classList.toggle('is-fullscreen', active);
  btn.textContent = active ? 'Exit Fullscreen (F)' : 'Fullscreen (F)';
  draw3DRoom(latestState ? latestState.pose : null, latestState);
  requestAnimationFrame(() => draw3DRoom(latestState ? latestState.pose : null, latestState));
  setTimeout(() => draw3DRoom(latestState ? latestState.pose : null, latestState), 150);
}

function exitRoomFullscreen() {
  const card = document.getElementById('roomCard');
  const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
  if (fsEl) {
    if (document.exitFullscreen) document.exitFullscreen();
    else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
  }
  card.classList.remove('is-fullscreen');
  document.getElementById('btnRoomFullscreen').textContent = 'Fullscreen (F)';
  draw3DRoom(latestState ? latestState.pose : null, latestState);
}

function toggleRoomFullscreen() {
  const card = document.getElementById('roomCard');
  if (isRoomFullscreen()) {
    exitRoomFullscreen();
    return;
  }
  card.classList.add('is-fullscreen');
  if (card.requestFullscreen) {
    Promise.resolve(card.requestFullscreen()).catch(() => {});
  } else if (card.webkitRequestFullscreen) {
    card.webkitRequestFullscreen();
  }
  draw3DRoom(latestState ? latestState.pose : null, latestState);
  requestAnimationFrame(() => draw3DRoom(latestState ? latestState.pose : null, latestState));
  setTimeout(() => draw3DRoom(latestState ? latestState.pose : null, latestState), 150);
}
document.getElementById('btnRoomFullscreen').addEventListener('click', toggleRoomFullscreen);
roomCanvas.addEventListener('dblclick', toggleRoomFullscreen);
document.addEventListener('fullscreenchange', syncFullscreenState);
document.addEventListener('webkitfullscreenchange', syncFullscreenState);
window.addEventListener('resize', () => {
  draw3DRoom(latestState ? latestState.pose : null, latestState);
});
document.getElementById('slRoomFov').addEventListener('input', (e) => {
  document.getElementById('valRoomFov').textContent = `${e.target.value}°`;
  draw3DRoom(latestState ? latestState.pose : null, latestState);
});

function currentLedMask() {
  let m = 0;
  document.querySelectorAll('.ledBit').forEach(cb => {
    if (cb.checked) m |= Number(cb.dataset.bit);
  });
  return m;
}
function setLedCheckboxes(mask) {
  document.querySelectorAll('.ledBit').forEach(cb => {
    cb.checked = (mask & Number(cb.dataset.bit)) !== 0;
  });
}

let cfgTimer = null;
function pushConfig(opts = {}) {
  const autoLed = document.getElementById('chkAutoLed').checked;
  const mask = currentLedMask();
  const payload = {
    threshold: Number(document.getElementById('numThreshold').value),
    exposure: Number(document.getElementById('numExposure').value),
    ir_intensity: Number(document.getElementById('numIR').value),
    camera_pitch: Number(document.getElementById('numCamPitch').value),
    smoothing: document.getElementById('chkSmooth').checked,
    flip_x: document.getElementById('chkFlipX').checked,
    flip_y: document.getElementById('chkFlipY').checked,
    rotation_only_3dof: document.getElementById('chk3DoF').checked,
    reacquire_confirm_sec: Number(document.getElementById('numReacquire').value),
    auto_status_leds: autoLed,
    partial_style: document.getElementById('selPartialStyle').value,
    status_led_mask: opts.manual ? mask : (autoLed ? mask : 0),
    status_led_bright: Number(document.getElementById('selLedBright').value),
    persist: opts.persist !== false,
  };
  document.getElementById('valLedMask').textContent = autoLed
    ? 'smart=ON'
    : (opts.manual ? `manual=0x${mask.toString(16).padStart(2,'0')}` : 'smart=OFF (0x00)');
  document.getElementById('savedHint').textContent = 'Saving…';
  clearTimeout(cfgTimer);
  cfgTimer = setTimeout(async () => {
    await postJSON('/api/config', payload);
    document.getElementById('savedHint').textContent = 'Saved ✓ (config/trackir5_model.json)';
  }, 60);
}

function bindSliderAndNumber(slId, numId, minVal, maxVal) {
  const sl = document.getElementById(slId);
  const num = document.getElementById(numId);
  sl.addEventListener('input', () => { num.value = sl.value; pushConfig(); });
  sl.addEventListener('change', () => { num.value = sl.value; pushConfig(); });
  num.addEventListener('change', () => {
    const v = Math.max(minVal, Math.min(maxVal, Number(num.value) || 0));
    num.value = v;
    sl.value = v;
    pushConfig();
  });
}

bindSliderAndNumber('slThreshold', 'numThreshold', 0, 255);
bindSliderAndNumber('slExposure', 'numExposure', 0, 479);
bindSliderAndNumber('slIR', 'numIR', 0, 15);
bindSliderAndNumber('slCamPitch', 'numCamPitch', -45, 45);
bindSliderAndNumber('slReacquire', 'numReacquire', 0, 10);
document.getElementById('chkSmooth').addEventListener('change', () => pushConfig());
document.getElementById('chkFlipX').addEventListener('change', () => pushConfig());
document.getElementById('chkFlipY').addEventListener('change', () => pushConfig());
document.getElementById('chk3DoF').addEventListener('change', () => pushConfig());
document.getElementById('btnResetHw').addEventListener('click', () => {
  document.getElementById('slThreshold').value = 150; document.getElementById('numThreshold').value = 150;
  document.getElementById('slExposure').value = 479; document.getElementById('numExposure').value = 479;
  document.getElementById('slIR').value = 10; document.getElementById('numIR').value = 10;
  document.getElementById('slCamPitch').value = 0; document.getElementById('numCamPitch').value = 0;
  document.getElementById('slReacquire').value = 3; document.getElementById('numReacquire').value = 3;
  document.getElementById('chkSmooth').checked = true;
  document.getElementById('chkFlipX').checked = false;
  document.getElementById('chkFlipY').checked = false;
  document.getElementById('chk3DoF').checked = false;
  document.getElementById('chkAutoLed').checked = true;
  document.getElementById('selLedBright').value = '0';
  document.getElementById('selPartialStyle').value = 'red_yellow';
  pushConfig({ persist: true });
});
['chkAutoLed','selLedBright','selPartialStyle'].forEach(id => {
  document.getElementById(id).addEventListener('change', () => {
    if (!document.getElementById('chkAutoLed').checked) setLedCheckboxes(0x00);
    pushConfig({ persist: true });
  });
});
document.querySelectorAll('.ledBit').forEach(cb => {
  cb.addEventListener('change', () => {
    document.getElementById('chkAutoLed').checked = false;
    pushConfig({ manual: true, persist: false });
  });
});
document.getElementById('btnLed22').addEventListener('click', () => {
  document.getElementById('chkAutoLed').checked = false;
  setLedCheckboxes(0x22);
  pushConfig({ manual: true, persist: false });
});
document.getElementById('btnLedAll').addEventListener('click', () => {
  document.getElementById('chkAutoLed').checked = false;
  setLedCheckboxes(0xFF);
  pushConfig({ manual: true, persist: false });
});
document.getElementById('btnLed33').addEventListener('click', () => {
  document.getElementById('chkAutoLed').checked = false;
  setLedCheckboxes(0x33);
  pushConfig({ manual: true, persist: false });
});
document.getElementById('btnLedOff').addEventListener('click', () => {
  document.getElementById('chkAutoLed').checked = false;
  setLedCheckboxes(0x00);
  pushConfig({ manual: true, persist: true });
});

let cachedProfiles = [];
let activeProfileName = null;

function renderProfilesUI(data) {
  cachedProfiles = data.profiles || [];
  activeProfileName = data.active_profile || null;
  const sel = document.getElementById('selProfile');
  const prev = sel.value;
  sel.innerHTML = '';
  cachedProfiles.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.name;
    opt.textContent = `${p.name} — ${p.game}${p.active ? ' (ACTIVE)' : ''}`;
    sel.appendChild(opt);
  });
  if (activeProfileName && cachedProfiles.some(p => p.name === activeProfileName)) {
    sel.value = activeProfileName;
  } else if (prev && cachedProfiles.some(p => p.name === prev)) {
    sel.value = prev;
  }
  const badge = document.getElementById('profBadge');
  badge.textContent = activeProfileName ? `active: ${activeProfileName}` : 'INACTIVE (Raw 1:1)';
  badge.style.color = activeProfileName ? 'var(--ok)' : 'var(--warn)';
  syncSelectedProfileDetails();
}

function syncSelectedProfileDetails() {
  const name = document.getElementById('selProfile').value;
  const p = cachedProfiles.find(x => x.name === name);
  document.getElementById('profDesc').textContent = p ? `${p.game}: ${p.description}` : '';
  if (p && p.scales) {
    document.querySelectorAll('.profScale').forEach(sl => {
      const ax = sl.dataset.axis;
      const v = p.scales[ax] ?? 1.0;
      sl.value = v;
      document.getElementById(`scVal_${ax}`).textContent = `${Number(v).toFixed(1)}×`;
    });
  }
}

async function refreshProfiles() {
  const r = await fetch('/api/profiles');
  if (r.ok) renderProfilesUI(await r.json());
}

async function postProfiles(body) {
  const r = await fetch('/api/profiles', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (r.ok) renderProfilesUI(await r.json());
}

document.getElementById('selProfile').addEventListener('change', syncSelectedProfileDetails);
document.getElementById('btnProfActivate').addEventListener('click', async () => {
  const name = document.getElementById('selProfile').value;
  if (name) {
    uiSyncedFromServer = false; // re-sync hardware/LED sliders if profile carries its own settings
    await postProfiles({ action: 'activate', name });
  }
});
document.getElementById('btnProfSave').addEventListener('click', async () => {
  const name = document.getElementById('selProfile').value;
  if (!name) return;
  const scales = {};
  document.querySelectorAll('.profScale').forEach(s => { scales[s.dataset.axis] = Number(s.value); });
  await postProfiles({
    action: 'save_profile',
    name,
    scales,
    hardware_settings: {
      ir_threshold: Number(document.getElementById('numThreshold').value),
      cmos_exposure: Number(document.getElementById('numExposure').value),
      ir_led_intensity: Number(document.getElementById('numIR').value),
      camera_mount_pitch_deg: Number(document.getElementById('numCamPitch').value),
      enable_smoothing: document.getElementById('chkSmooth').checked,
      flip_x: document.getElementById('chkFlipX').checked,
      flip_y: document.getElementById('chkFlipY').checked,
      rotation_only_3dof: document.getElementById('chk3DoF').checked,
      reacquire_confirm_sec: Number(document.getElementById('numReacquire').value),
    },
    status_leds: {
      enabled: document.getElementById('chkAutoLed').checked,
      brightness: Number(document.getElementById('selLedBright').value),
      partial_occlusion_style: document.getElementById('selPartialStyle').value,
    },
  });
  document.getElementById('savedHint').textContent = `Overwrote profile "${name}" ✓`;
});
document.getElementById('btnProfDeactivate').addEventListener('click', () => {
  postProfiles({ action: 'deactivate' });
});
document.getElementById('btnProfNew').addEventListener('click', () => {
  const src = document.getElementById('selProfile').value || 'xreal_xbx_1to1';
  const name = window.prompt('New profile ID (e.g. msfs_desk, dcs_xreal):');
  if (!name || !name.trim()) return;
  const game = window.prompt('Game / display label:', name.trim()) || name.trim();
  postProfiles({ action: 'duplicate', source: src, name: name.trim(), game: game.trim() });
});
document.getElementById('btnProfDel').addEventListener('click', () => {
  const name = document.getElementById('selProfile').value;
  if (!name) return;
  if (window.confirm(`Delete profile "${name}"?`)) {
    postProfiles({ action: 'delete', name });
  }
});

let scaleTimer = null;
document.querySelectorAll('.profScale').forEach(sl => {
  sl.addEventListener('input', () => {
    const ax = sl.dataset.axis;
    document.getElementById(`scVal_${ax}`).textContent = `${Number(sl.value).toFixed(1)}×`;
    const scales = {};
    document.querySelectorAll('.profScale').forEach(s => { scales[s.dataset.axis] = Number(s.value); });
    const name = document.getElementById('selProfile').value;
    clearTimeout(scaleTimer);
    scaleTimer = setTimeout(() => postProfiles({ action: 'update_scales', name, scales }), 100);
  });
});

refreshProfiles();

const es = new EventSource('/events');
es.onmessage = (ev) => {
  try { updateUI(JSON.parse(ev.data)); } catch (_) {}
};
es.onerror = () => {
  document.getElementById('statusDot').className = 'dot err';
  document.getElementById('statusText').textContent = 'Server disconnected';
};
</script>
</body>
</html>
"""


class TrackerBackend:
    """Background USB + 6DoF capture thread shared by HTTP/SSE endpoints."""

    def __init__(
        self,
        source: str = "trackir",
        threshold_override: Optional[int] = None,
        exposure_override: Optional[int] = None,
        ir_override: Optional[int] = None,
        camera_pitch_override: Optional[float] = None,
        smoothing_override: Optional[bool] = None,
        status_leds_override: Optional[bool] = None,
        verbose: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._pause_requested = False
        self._recenter_requested = False
        self._pending_cfg: Optional[Dict[str, Any]] = None
        self._source = source if source in ("trackir", "xreal") else "trackir"
        self._requested_source = self._source
        self._verbose = verbose

        self._config_path = REPO_ROOT / "config" / "trackir5_model.json"
        self._profiles_path = REPO_ROOT / "config" / "profiles"
        model_cfg = load_model_config(self._config_path)
        self._profiles = ProfileManager.load(self._profiles_path)
        self._cam = model_cfg.cameras["trackir5_rev1_rev2"]
        self._clip = model_cfg.clips["trackclip_passive"]

        hw = model_cfg.hardware_settings
        init_thresh = hw.ir_threshold if threshold_override is None else threshold_override
        init_exp = hw.cmos_exposure if exposure_override is None else exposure_override
        init_ir = hw.ir_led_intensity if ir_override is None else ir_override
        self._cam_pitch = (
            hw.camera_mount_pitch_deg if camera_pitch_override is None else camera_pitch_override
        )
        init_smooth = hw.enable_smoothing if smoothing_override is None else bool(smoothing_override)
        self._flip_x = bool(hw.flip_x)
        self._flip_y = bool(hw.flip_y)
        self._reacquire_confirm_sec = float(hw.reacquire_confirm_sec)
        self._rotation_only_3dof = bool(hw.rotation_only_3dof)

        self._pipeline = HeadTrackingPipeline(
            camera=self._cam,
            clip=self._clip,
            camera_pitch_deg=self._cam_pitch,
            max_occlusion_sec=None,  # Hold position & rotation indefinitely while tracking is lost
            reacquire_confirm_sec=self._reacquire_confirm_sec,
            rotation_only_3dof=self._rotation_only_3dof,
            flip_x=self._flip_x,
            flip_y=self._flip_y,
            enable_smoothing=init_smooth,
            profile=self._profiles.active_profile,
        )

        led_cfg = model_cfg.status_leds
        self._auto_status_leds = (
            led_cfg.enabled if status_leds_override is None else bool(status_leds_override)
        )
        self._partial_style = led_cfg.partial_occlusion_style
        self._manual_led_mask = 0x00
        self._led_bright = led_cfg.brightness
        self._applied_led_state: Optional[tuple[int, int]] = None

        self._usb_cfg = TrackIR5Config(
            threshold=init_thresh,
            exposure=init_exp,
            ir_intensity=init_ir,
            status_led_mask=0x00,
            status_led_bright=self._led_bright,
        )
        self._driver: Optional[TrackIR5Driver] = None
        self._xreal_driver: Optional[XrealXbxDriver] = None
        self._xreal_filter = OneEuro6DoF()
        self._thread: Optional[threading.Thread] = None

        self._snapshot: Dict[str, Any] = {
            "source": self._source,
            "state": "starting",
            "error": None,
            "fps": 0.0,
            "reconnects": 0,
            "device": None,
            "imu": None,
            "blobs": [],
            "assigned": [],
            "pose": None,
            "reproj_err_px": None,
            "led_status": "Off",
            "hw_cfg": {
                "ir_threshold": self._usb_cfg.threshold,
                "cmos_exposure": self._usb_cfg.exposure,
                "ir_led_intensity": self._usb_cfg.ir_intensity,
                "camera_mount_pitch_deg": self._cam_pitch,
                "enable_smoothing": self._pipeline.enable_smoothing,
                "flip_x": self._flip_x,
                "flip_y": self._flip_y,
                "reacquire_confirm_sec": self._reacquire_confirm_sec,
                "rotation_only_3dof": self._rotation_only_3dof,
            },
            "led_cfg": {
                "enabled": self._auto_status_leds,
                "brightness": self._led_bright,
                "partial_occlusion_style": self._partial_style,
            },
        }

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="trackir5-usb", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._driver is not None:
            try:
                self._driver.close(shutdown=True, idle_fpga=True)
            except Exception:
                pass
        if self._xreal_driver is not None:
            try:
                self._xreal_driver.close()
            except Exception:
                pass

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._snapshot)

    def request_recenter(self) -> None:
        with self._lock:
            self._recenter_requested = True

    def request_power(self, active: bool) -> None:
        with self._lock:
            self._pause_requested = not active

    def request_source(self, source: str) -> None:
        if source not in ("trackir", "xreal"):
            return
        with self._lock:
            self._requested_source = source

    def update_config(self, cfg: Dict[str, Any]) -> None:
        with self._lock:
            self._pending_cfg = cfg

    def get_profiles_payload(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_profile": self._profiles.active_name,
                "profiles": self._profiles.summary_list(),
            }

    def handle_profile_action(self, data: Dict[str, Any]) -> Dict[str, Any]:
        action = str(data.get("action", ""))
        with self._lock:
            if action == "activate":
                name = str(data.get("name", ""))
                if name in self._profiles.names():
                    prof = self._profiles.activate(name)
                    self._pipeline.set_profile(prof)
                    self._profiles.save()
                    # If this profile saved its own hardware/LED settings, apply them live too!
                    if prof.hardware_settings is not None or prof.status_leds is not None:
                        hw = prof.hardware_settings
                        sl = prof.status_leds
                        self._pending_cfg = {
                            "threshold": hw.ir_threshold if hw else self._usb_cfg.threshold,
                            "exposure": hw.cmos_exposure if hw else self._usb_cfg.exposure,
                            "ir_intensity": hw.ir_led_intensity if hw else self._usb_cfg.ir_intensity,
                            "camera_pitch": hw.camera_mount_pitch_deg if hw else self._cam_pitch,
                            "smoothing": hw.enable_smoothing if hw else self._pipeline.enable_smoothing,
                            "flip_x": hw.flip_x if hw else self._flip_x,
                            "flip_y": hw.flip_y if hw else self._flip_y,
                            "reacquire_confirm_sec": hw.reacquire_confirm_sec if hw else self._reacquire_confirm_sec,
                            "rotation_only_3dof": hw.rotation_only_3dof if hw else self._rotation_only_3dof,
                            "auto_status_leds": sl.enabled if sl else self._auto_status_leds,
                            "status_led_bright": sl.brightness if sl else self._led_bright,
                            "partial_style": sl.partial_occlusion_style if sl else self._partial_style,
                            "status_led_mask": 0,
                            "persist": True,
                        }
            elif action == "save_profile":
                name = str(data.get("name", ""))
                if name in self._profiles.names():
                    scales_raw = data.get("scales", {})
                    clean_scales = (
                        {
                            ax: max(0.0, min(5.0, float(scales_raw[ax])))
                            for ax in AXIS_NAMES
                            if ax in scales_raw
                        }
                        if isinstance(scales_raw, dict)
                        else None
                    )
                    hw_raw = data.get("hardware_settings")
                    hw_obj = (
                        HardwareSettings(
                            ir_threshold=max(0, min(255, int(hw_raw.get("ir_threshold", self._usb_cfg.threshold)))),
                            cmos_exposure=max(0, min(479, int(hw_raw.get("cmos_exposure", self._usb_cfg.exposure)))),
                            ir_led_intensity=max(0, min(15, int(hw_raw.get("ir_led_intensity", self._usb_cfg.ir_intensity)))),
                            camera_mount_pitch_deg=max(-45.0, min(45.0, float(hw_raw.get("camera_mount_pitch_deg", self._cam_pitch)))),
                            enable_smoothing=bool(hw_raw.get("enable_smoothing", self._pipeline.enable_smoothing)),
                            flip_x=bool(hw_raw.get("flip_x", self._flip_x)),
                            flip_y=bool(hw_raw.get("flip_y", self._flip_y)),
                            reacquire_confirm_sec=max(0.0, min(10.0, float(hw_raw.get("reacquire_confirm_sec", self._reacquire_confirm_sec)))),
                            rotation_only_3dof=bool(hw_raw.get("rotation_only_3dof", self._rotation_only_3dof)),
                        )
                        if isinstance(hw_raw, dict)
                        else None
                    )
                    sl_raw = data.get("status_leds")
                    sl_obj = (
                        StatusLedConfig(
                            enabled=bool(sl_raw.get("enabled", self._auto_status_leds)),
                            brightness=max(0, min(3, int(sl_raw.get("brightness", self._led_bright)))),
                            partial_occlusion_style=str(sl_raw.get("partial_occlusion_style", self._partial_style)),
                        )
                        if isinstance(sl_raw, dict)
                        else None
                    )
                    updated = self._profiles.get(name).with_overrides(
                        scales=clean_scales,
                        hardware_settings=hw_obj,
                        status_leds=sl_obj,
                    )
                    is_active = self._profiles.active_name == name
                    self._profiles.upsert(updated, activate=is_active)
                    if is_active:
                        self._pipeline.set_profile(updated)
                    self._profiles.save()
            elif action == "deactivate":
                self._profiles.deactivate()
                self._pipeline.set_profile(None)
                self._profiles.save()
            elif action == "duplicate":
                src = str(data.get("source", ""))
                name = str(data.get("name", "")).strip()
                game = str(data.get("game", name)).strip()
                if name and src in self._profiles.names():
                    prof = self._profiles.duplicate(src, name, game=game)
                    self._profiles.activate(prof.name)
                    self._pipeline.set_profile(prof)
                    self._profiles.save()
            elif action == "delete":
                name = str(data.get("name", ""))
                if self._profiles.delete(name):
                    self._pipeline.set_profile(self._profiles.active_profile)
                    self._profiles.save()
            elif action == "update_scales":
                name = str(data.get("name", ""))
                scales_raw = data.get("scales", {})
                if name in self._profiles.names() and isinstance(scales_raw, dict):
                    clean_scales = {
                        ax: max(0.0, min(5.0, float(scales_raw[ax])))
                        for ax in AXIS_NAMES
                        if ax in scales_raw
                    }
                    updated = self._profiles.get(name).with_axis_scales(clean_scales)
                    is_active = self._profiles.active_name == name
                    self._profiles.upsert(updated, activate=is_active)
                    if is_active:
                        self._pipeline.set_profile(updated)
                    self._profiles.save()
            return {
                "active_profile": self._profiles.active_name,
                "profiles": self._profiles.summary_list(),
            }

    def _set_state(self, state: str, error: Optional[str] = None, **extra: Any) -> None:
        with self._lock:
            self._snapshot["state"] = state
            self._snapshot["error"] = error
            for k, v in extra.items():
                self._snapshot[k] = v

    def _apply_pending_controls(self, usb_opened: bool = True) -> None:
        with self._lock:
            do_recenter = self._recenter_requested
            self._recenter_requested = False
            cfg = self._pending_cfg
            self._pending_cfg = None

        if do_recenter:
            self._pipeline.recenter()
            if self._xreal_driver is not None:
                self._xreal_driver.recenter()
            self._xreal_filter.reset()

        if cfg is not None:
            thresh = max(0, min(255, int(cfg.get("threshold", self._usb_cfg.threshold))))
            exp = max(0, min(479, int(cfg.get("exposure", self._usb_cfg.exposure))))
            ir = max(0, min(15, int(cfg.get("ir_intensity", self._usb_cfg.ir_intensity))))
            self._cam_pitch = max(-45.0, min(45.0, float(cfg.get("camera_pitch", self._cam_pitch))))
            smoothing = bool(cfg.get("smoothing", self._pipeline.enable_smoothing))
            flip_x = bool(cfg.get("flip_x", self._flip_x))
            flip_y = bool(cfg.get("flip_y", self._flip_y))
            self._reacquire_confirm_sec = max(
                0.0, min(10.0, float(cfg.get("reacquire_confirm_sec", self._reacquire_confirm_sec)))
            )
            self._rotation_only_3dof = bool(cfg.get("rotation_only_3dof", self._rotation_only_3dof))
            self._auto_status_leds = bool(cfg.get("auto_status_leds", self._auto_status_leds))
            self._partial_style = str(cfg.get("partial_style", self._partial_style))
            self._manual_led_mask = max(0, min(255, int(cfg.get("status_led_mask", self._manual_led_mask))))
            self._led_bright = max(0, min(3, int(cfg.get("status_led_bright", self._led_bright))))

            self._pipeline.r_cam_mount = m_mul(rot_y(0.0), rot_x(math.radians(self._cam_pitch)))
            self._pipeline.enable_smoothing = smoothing
            self._pipeline.reacquire_confirm_sec = self._reacquire_confirm_sec
            self._pipeline.rotation_only_3dof = self._rotation_only_3dof
            self._flip_x = flip_x
            self._flip_y = flip_y
            self._pipeline.flip_x = flip_x
            self._pipeline.flip_y = flip_y

            if usb_opened and self._driver is not None:
                if thresh != self._usb_cfg.threshold:
                    self._driver.set_threshold(thresh)
                if exp != self._usb_cfg.exposure:
                    self._driver.set_exposure(exp)
                if ir != self._usb_cfg.ir_intensity:
                    self._driver.set_ir_intensity(ir)
                if not self._auto_status_leds:
                    self._apply_status_leds(self._manual_led_mask, self._led_bright)
                    with self._lock:
                        self._snapshot["led_status"] = (
                            "Disabled (Off)"
                            if self._manual_led_mask == 0
                            else f"Manual 0x{self._manual_led_mask:02x}"
                        )

            self._usb_cfg = TrackIR5Config(
                threshold=thresh,
                exposure=exp,
                ir_intensity=ir,
                status_led_mask=self._manual_led_mask,
                status_led_bright=self._led_bright,
                video_mode=self._usb_cfg.video_mode,
            )
            if self._driver is not None:
                self._driver._config = self._usb_cfg

            with self._lock:
                self._snapshot["hw_cfg"] = {
                    "ir_threshold": thresh,
                    "cmos_exposure": exp,
                    "ir_led_intensity": ir,
                    "camera_mount_pitch_deg": self._cam_pitch,
                    "enable_smoothing": smoothing,
                    "flip_x": self._flip_x,
                    "flip_y": self._flip_y,
                    "reacquire_confirm_sec": self._reacquire_confirm_sec,
                    "rotation_only_3dof": self._rotation_only_3dof,
                }
                self._snapshot["led_cfg"] = {
                    "enabled": self._auto_status_leds,
                    "brightness": self._led_bright,
                    "partial_occlusion_style": self._partial_style,
                }

            if cfg.get("persist", True):
                try:
                    save_hardware_settings(
                        HardwareSettings(
                            ir_threshold=thresh,
                            cmos_exposure=exp,
                            ir_led_intensity=ir,
                            camera_mount_pitch_deg=self._cam_pitch,
                            enable_smoothing=smoothing,
                            flip_x=self._flip_x,
                            flip_y=self._flip_y,
                            reacquire_confirm_sec=self._reacquire_confirm_sec,
                            rotation_only_3dof=self._rotation_only_3dof,
                        ),
                        StatusLedConfig(
                            enabled=self._auto_status_leds,
                            brightness=self._led_bright,
                            partial_occlusion_style=self._partial_style,
                        ),
                        self._config_path,
                    )
                except Exception:
                    pass

    def _apply_status_leds(self, mask: int, bright: int) -> None:
        if self._driver is None:
            return
        state = (mask & 0xFF, bright & 0x03)
        if state != self._applied_led_state:
            self._driver.set_status_leds(state[0], state[1])
            self._applied_led_state = state

    def _close_active_source(self, opened: bool) -> None:
        if not opened:
            return
        if self._source == "trackir" and self._driver is not None:
            try:
                self._driver.close(shutdown=True, idle_fpga=True)
            except Exception:
                pass
        elif self._source == "xreal" and self._xreal_driver is not None:
            try:
                self._xreal_driver.close()
            except Exception:
                pass

    def _run(self) -> None:
        reconnects = 0
        opened = False
        last_ts_us: Optional[int] = None
        fps_t0 = time.monotonic()
        fps_frames = 0
        fps_val = 0.0
        last_frame_mono = time.monotonic()
        last_tick_mono = last_frame_mono
        xreal_last_samples = 0
        xreal_rate_t0 = time.monotonic()
        xreal_last_progress_mono = time.monotonic()
        xreal_last_poll_mono = time.monotonic()

        while not self._stop_evt.is_set():
            with self._lock:
                want_pause = self._pause_requested
                want_source = self._requested_source

            if want_source != self._source:
                self._close_active_source(opened)
                opened = False
                self._source = want_source
                reconnects = 0
                fps_val = 0.0
                self._xreal_filter.reset()
                self._set_state(
                    "starting",
                    source=self._source,
                    fps=0.0,
                    reconnects=0,
                    device=None,
                    imu=None,
                    blobs=[],
                    assigned=[],
                    pose=None,
                    reproj_err_px=None,
                )

            if want_pause:
                if opened:
                    self._close_active_source(True)
                    opened = False
                try:
                    self._apply_pending_controls(usb_opened=False)
                except Exception:
                    pass
                self._set_state("paused", source=self._source, fps=0.0, blobs=[], assigned=[], pose=None, imu=None)
                time.sleep(0.1)
                continue

            if self._source == "xreal":
                if not opened:
                    try:
                        if self._xreal_driver is None:
                            self._xreal_driver = XrealXbxDriver()
                        xinfo = self._xreal_driver.open_and_start()
                        opened = True
                        self._xreal_filter.reset()
                        xreal_last_samples = 0
                        xreal_rate_t0 = time.monotonic()
                        xreal_last_progress_mono = xreal_rate_t0
                        xreal_last_poll_mono = xreal_rate_t0
                        fps_val = 0.0
                        self._set_state(
                            "streaming",
                            source="xreal",
                            device={
                                "vid": f"0x{xinfo.vid:04x}",
                                "pid": f"0x{xinfo.pid:04x}",
                                "serial": xinfo.serial,
                                "product": xinfo.product,
                                "firmware": xinfo.firmware,
                            },
                            reconnects=reconnects,
                            blobs=[],
                            assigned=[],
                            reproj_err_px=None,
                        )
                    except Exception as exc:
                        self._set_state("reconnecting", source="xreal", error=str(exc), fps=0.0, imu=None)
                        time.sleep(0.5)
                        continue

                try:
                    self._apply_pending_controls(usb_opened=False)
                except Exception:
                    pass

                xp = self._xreal_driver.get_pose()
                now = time.monotonic()
                dt_poll = max(1e-3, min(now - xreal_last_poll_mono, 0.25))
                xreal_last_poll_mono = now

                if xp is not None:
                    if xp.sample_count > xreal_last_samples:
                        xreal_last_progress_mono = now
                    if now - xreal_rate_t0 >= 0.4:
                        fps_val = (xp.sample_count - xreal_last_samples) / max(now - xreal_rate_t0, 1e-6)
                        xreal_last_samples = xp.sample_count
                        xreal_rate_t0 = now

                    if now - xreal_last_progress_mono > 2.0:
                        self._xreal_driver.close()
                        opened = False
                        reconnects += 1
                        self._set_state(
                            "reconnecting",
                            source="xreal",
                            error="XREAL xbx IMU stream stalled / disconnected",
                            fps=0.0,
                            reconnects=reconnects,
                            pose=None,
                            imu=None,
                        )
                        time.sleep(0.4)
                        continue

                    raw_yaw = -xp.yaw_deg if self._flip_x else xp.yaw_deg
                    raw_pitch = -xp.pitch_deg if self._flip_y else xp.pitch_deg
                    raw_roll = xp.roll_deg

                    if self._pipeline.enable_smoothing:
                        fyaw, fpitch, froll, _, _, _ = self._xreal_filter.update(
                            raw_yaw, raw_pitch, raw_roll, 0.0, 0.0, 0.0, dt_poll
                        )
                    else:
                        fyaw, fpitch, froll = raw_yaw, raw_pitch, raw_roll

                    with self._lock:
                        prof = self._profiles.active_profile
                    if prof is not None:
                        out_yaw, out_pitch, out_roll, _, _, _ = prof.map_6dof(
                            fyaw, fpitch, froll, 0.0, 0.0, 0.0
                        )
                    else:
                        out_yaw, out_pitch, out_roll = fyaw, fpitch, froll

                    with self._lock:
                        self._snapshot["source"] = "xreal"
                        self._snapshot["state"] = "streaming"
                        self._snapshot["error"] = None
                        self._snapshot["fps"] = round(fps_val, 1)
                        self._snapshot["reconnects"] = reconnects
                        self._snapshot["imu"] = {
                            "samples": xp.sample_count,
                            "heartbeats": xp.heartbeat_count,
                            "bias_locked": xp.bias_locked,
                            "bias": [round(v, 4) for v in xp.bias_dps],
                            "gyro": [round(v, 2) for v in xp.gyro_dps],
                            "acc": [round(v, 3) for v in xp.acc],
                            "quat": [round(v, 4) for v in xp.quat],
                            "temp": xp.temperature_raw,
                            "menu_clicks": xp.menu_clicks,
                        }
                        self._snapshot["pose"] = {
                            "yaw": round(out_yaw, 2),
                            "pitch": round(out_pitch, 2),
                            "roll": round(out_roll, 2),
                            "x": 0.0,
                            "y": 0.0,
                            "z": 0.0,
                            "raw_yaw": round(raw_yaw, 2),
                            "raw_pitch": round(raw_pitch, 2),
                            "raw_roll": round(raw_roll, 2),
                            "raw_x": 0.0,
                            "raw_y": 0.0,
                            "raw_z": 0.0,
                            "valid": True,
                            "occluded": 0,
                            "occluded_sec": 0.0,
                            "hold_left": None,
                            "reacquiring": False,
                            "reacquire_sec": 0.0,
                            "reacquire_target": 0.0,
                        }
                elif now - xreal_last_progress_mono > 3.0:
                    self._xreal_driver.close()
                    opened = False
                    reconnects += 1
                    self._set_state(
                        "reconnecting",
                        source="xreal",
                        error="Waiting for XREAL xbx IMU samples",
                        fps=0.0,
                        reconnects=reconnects,
                        pose=None,
                        imu=None,
                    )
                    time.sleep(0.4)
                    continue

                time.sleep(1.0 / 120.0)
                continue

            if not opened:
                try:
                    if self._driver is None:
                        self._driver = TrackIR5Driver(config=self._usb_cfg, verbose=self._verbose)
                    info = self._driver.open_and_start()
                    opened = True
                    self._applied_led_state = None
                    if self._auto_status_leds:
                        # Start in Red (not detected) until TrackClip blobs arrive
                        self._apply_status_leds(0x01, self._led_bright)
                        with self._lock:
                            self._snapshot["led_status"] = "Both Red (Not detected)"
                    else:
                        self._apply_status_leds(self._manual_led_mask, self._led_bright)
                        with self._lock:
                            self._snapshot["led_status"] = f"Manual 0x{self._manual_led_mask:02x}"
                    last_ts_us = None
                    fps_t0 = time.monotonic()
                    fps_frames = 0
                    self._set_state(
                        "streaming",
                        device={
                            "vid": f"0x{info.vid:04x}",
                            "pid": f"0x{info.pid:04x}",
                            "serial": info.serial,
                            "product": info.product,
                        },
                        reconnects=reconnects,
                    )
                except Exception as exc:
                    self._set_state("reconnecting", error=str(exc), fps=0.0)
                    time.sleep(0.5)
                    continue

            try:
                self._apply_pending_controls()
            except Exception:
                pass

            rc, frame = self._driver.read_frame(timeout_ms=50)
            now = time.monotonic()

            if rc < 0:
                self._driver.close(shutdown=False)
                opened = False
                reconnects += 1
                self._set_state(
                    "reconnecting",
                    error=f"USB disconnected/stalled (rc={rc})",
                    fps=0.0,
                    reconnects=reconnects,
                    blobs=[],
                    assigned=[],
                    pose=None,
                )
                time.sleep(0.3)
                continue

            if rc == 0 or frame is None:
                # TrackIR 5 suppresses USB packets when 0 IR pixels exceed threshold (empty FOV).
                # Advance the pipeline with an empty blob list so the 3.0-second occlusion hold
                # keeps the last head pose steady instead of snapping back to center.
                dt_empty = max(1e-3, min(now - last_tick_mono, 0.25))
                last_tick_mono = now
                if now - last_frame_mono > 0.12:
                    pose = self._pipeline.update([], dt=dt_empty, auto_center_first_frame=False)
                    fps_val = 0.0
                    led_st = compute_tracking_led_status(
                        [], False, self._cam, self._clip, self._pipeline.tracker.last_pose, self._partial_style
                    )
                    if self._auto_status_leds:
                        try:
                            self._apply_status_leds(led_st.mask, self._led_bright)
                        except Exception:
                            pass
                    with self._lock:
                        self._snapshot["fps"] = 0.0
                        self._snapshot["blobs"] = []
                        self._snapshot["assigned"] = []
                        self._snapshot["reproj_err_px"] = None
                        self._snapshot["pose"] = (
                            None
                            if pose is None
                            else {
                                "yaw": round(pose.yaw_deg, 2),
                                "pitch": round(pose.pitch_deg, 2),
                                "roll": round(pose.roll_deg, 2),
                                "x": round(pose.x_mm, 1),
                                "y": round(pose.y_mm, 1),
                                "z": round(pose.z_mm, 1),
                                "raw_yaw": round(pose.raw_yaw_deg, 2),
                                "raw_pitch": round(pose.raw_pitch_deg, 2),
                                "raw_roll": round(pose.raw_roll_deg, 2),
                                "raw_x": round(pose.raw_x_mm, 1),
                                "raw_y": round(pose.raw_y_mm, 1),
                                "raw_z": round(pose.raw_z_mm, 1),
                                "valid": pose.tracking_valid,
                                "occluded": pose.occluded_frames,
                                "occluded_sec": round(pose.occluded_sec, 2),
                                "hold_left": (
                                    round(pose.hold_remaining_sec, 2)
                                    if math.isfinite(pose.hold_remaining_sec)
                                    else None
                                ),
                                "reacquiring": pose.reacquiring,
                                "reacquire_sec": round(pose.reacquire_sec, 2),
                                "reacquire_target": round(pose.reacquire_target_sec, 2),
                            }
                        )
                        self._snapshot["led_status"] = (
                            led_st.label
                            if self._auto_status_leds
                            else ("Disabled (Off)" if self._manual_led_mask == 0 else f"Manual 0x{self._manual_led_mask:02x}")
                        )
                continue

            last_frame_mono = now
            last_tick_mono = now
            fps_frames += 1
            if now - fps_t0 >= 0.4:
                fps_val = fps_frames / (now - fps_t0)
                fps_t0 = now
                fps_frames = 0

            if last_ts_us is not None and frame.timestamp_us > last_ts_us:
                dt = max(1e-4, min((frame.timestamp_us - last_ts_us) * 1e-6, 0.25))
            else:
                dt = 1.0 / 120.0
            last_ts_us = frame.timestamp_us

            pose = self._pipeline.update(frame.blobs, dt=dt, auto_center_first_frame=True)
            lp = self._pipeline.tracker.last_pose
            is_locked_now = bool(pose is not None and (pose.tracking_valid or pose.reacquiring))
            led_st = compute_tracking_led_status(
                frame.blobs,
                is_locked_now,
                self._cam,
                self._clip,
                lp,
                self._partial_style,
            )
            if self._auto_status_leds:
                try:
                    self._apply_status_leds(led_st.mask, self._led_bright)
                except Exception:
                    pass
            assigned_list: List[Dict[str, float]] = []
            reproj: Optional[float] = None
            if is_locked_now and lp is not None:
                assigned_list = [{"u": b.u, "v": b.v} for b in lp.assigned_blobs]
                reproj = lp.reproj_err_px

            with self._lock:
                self._snapshot["state"] = "streaming"
                self._snapshot["error"] = None
                self._snapshot["fps"] = round(fps_val, 1)
                self._snapshot["reconnects"] = reconnects
                self._snapshot["led_status"] = (
                    led_st.label
                    if self._auto_status_leds
                    else ("Disabled (Off)" if self._manual_led_mask == 0 else f"Manual 0x{self._manual_led_mask:02x}")
                )
                self._snapshot["blobs"] = [
                    {"u": round(b.u, 2), "v": round(b.v, 2), "area": round(b.area, 1)}
                    for b in frame.blobs
                ]
                self._snapshot["assigned"] = assigned_list
                self._snapshot["reproj_err_px"] = reproj
                self._snapshot["pose"] = (
                    None
                    if pose is None
                    else {
                        "yaw": round(pose.yaw_deg, 2),
                        "pitch": round(pose.pitch_deg, 2),
                        "roll": round(pose.roll_deg, 2),
                        "x": round(pose.x_mm, 1),
                        "y": round(pose.y_mm, 1),
                        "z": round(pose.z_mm, 1),
                        "raw_yaw": round(pose.raw_yaw_deg, 2),
                        "raw_pitch": round(pose.raw_pitch_deg, 2),
                        "raw_roll": round(pose.raw_roll_deg, 2),
                        "raw_x": round(pose.raw_x_mm, 1),
                        "raw_y": round(pose.raw_y_mm, 1),
                        "raw_z": round(pose.raw_z_mm, 1),
                        "valid": pose.tracking_valid,
                        "occluded": pose.occluded_frames,
                        "occluded_sec": round(pose.occluded_sec, 2),
                        "hold_left": (
                            round(pose.hold_remaining_sec, 2)
                            if math.isfinite(pose.hold_remaining_sec)
                            else None
                        ),
                        "reacquiring": pose.reacquiring,
                        "reacquire_sec": round(pose.reacquire_sec, 2),
                        "reacquire_target": round(pose.reacquire_target_sec, 2),
                    }
                )

        self._close_active_source(opened)


def make_handler(backend: TrackerBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # keep console clean

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/profiles":
                body = json.dumps(backend.get_profiles_payload()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    while not backend._stop_evt.is_set():
                        payload = json.dumps(backend.snapshot())
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(1.0 / 60.0)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                data = {}

            if self.path == "/api/recenter":
                backend.request_recenter()
                resp = b'{"ok":true}'
            elif self.path == "/api/power":
                backend.request_power(bool(data.get("active", True)))
                resp = b'{"ok":true}'
            elif self.path == "/api/source":
                backend.request_source(str(data.get("source", "trackir")))
                resp = b'{"ok":true}'
            elif self.path == "/api/config":
                backend.update_config(data)
                resp = b'{"ok":true}'
            elif self.path == "/api/profiles":
                resp = json.dumps(backend.handle_profile_action(data)).encode("utf-8")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run TrackIR 5 macOS Live 2D IR & 6DoF Web Visualizer."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765)")
    parser.add_argument(
        "--source",
        choices=["trackir", "xreal"],
        default="trackir",
        help="Initial tracking source: 'trackir' (TrackIR 5 6DoF IR) or 'xreal' (XREAL xbx 3DoF IMU)",
    )
    parser.add_argument("--threshold", type=int, default=None)
    parser.add_argument("--exposure", type=int, default=None)
    parser.add_argument("--ir", type=int, default=None)
    parser.add_argument("--camera-pitch", type=float, default=None)
    parser.add_argument(
        "--smoothing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable One-Euro smoothing (default: from config/trackir5_model.json)",
    )
    parser.add_argument(
        "--status-leds",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable smart side status LEDs (default: from config/trackir5_model.json)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    backend = TrackerBackend(
        source=args.source,
        threshold_override=args.threshold,
        exposure_override=args.exposure,
        ir_override=args.ir,
        camera_pitch_override=args.camera_pitch,
        smoothing_override=args.smoothing,
        status_leds_override=args.status_leds,
        verbose=args.verbose,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    server.daemon_threads = True

    def _shutdown(*_args: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    atexit.register(backend.stop)

    backend.start()
    print(f"TrackIR 5 Visualizer running at http://{args.host}:{args.port}  (Ctrl-C to stop & turn IR LEDs off)", flush=True)
    try:
        server.serve_forever()
    finally:
        backend.stop()
        server.server_close()
        print("Visualizer stopped cleanly (IR LEDs OFF).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
