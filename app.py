"""Single-page Streamlit Plot Digitizer web application.

Supports PNG, JPG/JPEG, GIF, and TIFF/TIF images (color and greyscale),
2D affine calibration for slightly rotated or skewed scans across Linear,
Semi-Log, and Log-Log axes, multi-dataset digitizing with colorblind-friendly
high-contrast overlays, precision zoom/pan + 4x magnifier loupe, real-time
bidirectional table editing, live Plotly verification with curve fitting, and
strictly formatted multi-dataset CSV export.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

# ---------------------------------------------------------------------------
# Constants & Styling
# ---------------------------------------------------------------------------

SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff"]
MAX_IMAGE_DIM = 2400

# Colorblind-friendly palette (Okabe-Ito + Tol muted/high-contrast extensions)
PALETTE: list[str] = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#882255",  # Wine
    "#44AA99",  # Teal
    "#F0E442",  # Yellow
    "#AA4499",  # Purple
]

APP_CSS = """
<style>
.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
}
.pd-stepper {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.6rem;
    margin: 0.4rem 0 0.85rem 0;
}
.pd-step {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.55rem 0.8rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.25);
    background: rgba(128, 128, 128, 0.05);
    font-size: 0.88rem;
    line-height: 1.2;
}
.pd-step.active {
    border-color: #0072B2;
    background: rgba(0, 114, 178, 0.10);
    font-weight: 600;
}
.pd-step.done {
    border-color: #009E73;
    background: rgba(0, 158, 115, 0.09);
}
.pd-step-num {
    width: 22px;
    height: 22px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.76rem;
    font-weight: 700;
    flex-shrink: 0;
    background: rgba(128, 128, 128, 0.22);
}
.pd-step.active .pd-step-num {
    background: #0072B2;
    color: #ffffff;
}
.pd-step.done .pd-step-num {
    background: #009E73;
    color: #ffffff;
}
.pd-prompt {
    padding: 0.68rem 1rem;
    border-radius: 10px;
    border-left: 4px solid #0072B2;
    background: rgba(0, 114, 178, 0.08);
    margin-bottom: 0.65rem;
    font-size: 0.94rem;
}
.pd-prompt.ready {
    border-left-color: #009E73;
    background: rgba(0, 158, 115, 0.09);
}
.pd-prompt.warn {
    border-left-color: #D55E00;
    background: rgba(213, 94, 0, 0.10);
}
.pd-cal-badges {
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
    margin: 0.25rem 0 0.5rem 0;
}
.pd-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    border: 1px solid rgba(128, 128, 128, 0.28);
    background: rgba(128, 128, 128, 0.07);
}
.pd-badge.set {
    border-color: #009E73;
    background: rgba(0, 158, 115, 0.12);
}
.pd-badge.target {
    border-color: #0072B2;
    background: rgba(0, 114, 178, 0.14);
    font-weight: 600;
}
.pd-swatch {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 999px;
    border: 1.5px solid rgba(0, 0, 0, 0.35);
    vertical-align: middle;
    margin-right: 0.35rem;
}
.pd-fit-card {
    padding: 0.65rem 0.9rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.25);
    background: rgba(128, 128, 128, 0.05);
    margin-top: 0.45rem;
    font-size: 0.88rem;
}
.pd-empty-card {
    padding: 2rem 1.8rem;
    border-radius: 14px;
    border: 1.5px dashed rgba(128, 128, 128, 0.38);
    background: rgba(128, 128, 128, 0.04);
    text-align: center;
    margin: 1rem 0;
}
.pd-empty-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 0.75rem;
    margin-top: 1.25rem;
    text-align: left;
}
.pd-empty-step {
    padding: 0.8rem 0.95rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.04);
    font-size: 0.86rem;
}
</style>
"""

# ---------------------------------------------------------------------------
# Custom Interactive Canvas Component (st.components.v2)
# ---------------------------------------------------------------------------

CANVAS_HTML = """
<div class="pd-wrap">
  <div class="pd-toolbar">
    <div class="pd-tool-group">
      <button type="button" class="pd-btn" data-role="tool-click" title="Click points (Left-drag >5px or Shift+drag also pans)">⊕ Click</button>
      <button type="button" class="pd-btn" data-role="tool-pan" title="Drag to pan image">✋ Pan</button>
    </div>
    <div class="pd-tool-group">
      <button type="button" class="pd-btn" data-role="zoom-out" title="Zoom out">−</button>
      <input type="range" class="pd-slider" data-role="zoom-slider" min="100" max="1000" step="10" value="100" title="Zoom level">
      <button type="button" class="pd-btn" data-role="zoom-in" title="Zoom in">+</button>
      <span class="pd-zoom-label" data-role="zoom-label">100%</span>
      <button type="button" class="pd-btn" data-role="zoom-fit" title="Reset view to fit">Fit</button>
    </div>
    <div class="pd-tool-group">
      <button type="button" class="pd-btn active" data-role="loupe-toggle" title="Toggle 4x precision magnifier">🔍 Loupe</button>
    </div>
    <div class="pd-hud" data-role="hud">Move cursor over plot</div>
  </div>
  <div class="pd-stage" data-role="stage">
    <canvas class="pd-canvas" data-role="canvas"></canvas>
    <div class="pd-hint">Scroll to zoom • Drag or Pan tool to pan • Click to place point</div>
  </div>
</div>
"""

CANVAS_CSS = """
* {
  box-sizing: border-box;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.pd-wrap {
  width: 100%;
  border: 1px solid rgba(128, 128, 128, 0.28);
  border-radius: 10px;
  overflow: hidden;
  background: #14171c;
  user-select: none;
}
.pd-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  background: #1d2129;
  border-bottom: 1px solid rgba(255, 255, 255, 0.10);
  color: #e6edf3;
  font-size: 12.5px;
}
.pd-tool-group {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding-right: 8px;
  border-right: 1px solid rgba(255, 255, 255, 0.12);
}
.pd-tool-group:last-of-type {
  border-right: none;
}
.pd-btn {
  appearance: none;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.06);
  color: #e6edf3;
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease;
}
.pd-btn:hover {
  background: rgba(255, 255, 255, 0.14);
}
.pd-btn.active {
  background: #0072B2;
  border-color: #38a3e0;
  color: #ffffff;
}
.pd-slider {
  width: 88px;
  accent-color: #38a3e0;
  cursor: pointer;
}
.pd-zoom-label {
  min-width: 44px;
  text-align: right;
  font-variant-numeric: tabular-nums;
  color: #b8c2cc;
  font-size: 12px;
}
.pd-hud {
  margin-left: auto;
  padding: 3px 9px;
  border-radius: 6px;
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid rgba(255, 255, 255, 0.10);
  color: #dce4ec;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.pd-stage {
  position: relative;
  width: 100%;
  height: 540px;
  background: #101317;
  overflow: hidden;
}
.pd-canvas {
  display: block;
  width: 100%;
  height: 100%;
  touch-action: none;
}
.pd-hint {
  position: absolute;
  left: 10px;
  bottom: 8px;
  padding: 3px 8px;
  border-radius: 6px;
  background: rgba(16, 19, 23, 0.72);
  color: rgba(230, 237, 243, 0.78);
  font-size: 11px;
  pointer-events: none;
}
"""

CANVAS_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data || !data.imageB64) {
    return;
  }

  const stage = parentElement.querySelector('[data-role="stage"]');
  const canvas = parentElement.querySelector('[data-role="canvas"]');
  const hud = parentElement.querySelector('[data-role="hud"]');
  const btnClick = parentElement.querySelector('[data-role="tool-click"]');
  const btnPan = parentElement.querySelector('[data-role="tool-pan"]');
  const btnZoomOut = parentElement.querySelector('[data-role="zoom-out"]');
  const btnZoomIn = parentElement.querySelector('[data-role="zoom-in"]');
  const btnZoomFit = parentElement.querySelector('[data-role="zoom-fit"]');
  const btnLoupe = parentElement.querySelector('[data-role="loupe-toggle"]');
  const zoomSlider = parentElement.querySelector('[data-role="zoom-slider"]');
  const zoomLabel = parentElement.querySelector('[data-role="zoom-label"]');

  if (!stage || !canvas) return;
  const ctx = canvas.getContext('2d');

  // Persistent caches across Streamlit reruns (prevent flicker & preserve zoom/pan)
  window.__pdViewCache = window.__pdViewCache || {};
  window.__pdImgCache = window.__pdImgCache || {};

  const imageId = data.imageId;
  let view = window.__pdViewCache[imageId];
  if (!view) {
    view = {
      zoom: 1.0,
      panX: 0.0,
      panY: 0.0,
      tool: 'click',
      loupeOn: true,
      clickSeq: 0,
      initialized: false,
      hoverCssX: null,
      hoverCssY: null,
    };
    window.__pdViewCache[imageId] = view;
  }

  // Prune stale image cache entries
  for (const k of Object.keys(window.__pdImgCache)) {
    if (k !== imageId) delete window.__pdImgCache[k];
  }

  let imgEntry = window.__pdImgCache[imageId];
  if (!imgEntry) {
    const img = new Image();
    imgEntry = { img, loaded: false };
    window.__pdImgCache[imageId] = imgEntry;
    img.onload = () => {
      imgEntry.loaded = true;
      fitToStageIfNeeded();
      draw();
    };
    img.src = 'data:image/png;base64,' + data.imageB64;
  }

  let isDragging = false;
  let dragMoved = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let panStartX = 0;
  let panStartY = 0;
  let dragButton = 0;
  let spaceHeld = false;

  function getStageSize() {
    const rect = stage.getBoundingClientRect();
    return {
      w: Math.max(300, rect.width || 800),
      h: Math.max(260, rect.height || 540),
    };
  }

  function getBaseFit() {
    const { w, h } = getStageSize();
    const iw = data.imageWidth || (imgEntry.img ? imgEntry.img.naturalWidth : 1) || 1;
    const ih = data.imageHeight || (imgEntry.img ? imgEntry.img.naturalHeight : 1) || 1;
    const pad = 16;
    const fitScale = Math.min((w - pad * 2) / iw, (h - pad * 2) / ih);
    const baseW = iw * fitScale;
    const baseH = ih * fitScale;
    return {
      w,
      h,
      iw,
      ih,
      fitScale,
      baseX: (w - baseW) / 2,
      baseY: (h - baseH) / 2,
    };
  }

  function fitToStageIfNeeded(force = false) {
    if (!view.initialized || force) {
      view.zoom = 1.0;
      view.panX = 0.0;
      view.panY = 0.0;
      view.initialized = true;
    }
  }

  function effectiveTransform() {
    const fit = getBaseFit();
    const totalScale = fit.fitScale * view.zoom;
    const cx = fit.w / 2;
    const cy = fit.h / 2;
    // Image pixel (px, py) -> canvas CSS (sx, sy)
    // sx = cx + (fit.baseX + px * fit.fitScale - cx) * view.zoom + view.panX
    //    = originX + px * totalScale
    const originX = cx + (fit.baseX - cx) * view.zoom + view.panX;
    const originY = cy + (fit.baseY - cy) * view.zoom + view.panY;
    return { ...fit, totalScale, originX, originY };
  }

  function cssToImage(cssX, cssY) {
    const t = effectiveTransform();
    return {
      px: (cssX - t.originX) / t.totalScale,
      py: (cssY - t.originY) / t.totalScale,
      t,
    };
  }

  function imageToCss(px, py, t) {
    return {
      x: t.originX + px * t.totalScale,
      y: t.originY + py * t.totalScale,
    };
  }

  function setZoomAround(newZoom, anchorCssX, anchorCssY) {
    const clamped = Math.max(1.0, Math.min(10.0, newZoom));
    const before = cssToImage(anchorCssX, anchorCssY);
    view.zoom = clamped;
    const fit = getBaseFit();
    const totalScale = fit.fitScale * view.zoom;
    const cx = fit.w / 2;
    const cy = fit.h / 2;
    const targetOriginX = anchorCssX - before.px * totalScale;
    const targetOriginY = anchorCssY - before.py * totalScale;
    view.panX = targetOriginX - (cx + (fit.baseX - cx) * view.zoom);
    view.panY = targetOriginY - (cy + (fit.baseY - cy) * view.zoom);
    if (clamped === 1.0 && Math.abs(view.panX) < 1 && Math.abs(view.panY) < 1) {
      view.panX = 0;
      view.panY = 0;
    }
    syncToolbar();
    draw();
  }

  function syncToolbar() {
    const pct = Math.round(view.zoom * 100);
    if (zoomSlider) zoomSlider.value = String(pct);
    if (zoomLabel) zoomLabel.textContent = pct + '%';
    if (btnClick) btnClick.classList.toggle('active', view.tool === 'click');
    if (btnPan) btnPan.classList.toggle('active', view.tool === 'pan');
    if (btnLoupe) btnLoupe.classList.toggle('active', view.loupeOn);
    canvas.style.cursor = (view.tool === 'pan' || spaceHeld) ? (isDragging ? 'grabbing' : 'grab') : 'crosshair';
  }

  function pixelToDataJS(px, py) {
    const cal = data.cal;
    if (!cal || !cal.isValid) return null;
    const p0 = cal.p0, p1 = cal.p1, p2 = cal.p2;
    if (!p0 || !p1 || !p2) return null;
    const ex0 = p1.px - p0.px, ex1 = p1.py - p0.py;
    const ey0 = p2.px - p0.px, ey1 = p2.py - p0.py;
    const det = ex0 * ey1 - ey0 * ex1;
    if (Math.abs(det) < 1e-9) return null;
    const dx = px - p0.px;
    const dy = py - p0.py;
    const alpha = (dx * ey1 - dy * ey0) / det;
    const beta = (ex0 * dy - ex1 * dx) / det;

    let xVal, yVal;
    if (cal.xScale === 'Log') {
      const lx0 = Math.log10(cal.x0);
      const lx1 = Math.log10(cal.x1);
      const expX = Math.max(-300, Math.min(300, lx0 + alpha * (lx1 - lx0)));
      xVal = Math.pow(10, expX);
    } else {
      xVal = cal.x0 + alpha * (cal.x1 - cal.x0);
    }

    if (cal.yScale === 'Log') {
      const ly0 = Math.log10(cal.y0);
      const ly1 = Math.log10(cal.y1);
      const expY = Math.max(-300, Math.min(300, ly0 + beta * (ly1 - ly0)));
      yVal = Math.pow(10, expY);
    } else {
      yVal = cal.y0 + beta * (cal.y1 - cal.y0);
    }
    return { x: xVal, y: yVal };
  }

  function fmtNum(v) {
    if (!Number.isFinite(v)) return 'NaN';
    const av = Math.abs(v);
    if (av !== 0 && (av >= 1e5 || av < 1e-3)) return v.toExponential(3);
    return Number(v.toPrecision(5)).toString();
  }

  function updateHud(px, py) {
    if (!hud) return;
    if (px === null || py === null || px < 0 || py < 0 || px > data.imageWidth || py > data.imageHeight) {
      hud.textContent = 'Move cursor over plot';
      return;
    }
    const mapped = pixelToDataJS(px, py);
    if (mapped) {
      hud.textContent = `x: ${fmtNum(mapped.x)}  y: ${fmtNum(mapped.y)}   (px ${Math.round(px)}, ${Math.round(py)})`;
    } else {
      hud.textContent = `px: (${px.toFixed(1)}, ${py.toFixed(1)})`;
    }
  }

  function drawCrossMarker(c, x, y, color, label, isActiveTarget) {
    c.save();
    // Outer halo
    c.strokeStyle = '#ffffff';
    c.lineWidth = 4;
    c.beginPath();
    c.moveTo(x - 9, y); c.lineTo(x + 9, y);
    c.moveTo(x, y - 9); c.lineTo(x, y + 9);
    c.stroke();

    // Inner colored cross
    c.strokeStyle = color;
    c.lineWidth = 2.2;
    c.beginPath();
    c.moveTo(x - 8, y); c.lineTo(x + 8, y);
    c.moveTo(x, y - 8); c.lineTo(x, y + 8);
    c.stroke();

    // Center dot
    c.fillStyle = color;
    c.beginPath();
    c.arc(x, y, 3.2, 0, Math.PI * 2);
    c.fill();

    // Label pill
    c.font = 'bold 11px system-ui, sans-serif';
    const tw = c.measureText(label).width;
    const lx = x + 10;
    const ly = y - 10;
    c.fillStyle = isActiveTarget ? color : 'rgba(17, 20, 26, 0.88)';
    c.strokeStyle = '#ffffff';
    c.lineWidth = 1.2;
    c.beginPath();
    c.roundRect(lx - 3, ly - 11, tw + 8, 16, 4);
    c.fill();
    c.stroke();

    c.fillStyle = '#ffffff';
    c.fillText(label, lx + 1, ly + 1);
    c.restore();
  }

  function drawScene(c, t, scaleFactorForDots = 1) {
    // Draw image
    if (imgEntry.loaded) {
      c.imageSmoothingEnabled = true;
      c.drawImage(imgEntry.img, t.originX, t.originY, t.iw * t.totalScale, t.ih * t.totalScale);
    }

    const cal = data.cal || {};
    const p0 = cal.p0, p1 = cal.p1, p2 = cal.p2;

    // Calibration guide lines
    if (p0 && (p1 || p2)) {
      const c0 = imageToCss(p0.px, p0.py, t);
      c.save();
      c.setLineDash([6, 4]);
      c.lineWidth = 2;
      if (p1) {
        const c1 = imageToCss(p1.px, p1.py, t);
        // Subtle extended ray along X basis
        c.strokeStyle = 'rgba(213, 94, 0, 0.35)';
        c.beginPath();
        c.moveTo(c0.x - (c1.x - c0.x) * 0.2, c0.y - (c1.y - c0.y) * 0.2);
        c.lineTo(c0.x + (c1.x - c0.x) * 1.4, c0.y + (c1.y - c0.y) * 1.4);
        c.stroke();

        c.strokeStyle = '#D55E00';
        c.beginPath();
        c.moveTo(c0.x, c0.y);
        c.lineTo(c1.x, c1.y);
        c.stroke();
      }
      if (p2) {
        const c2 = imageToCss(p2.px, p2.py, t);
        c.strokeStyle = 'rgba(0, 158, 115, 0.35)';
        c.beginPath();
        c.moveTo(c0.x - (c2.x - c0.x) * 0.2, c0.y - (c2.y - c0.y) * 0.2);
        c.lineTo(c0.x + (c2.x - c0.x) * 1.4, c0.y + (c2.y - c0.y) * 1.4);
        c.stroke();

        c.strokeStyle = '#009E73';
        c.beginPath();
        c.moveTo(c0.x, c0.y);
        c.lineTo(c2.x, c2.y);
        c.stroke();
      }
      c.restore();
    }

    // Dataset lines & points
    const datasets = data.datasets || [];
    for (const ds of datasets) {
      const pts = ds.points || [];
      if (!pts.length) continue;
      const isActive = ds.id === data.activeDatasetId && data.mode === 'digitize';

      if (data.connectPoints && pts.length > 1) {
        c.save();
        c.strokeStyle = ds.color;
        c.globalAlpha = isActive ? 0.72 : 0.45;
        c.lineWidth = isActive ? 2.0 : 1.5;
        c.beginPath();
        pts.forEach((pt, idx) => {
          const pos = imageToCss(pt.px, pt.py, t);
          if (idx === 0) c.moveTo(pos.x, pos.y);
          else c.lineTo(pos.x, pos.y);
        });
        c.stroke();
        c.restore();
      }

      pts.forEach((pt, idx) => {
        const pos = imageToCss(pt.px, pt.py, t);
        const r = (isActive ? 5.6 : 4.6) * scaleFactorForDots;
        c.save();
        // Dual-contrast outline (dark + white halo) for visibility on any background
        c.beginPath();
        c.arc(pos.x, pos.y, r + 2.2, 0, Math.PI * 2);
        c.fillStyle = '#ffffff';
        c.fill();

        c.beginPath();
        c.arc(pos.x, pos.y, r + 0.9, 0, Math.PI * 2);
        c.fillStyle = '#11141a';
        c.fill();

        c.beginPath();
        c.arc(pos.x, pos.y, r - 0.3, 0, Math.PI * 2);
        c.fillStyle = ds.color;
        c.fill();

        if (data.showPointNumbers && scaleFactorForDots === 1) {
          c.font = 'bold 10px system-ui, sans-serif';
          const numText = String(idx + 1);
          c.lineWidth = 2.5;
          c.strokeStyle = '#ffffff';
          c.strokeText(numText, pos.x + r + 3, pos.y - r + 2);
          c.fillStyle = '#11141a';
          c.fillText(numText, pos.x + r + 3, pos.y - r + 2);
        }
        c.restore();
      });
    }

    // Calibration markers on top
    if (p0) {
      const c0 = imageToCss(p0.px, p0.py, t);
      drawCrossMarker(c, c0.x, c0.y, '#0072B2', 'P0 (Origin)', data.activeCalTarget === 'p0');
    }
    if (p1) {
      const c1 = imageToCss(p1.px, p1.py, t);
      drawCrossMarker(c, c1.x, c1.y, '#D55E00', 'P1 (X)', data.activeCalTarget === 'p1');
    }
    if (p2) {
      const c2 = imageToCss(p2.px, p2.py, t);
      drawCrossMarker(c, c2.x, c2.y, '#009E73', 'P2 (Y)', data.activeCalTarget === 'p2');
    }
  }

  function drawLoupe(t) {
    if (!view.loupeOn || view.hoverCssX === null || view.hoverCssY === null || !imgEntry.loaded) {
      return;
    }
    const hx = view.hoverCssX;
    const hy = view.hoverCssY;
    const { px, py } = cssToImage(hx, hy);
    if (px < 0 || py < 0 || px > t.iw || py > t.ih) return;

    const radius = 64;
    const margin = 14;
    const mag = 4.0;
    // Default top-right; flip to top-left if cursor is near top-right
    let lx = t.w - radius - margin;
    const ly = radius + margin;
    if (hx > t.w - radius * 2.5 && hy < radius * 2.6) {
      lx = radius + margin;
    }

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, radius, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.clip();

    // Render magnified region centered on (px, py)
    const loupeScale = t.totalScale * mag;
    const loupeTransform = {
      ...t,
      totalScale: loupeScale,
      originX: lx - px * loupeScale,
      originY: ly - py * loupeScale,
    };
    drawScene(ctx, loupeTransform, 0.85);

    // Precision crosshair inside loupe
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(lx - 18, ly); ctx.lineTo(lx - 4, ly);
    ctx.moveTo(lx + 4, ly); ctx.lineTo(lx + 18, ly);
    ctx.moveTo(lx, ly - 18); ctx.lineTo(lx, ly - 4);
    ctx.moveTo(lx, ly + 4); ctx.lineTo(lx, ly + 18);
    ctx.stroke();

    ctx.strokeStyle = '#d92b2b';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(lx - 18, ly); ctx.lineTo(lx - 4, ly);
    ctx.moveTo(lx + 4, ly); ctx.lineTo(lx + 18, ly);
    ctx.moveTo(lx, ly - 18); ctx.lineTo(lx, ly - 4);
    ctx.moveTo(lx, ly + 4); ctx.lineTo(lx, ly + 18);
    ctx.stroke();

    ctx.restore();

    // Loupe border ring + 4x badge
    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, radius, 0, Math.PI * 2);
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.font = 'bold 10px system-ui, sans-serif';
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.beginPath();
    ctx.roundRect(lx - 15, ly + radius - 17, 30, 14, 5);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.fillText('4×', lx, ly + radius - 6.5);
    ctx.restore();
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const { w, h } = getStageSize();
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Subtle checkerboard/slate background
    ctx.fillStyle = '#12161c';
    ctx.fillRect(0, 0, w, h);

    const t = effectiveTransform();
    drawScene(ctx, t, 1.0);
    drawLoupe(t);
  }

  // Event handlers
  function getCssCoords(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }

  const onMouseDown = (e) => {
    const { x, y } = getCssCoords(e);
    isDragging = true;
    dragMoved = false;
    dragStartX = x;
    dragStartY = y;
    panStartX = view.panX;
    panStartY = view.panY;
    dragButton = e.button;
    syncToolbar();
  };

  const onMouseMove = (e) => {
    const { x, y } = getCssCoords(e);
    view.hoverCssX = x;
    view.hoverCssY = y;

    if (isDragging) {
      const dx = x - dragStartX;
      const dy = y - dragStartY;
      if (Math.hypot(dx, dy) > 5) {
        dragMoved = true;
      }
      if (dragMoved || view.tool === 'pan' || dragButton === 1 || e.shiftKey || spaceHeld) {
        view.panX = panStartX + dx;
        view.panY = panStartY + dy;
      }
    }

    const { px, py } = cssToImage(x, y);
    updateHud(px, py);
    draw();
  };

  const onMouseUp = (e) => {
    if (!isDragging) return;
    const wasClick = !dragMoved && dragButton === 0 && view.tool === 'click' && !e.shiftKey && !spaceHeld;
    isDragging = false;
    syncToolbar();

    if (wasClick && imgEntry.loaded) {
      const { x, y } = getCssCoords(e);
      const { px, py, t } = cssToImage(x, y);
      if (px >= 0 && py >= 0 && px <= t.iw && py <= t.ih) {
        view.clickSeq += 1;
        setTriggerValue('click', {
          px: Number(px.toFixed(3)),
          py: Number(py.toFixed(3)),
          seq: view.clickSeq,
        });
      }
    }
  };

  const onMouseLeave = () => {
    isDragging = false;
    view.hoverCssX = null;
    view.hoverCssY = null;
    updateHud(null, null);
    syncToolbar();
    draw();
  };

  const onWheel = (e) => {
    e.preventDefault();
    const { x, y } = getCssCoords(e);
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    setZoomAround(view.zoom * factor, x, y);
  };

  const onKeyDown = (e) => {
    if (e.code === 'Space' && !spaceHeld) {
      spaceHeld = true;
      syncToolbar();
    }
  };
  const onKeyUp = (e) => {
    if (e.code === 'Space') {
      spaceHeld = false;
      syncToolbar();
    }
  };

  const onClickTool = () => { view.tool = 'click'; syncToolbar(); };
  const onPanTool = () => { view.tool = 'pan'; syncToolbar(); };
  const onZoomOut = () => {
    const { w, h } = getStageSize();
    setZoomAround(view.zoom / 1.25, w / 2, h / 2);
  };
  const onZoomIn = () => {
    const { w, h } = getStageSize();
    setZoomAround(view.zoom * 1.25, w / 2, h / 2);
  };
  const onZoomFit = () => {
    fitToStageIfNeeded(true);
    syncToolbar();
    draw();
  };
  const onZoomSlide = (e) => {
    const { w, h } = getStageSize();
    setZoomAround(Number(e.target.value) / 100, w / 2, h / 2);
  };
  const onLoupeToggle = () => {
    view.loupeOn = !view.loupeOn;
    syncToolbar();
    draw();
  };

  canvas.addEventListener('mousedown', onMouseDown);
  window.addEventListener('mousemove', onMouseMove);
  window.addEventListener('mouseup', onMouseUp);
  canvas.addEventListener('mouseleave', onMouseLeave);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);

  btnClick?.addEventListener('click', onClickTool);
  btnPan?.addEventListener('click', onPanTool);
  btnZoomOut?.addEventListener('click', onZoomOut);
  btnZoomIn?.addEventListener('click', onZoomIn);
  btnZoomFit?.addEventListener('click', onZoomFit);
  zoomSlider?.addEventListener('input', onZoomSlide);
  btnLoupe?.addEventListener('click', onLoupeToggle);

  let resizeObserver = null;
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => draw());
    resizeObserver.observe(stage);
  }

  fitToStageIfNeeded(false);
  syncToolbar();
  draw();

  return () => {
    canvas.removeEventListener('mousedown', onMouseDown);
    window.removeEventListener('mousemove', onMouseMove);
    window.removeEventListener('mouseup', onMouseUp);
    canvas.removeEventListener('mouseleave', onMouseLeave);
    canvas.removeEventListener('wheel', onWheel);
    window.removeEventListener('keydown', onKeyDown);
    window.removeEventListener('keyup', onKeyUp);

    btnClick?.removeEventListener('click', onClickTool);
    btnPan?.removeEventListener('click', onPanTool);
    btnZoomOut?.removeEventListener('click', onZoomOut);
    btnZoomIn?.removeEventListener('click', onZoomIn);
    btnZoomFit?.removeEventListener('click', onZoomFit);
    zoomSlider?.removeEventListener('input', onZoomSlide);
    btnLoupe?.removeEventListener('click', onLoupeToggle);

    if (resizeObserver) resizeObserver.disconnect();
  };
}
"""

PLOT_CANVAS_COMPONENT = st.components.v2.component(
    "plot_digitizer_canvas",
    html=CANVAS_HTML,
    css=CANVAS_CSS,
    js=CANVAS_JS,
    isolate_styles=True,
)


# ---------------------------------------------------------------------------
# Image Loading & Sample Plot Generation
# ---------------------------------------------------------------------------


def load_image_to_rgb(raw_bytes: bytes) -> tuple[Image.Image, str]:
    """Decode PNG, JPEG, GIF, or TIFF bytes into a clean RGB PIL Image.

    Normalizes 16-bit/float greyscale images, composites transparency onto white,
    respects EXIF orientation, and caps max dimension to keep rendering fast.
    """
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        orig_mode = opened.mode
        try:
            opened.seek(0)
        except EOFError:
            pass

        img = ImageOps.exif_transpose(opened)

        # Normalize high-bit-depth or float greyscale (common in scientific TIFFs)
        if img.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
            arr = np.asarray(img, dtype=np.float64)
            finite_mask = np.isfinite(arr)
            if finite_mask.any():
                vmin = float(arr[finite_mask].min())
                vmax = float(arr[finite_mask].max())
                if vmax > vmin:
                    scaled = (arr - vmin) / (vmax - vmin) * 255.0
                else:
                    scaled = np.zeros_like(arr)
                scaled = np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)
                img = Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8), mode="L")
            else:
                img = Image.new("L", img.size, color=255)

        if img.mode == "P":
            if "transparency" in img.info:
                img = img.convert("RGBA")
            else:
                img = img.convert("RGB")

        if img.mode in ("RGBA", "LA"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")

        if max(img.size) > MAX_IMAGE_DIM:
            resampling = Image.Resampling.LANCZOS
            img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), resampling)

        return img, orig_mode


def check_is_likely_graph(rgb_img: Image.Image) -> tuple[bool, str]:
    """Heuristically check whether an image looks like a 2D plot/chart.

    Checks for axis-aligned straight edges (across small scan rotations)
    paired with a dominant background or low color spread, so natural photos,
    portraits, and blank images are flagged without blocking legitimate scans.
    """
    w, h = rgb_img.size
    if min(w, h) < 40:
        return False, "Image is too small to contain a readable graph."

    small = rgb_img.copy()
    small.thumbnail((320, 320), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float64)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    std = float(np.std(gray))
    dyn_range = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    if std < 3.0 or dyn_range < 10.0:
        return False, "Image appears blank or nearly uniform."

    # Dominant background luminance fraction (3 consecutive bins out of 32)
    hist, _ = np.histogram(gray, bins=32, range=(0.0, 256.0))
    total_px = float(gray.size)
    if len(hist) >= 3:
        bg_fraction = float(np.max(np.convolve(hist, np.ones(3), mode="valid")) / total_px)
    else:
        bg_fraction = 1.0

    # Flat / low-gradient region fraction
    grad = np.abs(np.diff(gray, axis=0))[:, :-1] + np.abs(np.diff(gray, axis=1))[:-1, :]
    flat_fraction = float(np.mean(grad < 12.0))

    # Quantized RGB color spread (8x8x8 bins with >=0.25% of pixels)
    quant = (arr.astype(np.int32) // 32)
    bins = quant[:, :, 0] * 64 + quant[:, :, 1] * 8 + quant[:, :, 2]
    _, counts = np.unique(bins, return_counts=True)
    color_buckets = int(np.sum(counts >= 0.0025 * total_px))

    # Axis-aligned straight edge score across small rotation angles
    gray_u8 = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    border_fill = int(np.median(gray))
    thresh = max(18.0, 0.14 * dyn_range)
    best_h, med_h = 0.0, 0.0
    best_v, med_v = 0.0, 0.0

    for angle in (-8, -4, 0, 4, 8):
        if angle == 0:
            rot = gray
        else:
            rot_im = gray_u8.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=border_fill)
            rot = np.asarray(rot_im, dtype=np.float64)

        rh, rw = rot.shape
        my = max(4, int(0.04 * rh))
        mx = max(4, int(0.04 * rw))
        sub = rot[my : rh - my, mx : rw - mx]
        if sub.shape[0] < 12 or sub.shape[1] < 12:
            continue

        row_dens = np.mean(np.abs(np.diff(sub, axis=0)) > thresh, axis=1)
        col_dens = np.mean(np.abs(np.diff(sub, axis=1)) > thresh, axis=0)
        cur_h = float(np.max(row_dens))
        cur_v = float(np.max(col_dens))
        if cur_h > best_h:
            best_h = cur_h
            med_h = float(np.median(row_dens))
        if cur_v > best_v:
            best_v = cur_v
            med_v = float(np.median(col_dens))

    h_contrast = best_h - med_h
    v_contrast = best_v - med_v

    if (h_contrast >= 0.20 and v_contrast >= 0.20) and (bg_fraction >= 0.28 or flat_fraction >= 0.42):
        return True, ""
    if bg_fraction >= 0.55 and flat_fraction >= 0.40 and color_buckets <= 32 and (h_contrast >= 0.18 or v_contrast >= 0.18):
        return True, ""

    return False, "No clear graph axes or plot structure detected in this image."


@st.cache_data(show_spinner=False)
def encode_image_b64(image_hash: str, raw_bytes: bytes) -> tuple[str, int, int, str, bool, str]:
    """Load, normalize to RGB PNG, check if it looks like a graph, and base64-encode."""
    del image_hash  # cache key
    rgb_img, orig_mode = load_image_to_rgb(raw_bytes)
    is_graph, graph_reason = check_is_likely_graph(rgb_img)
    buf = io.BytesIO()
    rgb_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    w, h = rgb_img.size
    return b64, w, h, orig_mode, is_graph, graph_reason


@st.cache_data(show_spinner=False)
def generate_sample_plot_bytes() -> bytes:
    """Create a crisp synthetic slightly-rotated scientific plot PNG for testing."""
    w, h = 920, 620
    img = Image.new("RGB", (w, h), (252, 252, 253))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    x0_px, y0_px = 135, 515
    x1_px, y1_px = 820, 95
    plot_w = x1_px - x0_px
    plot_h = y0_px - y1_px

    # Gridlines
    for i in range(6):
        gx = int(x0_px + i * plot_w / 5)
        draw.line([(gx, y1_px), (gx, y0_px)], fill=(226, 231, 238), width=1)
        val = i * 2
        draw.text((gx - 6, y0_px + 12), str(val), fill=(50, 58, 70), font=font)
        draw.line([(gx, y0_px), (gx, y0_px + 6)], fill=(30, 36, 46), width=2)

    for j in range(6):
        gy = int(y0_px - j * plot_h / 5)
        draw.line([(x0_px, gy), (x1_px, gy)], fill=(226, 231, 238), width=1)
        val = j * 20
        draw.text((x0_px - 32, gy - 6), str(val), fill=(50, 58, 70), font=font)
        draw.line([(x0_px - 6, gy), (x0_px, gy)], fill=(30, 36, 46), width=2)

    # Axes box
    draw.rectangle([x0_px, y1_px, x1_px, y0_px], outline=(25, 30, 38), width=2)
    draw.text((435, 560), "Time (s)", fill=(25, 30, 38), font=font)
    draw.text((28, 290), "Signal (mV)", fill=(25, 30, 38), font=font)
    draw.text((315, 42), "Sample Sensor Response (2.5 deg Scan Tilt)", fill=(25, 30, 38), font=font)

    def to_px(xv: float, yv: float) -> tuple[float, float]:
        return x0_px + (xv / 10.0) * plot_w, y0_px - (yv / 100.0) * plot_h

    # Series A: smooth quadratic curve
    xs_a = np.linspace(0.5, 9.5, 11)
    ys_a = 8.0 + 1.1 * xs_a**2 - 1.2 * xs_a
    pts_a = [to_px(float(x), float(y)) for x, y in zip(xs_a, ys_a)]
    draw.line(pts_a, fill=(32, 92, 168), width=3)
    for px, py in pts_a:
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(32, 92, 168), outline=(255, 255, 255))

    # Series B: damped rise
    xs_b = np.linspace(0.5, 9.5, 11)
    ys_b = 76.0 * (1.0 - np.exp(-0.32 * xs_b)) + 4.0
    pts_b = [to_px(float(x), float(y)) for x, y in zip(xs_b, ys_b)]
    draw.line(pts_b, fill=(198, 72, 36), width=3)
    for px, py in pts_b:
        draw.rectangle([px - 5, py - 5, px + 5, py + 5], fill=(198, 72, 36), outline=(255, 255, 255))

    # Slight scan tilt (-2.4 degrees) to demonstrate rotation correction
    tilted = img.rotate(-2.4, resample=Image.Resampling.BICUBIC, fillcolor=(244, 246, 249))
    buf = io.BytesIO()
    tilted.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Calibration & Coordinate Transformation Math
# ---------------------------------------------------------------------------


def default_calibration() -> dict[str, Any]:
    return {
        "p0": None,
        "p1": None,
        "p2": None,
        "x0": 0.0,
        "y0": 0.0,
        "x1": 10.0,
        "y1": 100.0,
        "x_scale": "Linear",
        "y_scale": "Linear",
        "x_label": "x",
        "y_label": "y",
    }


def validate_calibration(cal: dict[str, Any]) -> tuple[bool, str | None, dict[str, float]]:
    """Validate 3-point affine calibration and axis scale settings."""
    p0, p1, p2 = cal.get("p0"), cal.get("p1"), cal.get("p2")
    if not (p0 and p1 and p2):
        missing = [name for name, pt in [("P0 (Origin)", p0), ("P1 (X-axis)", p1), ("P2 (Y-axis)", p2)] if not pt]
        return False, f"Place remaining calibration point(s): {', '.join(missing)}.", {}

    ex0 = float(p1["px"]) - float(p0["px"])
    ex1 = float(p1["py"]) - float(p0["py"])
    ey0 = float(p2["px"]) - float(p0["px"])
    ey1 = float(p2["py"]) - float(p0["py"])
    det = ex0 * ey1 - ey0 * ex1
    if abs(det) < 1e-6:
        return False, "Calibration points P0, P1, and P2 are collinear. Re-pick them to span both axes.", {}

    try:
        x0 = float(cal["x0"])
        y0 = float(cal["y0"])
        x1 = float(cal["x1"])
        y1 = float(cal["y1"])
    except (TypeError, ValueError):
        return False, "Calibration numeric values must be valid numbers.", {}

    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return False, "Calibration numeric values must be finite.", {}

    if x1 == x0:
        return False, "X-axis reference value (x1) must differ from Origin (x0).", {}
    if y1 == y0:
        return False, "Y-axis reference value (y1) must differ from Origin (y0).", {}

    if cal.get("x_scale") == "Log" and (x0 <= 0 or x1 <= 0):
        return False, "Logarithmic X-axis requires x0 > 0 and x1 > 0.", {}
    if cal.get("y_scale") == "Log" and (y0 <= 0 or y1 <= 0):
        return False, "Logarithmic Y-axis requires y0 > 0 and y1 > 0.", {}

    # Standard counterclockwise tilt angle (image Y points downward)
    angle_deg = math.degrees(math.atan2(-ex1, ex0))
    return True, None, {"det": det, "angle_deg": angle_deg}


def pixel_to_data(px: float, py: float, cal: dict[str, Any]) -> tuple[float, float]:
    """Transform image pixel coordinates (px, py) to calibrated plot coordinates (x, y)."""
    p0, p1, p2 = cal["p0"], cal["p1"], cal["p2"]
    ex0 = float(p1["px"]) - float(p0["px"])
    ex1 = float(p1["py"]) - float(p0["py"])
    ey0 = float(p2["px"]) - float(p0["px"])
    ey1 = float(p2["py"]) - float(p0["py"])
    det = ex0 * ey1 - ey0 * ex1
    if abs(det) < 1e-9:
        raise ValueError("Calibration basis is singular.")

    dx = float(px) - float(p0["px"])
    dy = float(py) - float(p0["py"])
    alpha = (dx * ey1 - dy * ey0) / det
    beta = (ex0 * dy - ex1 * dx) / det

    x0, x1 = float(cal["x0"]), float(cal["x1"])
    y0, y1 = float(cal["y0"]), float(cal["y1"])

    if cal.get("x_scale") == "Log":
        lx0, lx1 = math.log10(x0), math.log10(x1)
        exp_x = max(-300.0, min(300.0, lx0 + alpha * (lx1 - lx0)))
        x_val = 10.0**exp_x
    else:
        x_val = x0 + alpha * (x1 - x0)

    if cal.get("y_scale") == "Log":
        ly0, ly1 = math.log10(y0), math.log10(y1)
        exp_y = max(-300.0, min(300.0, ly0 + beta * (ly1 - ly0)))
        y_val = 10.0**exp_y
    else:
        y_val = y0 + beta * (y1 - y0)

    return x_val, y_val


def data_to_pixel(x: float, y: float, cal: dict[str, Any]) -> tuple[float, float]:
    """Inverse transform calibrated plot coordinates (x, y) back to image pixels (px, py)."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Coordinates must be finite numbers.")

    x0, x1 = float(cal["x0"]), float(cal["x1"])
    y0, y1 = float(cal["y0"]), float(cal["y1"])

    if cal.get("x_scale") == "Log":
        if x <= 0:
            raise ValueError("X coordinate must be > 0 when X-axis is Logarithmic.")
        lx0, lx1 = math.log10(x0), math.log10(x1)
        alpha = (math.log10(x) - lx0) / (lx1 - lx0)
    else:
        alpha = (x - x0) / (x1 - x0)

    if cal.get("y_scale") == "Log":
        if y <= 0:
            raise ValueError("Y coordinate must be > 0 when Y-axis is Logarithmic.")
        ly0, ly1 = math.log10(y0), math.log10(y1)
        beta = (math.log10(y) - ly0) / (ly1 - ly0)
    else:
        beta = (y - y0) / (y1 - y0)

    p0, p1, p2 = cal["p0"], cal["p1"], cal["p2"]
    ex0 = float(p1["px"]) - float(p0["px"])
    ex1 = float(p1["py"]) - float(p0["py"])
    ey0 = float(p2["px"]) - float(p0["px"])
    ey1 = float(p2["py"]) - float(p0["py"])

    px = float(p0["px"]) + alpha * ex0 + beta * ey0
    py = float(p0["py"]) + alpha * ex1 + beta * ey1
    return px, py


# ---------------------------------------------------------------------------
# Dataset Helpers, Curve Fitting & CSV Export
# ---------------------------------------------------------------------------


def make_dataset(ds_id: int, name: str, color: str) -> dict[str, Any]:
    return {"id": ds_id, "name": name, "color": color, "points": []}


def next_available_color(datasets: list[dict[str, Any]]) -> str:
    used = {ds["color"] for ds in datasets}
    for color in PALETTE:
        if color not in used:
            return color
    return PALETTE[len(datasets) % len(PALETTE)]


def get_dataset_xy(ds: dict[str, Any], cal: dict[str, Any]) -> list[tuple[float, float]]:
    return [pixel_to_data(pt["px"], pt["py"], cal) for pt in ds["points"]]


def _fmt_coeff(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    av = abs(val)
    if av >= 1e4 or av < 1e-3:
        return f"{val:.3e}"
    return f"{val:.4g}"


def compute_curve_fit(
    xs: np.ndarray,
    ys: np.ndarray,
    model_name: str,
    x_is_log: bool = False,
) -> dict[str, Any]:
    """Fit Linear, Polynomial, Power Law, or Exponential trendline with R^2 & RMSE."""
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[mask]
    ys = ys[mask]

    if len(xs) < 2:
        return {"ok": False, "error": "At least 2 points are required to compute a fit."}
    if np.ptp(xs) == 0:
        return {"ok": False, "error": "Points have identical X values; cannot fit a curve."}

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    if x_is_log and x_min > 0 and x_max > 0:
        x_curve = np.logspace(math.log10(x_min), math.log10(x_max), 200)
    else:
        x_curve = np.linspace(x_min, x_max, 200)

    if model_name.startswith("Linear") or model_name.startswith("Polynomial"):
        deg_map = {
            "Linear": 1,
            "Polynomial (deg 2)": 2,
            "Polynomial (deg 3)": 3,
            "Polynomial (deg 4)": 4,
        }
        deg = deg_map.get(model_name, 1)
        if len(xs) <= deg:
            return {
                "ok": False,
                "error": f"{model_name} requires at least {deg + 1} points (currently {len(xs)}).",
            }
        coeffs = np.polyfit(xs, ys, deg)
        y_pred = np.polyval(coeffs, xs)
        y_curve = np.polyval(coeffs, x_curve)

        terms: list[str] = []
        for idx, c in enumerate(coeffs):
            power = deg - idx
            if abs(c) < 1e-12 and len(coeffs) > 1:
                continue
            c_str = _fmt_coeff(float(c))
            if power == 0:
                terms.append(c_str)
            elif power == 1:
                terms.append(f"{c_str}·x")
            else:
                terms.append(f"{c_str}·x^{power}")
        equation = "y = " + (" + ".join(terms).replace("+ -", "- ") if terms else "0")

    elif model_name.startswith("Power Law"):
        if np.any(xs <= 0) or np.any(ys <= 0):
            return {"ok": False, "error": "Power Law fit requires all X > 0 and Y > 0."}
        lx = np.log(xs)
        ly = np.log(ys)
        b, ln_a = np.polyfit(lx, ly, 1)
        a = float(math.exp(ln_a))
        y_pred = a * np.power(xs, b)
        y_curve = a * np.power(x_curve, b)
        equation = f"y = {_fmt_coeff(a)} · x^({_fmt_coeff(float(b))})"

    elif model_name.startswith("Exponential"):
        if np.any(ys <= 0):
            return {"ok": False, "error": "Exponential fit requires all Y > 0."}
        ly = np.log(ys)
        b, ln_a = np.polyfit(xs, ly, 1)
        a = float(math.exp(ln_a))
        y_pred = a * np.exp(b * xs)
        y_curve = a * np.exp(b * x_curve)
        equation = f"y = {_fmt_coeff(a)} · e^({_fmt_coeff(float(b))}·x)"

    else:
        return {"ok": False, "error": f"Unknown fit model: {model_name}"}

    ss_res = float(np.sum((ys - y_pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
    rmse = math.sqrt(ss_res / len(ys))
    return {
        "ok": True,
        "x_curve": x_curve,
        "y_curve": y_curve,
        "r2": r2,
        "rmse": rmse,
        "equation": equation,
    }


def build_export_csv(datasets: list[dict[str, Any]], cal: dict[str, Any]) -> str:
    """Build CSV strictly formatted as:
    Row 1: Dataset 1,,Dataset 2,,Dataset 3,
    Row 2: x-label,y-label,x-label,y-label,x-label,y-label
    Row 3+: x,y values aligned per dataset, with empty cells for shorter datasets.
    """
    non_empty = [ds for ds in datasets if ds["points"]]
    if not non_empty:
        return ""

    x_label = (cal.get("x_label") or "x").strip() or "x"
    y_label = (cal.get("y_label") or "y").strip() or "y"

    series_xy = [get_dataset_xy(ds, cal) for ds in non_empty]
    max_len = max(len(pts) for pts in series_xy)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")

    row1: list[str] = []
    row2: list[str] = []
    for ds in non_empty:
        row1.extend([ds["name"], ""])
        row2.extend([x_label, y_label])
    writer.writerow(row1)
    writer.writerow(row2)

    for idx in range(max_len):
        row: list[str] = []
        for pts in series_xy:
            if idx < len(pts):
                x_val, y_val = pts[idx]
                row.extend([f"{x_val:.8g}", f"{y_val:.8g}"])
            else:
                row.extend(["", ""])
        writer.writerow(row)

    return buf.getvalue()


# ---------------------------------------------------------------------------
# Session State & Callbacks
# ---------------------------------------------------------------------------


def _reset_workspace_state() -> None:
    st.session_state.cal = default_calibration()
    st.session_state.mode = "calibrate"
    st.session_state.active_cal_target = "p0"
    st.session_state.datasets = [make_dataset(1, "Dataset 1", PALETTE[0])]
    st.session_state.active_dataset_id = 1
    st.session_state.next_dataset_num = 2
    st.session_state.last_click_seq = 0
    st.session_state.editor_version += 1
    st.session_state.table_warning = None


def init_state() -> None:
    defaults: dict[str, Any] = {
        "source_kind": None,
        "image_hash": None,
        "image_name": None,
        "image_b64": None,
        "image_size": None,
        "image_mode_info": None,
        "is_likely_graph": True,
        "graph_check_reason": "",
        "graph_override": False,
        "upload_error": None,
        "uploader_key_version": 0,
        "mode": "calibrate",
        "active_cal_target": "p0",
        "cal": default_calibration(),
        "datasets": [make_dataset(1, "Dataset 1", PALETTE[0])],
        "active_dataset_id": 1,
        "next_dataset_num": 2,
        "last_click_seq": 0,
        "editor_version": 0,
        "table_warning": None,
        "show_point_numbers": True,
        "connect_canvas_points": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def load_image_into_state(raw_bytes: bytes, name: str, source_kind: str) -> None:
    img_hash = hashlib.sha256(raw_bytes).hexdigest()
    if img_hash == st.session_state.image_hash and st.session_state.image_b64:
        return

    b64, w, h, orig_mode, is_graph, graph_reason = encode_image_b64(img_hash, raw_bytes)
    st.session_state.source_kind = source_kind
    st.session_state.image_hash = img_hash
    st.session_state.image_name = name
    st.session_state.image_b64 = b64
    st.session_state.image_size = (w, h)
    st.session_state.image_mode_info = orig_mode
    st.session_state.is_likely_graph = is_graph
    st.session_state.graph_check_reason = graph_reason
    st.session_state.graph_override = False
    st.session_state.upload_error = None
    _reset_workspace_state()


def clear_image_state(*, reset_uploader: bool = False) -> None:
    st.session_state.source_kind = None
    st.session_state.image_hash = None
    st.session_state.image_name = None
    st.session_state.image_b64 = None
    st.session_state.image_size = None
    st.session_state.image_mode_info = None
    st.session_state.is_likely_graph = True
    st.session_state.graph_check_reason = ""
    st.session_state.graph_override = False
    st.session_state.upload_error = None
    if reset_uploader:
        st.session_state.uploader_key_version += 1
    _reset_workspace_state()


def get_active_dataset() -> dict[str, Any]:
    for ds in st.session_state.datasets:
        if ds["id"] == st.session_state.active_dataset_id:
            return ds
    st.session_state.active_dataset_id = st.session_state.datasets[0]["id"]
    return st.session_state.datasets[0]


def handle_canvas_click() -> None:
    """Process canvas click triggers in callback before rendering."""
    comp_state = st.session_state.get("digitizer_canvas")
    if not comp_state:
        return
    click = comp_state.get("click") if isinstance(comp_state, dict) else getattr(comp_state, "click", None)
    if not isinstance(click, dict):
        return

    seq = int(click.get("seq", 0))
    if seq <= st.session_state.last_click_seq:
        return
    st.session_state.last_click_seq = seq

    px = float(click["px"])
    py = float(click["py"])
    st.session_state.table_warning = None

    if st.session_state.mode == "calibrate":
        cal = st.session_state.cal
        target = st.session_state.active_cal_target
        if target not in ("p0", "p1", "p2"):
            if cal["p0"] is None:
                target = "p0"
            elif cal["p1"] is None:
                target = "p1"
            elif cal["p2"] is None:
                target = "p2"
            else:
                target = "p0"

        cal[target] = {"px": px, "py": py}
        if cal["p0"] is None:
            st.session_state.active_cal_target = "p0"
        elif cal["p1"] is None:
            st.session_state.active_cal_target = "p1"
        elif cal["p2"] is None:
            st.session_state.active_cal_target = "p2"
        else:
            st.session_state.active_cal_target = None
    else:
        is_valid, _, _ = validate_calibration(st.session_state.cal)
        if not is_valid:
            return
        ds = get_active_dataset()
        ds["points"].append({"px": px, "py": py})
        st.session_state.editor_version += 1


def handle_table_edit(ds_id: int, editor_key: str, x_col: str, y_col: str) -> None:
    """Sync edits, deletions, and additions from st.data_editor back to pixel coordinates."""
    delta = st.session_state.get(editor_key)
    if not isinstance(delta, dict):
        return

    ds = next((d for d in st.session_state.datasets if d["id"] == ds_id), None)
    if ds is None:
        return

    cal = st.session_state.cal
    is_valid, _, _ = validate_calibration(cal)
    if not is_valid:
        return

    xy_pts = get_dataset_xy(ds, cal)
    edited_rows: dict[Any, dict[str, Any]] = delta.get("edited_rows", {})
    deleted_rows: list[int] = delta.get("deleted_rows", [])
    added_rows: list[dict[str, Any]] = delta.get("added_rows", [])

    should_bump_editor = False
    warnings: list[str] = []

    for idx_key, changes in edited_rows.items():
        idx = int(idx_key)
        if not (0 <= idx < len(ds["points"])):
            continue
        cur_x, cur_y = xy_pts[idx]
        new_x = cur_x if x_col not in changes or changes[x_col] is None else changes[x_col]
        new_y = cur_y if y_col not in changes or changes[y_col] is None else changes[y_col]
        try:
            fx = float(new_x)
            fy = float(new_y)
            px, py = data_to_pixel(fx, fy, cal)
            ds["points"][idx] = {"px": px, "py": py}
            should_bump_editor = True
        except (TypeError, ValueError) as exc:
            warnings.append(f"Row {idx + 1}: {exc}")
            should_bump_editor = True

    if deleted_rows:
        for idx in sorted((int(i) for i in deleted_rows), reverse=True):
            if 0 <= idx < len(ds["points"]):
                ds["points"].pop(idx)
                should_bump_editor = True

    for row in added_rows:
        rx = row.get(x_col)
        ry = row.get(y_col)
        x_missing = rx is None or (isinstance(rx, float) and math.isnan(rx)) or rx == ""
        y_missing = ry is None or (isinstance(ry, float) and math.isnan(ry)) or ry == ""
        if x_missing and y_missing:
            continue
        if x_missing or y_missing:
            # Let user finish entering the second coordinate before committing row
            continue
        try:
            px, py = data_to_pixel(float(rx), float(ry), cal)
            ds["points"].append({"px": px, "py": py})
            should_bump_editor = True
        except (TypeError, ValueError) as exc:
            warnings.append(f"New row: {exc}")
            should_bump_editor = True

    st.session_state.table_warning = " | ".join(warnings) if warnings else None
    if should_bump_editor:
        st.session_state.editor_version += 1


# ---------------------------------------------------------------------------
# UI Rendering Helpers
# ---------------------------------------------------------------------------


def render_stepper(
    has_image: bool,
    cal_valid: bool,
    mode: str,
    total_points: int,
) -> None:
    if not has_image:
        current = 1
    elif not cal_valid or mode == "calibrate":
        current = 2
    elif total_points == 0:
        current = 3
    else:
        current = 4

    steps = [
        (1, "Upload Plot", has_image),
        (2, "Calibrate Axes", cal_valid and mode == "digitize"),
        (3, "Digitize Data", cal_valid and mode == "digitize" and total_points > 0),
        (4, "Verify & Export", False),
    ]

    parts = ['<div class="pd-stepper">']
    for num, label, is_done in steps:
        if num == current:
            cls = "pd-step active"
        elif is_done or num < current:
            cls = "pd-step done"
        else:
            cls = "pd-step"
        badge = "✓" if (cls.endswith("done")) else str(num)
        parts.append(
            f'<div class="{cls}"><span class="pd-step-num">{badge}</span><span>{label}</span></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_action_banner(cal_valid: bool, cal_error: str | None, cal_meta: dict[str, float]) -> None:
    cal = st.session_state.cal
    mode = st.session_state.mode

    if mode == "calibrate":
        target = st.session_state.active_cal_target
        if target == "p0":
            msg = "<b>Step 2a — Click Origin (P0)</b> on the plot where your reference values <code>(x₀, y₀)</code> intersect."
            css_cls = "pd-prompt"
        elif target == "p1":
            msg = "<b>Step 2b — Click an X-axis reference point (P1)</b> along the horizontal axis (or parallel to it) at known value <code>x₁</code>."
            css_cls = "pd-prompt"
        elif target == "p2":
            msg = "<b>Step 2c — Click a Y-axis reference point (P2)</b> along the vertical axis (or parallel to it) at known value <code>y₁</code>."
            css_cls = "pd-prompt"
        elif cal_valid:
            angle = cal_meta.get("angle_deg", 0.0)
            msg = (
                f"<b>Calibration ready!</b> Detected scan tilt: <code>{angle:+.2f}°</code> "
                "(automatically corrected). Review your axis values in the sidebar or click "
                "<b>Start Digitizing →</b>."
            )
            css_cls = "pd-prompt ready"
        else:
            msg = f"<b>Calibration incomplete:</b> {cal_error}"
            css_cls = "pd-prompt warn"

        col_msg, col_cta = st.columns([4.2, 1.3], vertical_alignment="center")
        with col_msg:
            st.markdown(f'<div class="{css_cls}">{msg}</div>', unsafe_allow_html=True)
        with col_cta:
            if st.button(
                "Start Digitizing →",
                type="primary",
                disabled=not cal_valid,
                width="stretch",
            ):
                st.session_state.mode = "digitize"
                st.rerun()
    else:
        ds = get_active_dataset()
        n_pts = len(ds["points"])
        swatch = f'<span class="pd-swatch" style="background:{ds["color"]};"></span>'
        msg = (
            f'<b>Digitizing {swatch}{ds["name"]}</b> ({n_pts} point{"s" if n_pts != 1 else ""}) — '
            f"Click data points on the plot. Use the scroll wheel or slider to zoom, and the 4× loupe for exact alignment."
        )
        st.markdown(f'<div class="pd-prompt ready">{msg}</div>', unsafe_allow_html=True)


def render_calibration_guide(cal_valid: bool) -> None:
    """Explain what axis calibration does and how to set P0, P1, and P2."""
    with st.expander(
        "ℹ️ How to calibrate the axes — and what it does",
        expanded=(st.session_state.mode == "calibrate" and not cal_valid),
    ):
        gcol1, gcol2 = st.columns([1.05, 1.25], gap="large")
        with gcol1:
            st.markdown(
                """
                **What calibration does**

                An uploaded chart is just pixels — it has no built-in knowledge of your
                axis units, scale, or scan angle. Placing **3 reference points (`P0`, `P1`, `P2`)**
                and entering their real numbers builds a **2D coordinate frame** that maps every
                pixel you click to accurate `(x, y)` data values:
                - **Fixes tilted or skewed scans** automatically using a 2D vector basis.
                - **Supports Linear, Semi-Log, and Log-Log plots** independently on X and Y.
                - **Live-updates all points** if you refine a calibration point or axis value later.
                """
            )
        with gcol2:
            st.markdown(
                """
                **How to calibrate in 3 clicks**

                1. **Click `P0` (Origin):** Click where your X and Y axes meet (or any known
                   bottom-left grid intersection) and enter its values as **Origin X (`x₀`)**
                   and **Origin Y (`y₀`)** in the sidebar.
                2. **Click `P1` (X-axis reference):** Click a labeled tick mark further right
                   along the X-axis (at `y₀`) and enter its value in **X-Ref Value (`x₁`)**.
                3. **Click `P2` (Y-axis reference):** Click a labeled tick mark higher up
                   along the Y-axis (at `x₀`) and enter its value in **Y-Ref Value (`y₁`)**.

                *Tip: Pick ticks as far apart as possible using scroll-wheel zoom and the 4× loupe.
                For Log axes, all reference values (`x₀, x₁` or `y₀, y₁`) must be positive (`> 0`).*
                """
            )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 📐 Plot Digitizer")

        # 1. Image Upload
        st.markdown("### 1. Image Upload")
        uploaded = st.file_uploader(
            "Upload plot image",
            type=SUPPORTED_IMAGE_TYPES,
            key=f"plot_uploader_{st.session_state.uploader_key_version}",
            help="Supports PNG, JPG/JPEG, GIF, and TIFF/TIF (color or greyscale).",
            label_visibility="collapsed",
        )
        if uploaded is not None:
            try:
                load_image_into_state(uploaded.getvalue(), uploaded.name, "upload")
            except Exception:
                clear_image_state(reset_uploader=True)
                st.session_state.upload_error = (
                    "Could not read this file as an image. Please upload a valid graph image (PNG, JPG, GIF, or TIFF)."
                )
        elif st.session_state.source_kind == "upload":
            clear_image_state()

        if st.session_state.upload_error:
            st.error(st.session_state.upload_error)

        if st.button(
            "Load Sample Tilted Plot",
            width="stretch",
            help="Load a built-in rotated plot to try the workflow immediately",
        ):
            sample_bytes = generate_sample_plot_bytes()
            load_image_into_state(sample_bytes, "sample_tilted_plot.png", "sample")
            st.rerun()

        has_image = bool(st.session_state.image_b64 and st.session_state.image_size)
        if has_image:
            w, h = st.session_state.image_size
            st.caption(
                f"Loaded: **{st.session_state.image_name}** • {w}×{h} px "
                f"(source `{st.session_state.image_mode_info}` → RGB)"
            )
            if st.button("Remove Graph", width="stretch", help="Clear current graph and return to the start screen"):
                clear_image_state(reset_uploader=True)
                st.rerun()

        if not has_image:
            st.info("Upload a chart image above or load the sample plot to begin.")
            return

        if not st.session_state.is_likely_graph and not st.session_state.graph_override:
            st.warning("This file does not look like a graph. Please upload an image of a graph.")
            return

        cal = st.session_state.cal
        cal_valid, cal_error, cal_meta = validate_calibration(cal)

        st.divider()

        # 2. Axis Calibration
        st.markdown("### 2. Axis Calibration")
        st.caption("Click P0 (origin), P1 (along X), and P2 (along Y) to map pixels to data values and correct scan tilt.")
        mode_labels = ["Calibrate Axes", "Digitize Points"]
        current_idx = 0 if st.session_state.mode == "calibrate" else 1

        def _on_mode_change() -> None:
            chosen = st.session_state["sidebar_mode_radio"]
            if chosen == "Digitize Points":
                ok, _, _ = validate_calibration(st.session_state.cal)
                if ok:
                    st.session_state.mode = "digitize"
            else:
                st.session_state.mode = "calibrate"

        st.radio(
            "Workflow phase",
            options=mode_labels,
            index=current_idx,
            key="sidebar_mode_radio",
            horizontal=True,
            on_change=_on_mode_change,
            disabled=not cal_valid,
            help="Finish placing P0, P1, and P2 with valid axis values to unlock Digitizing.",
        )

        cal = st.session_state.cal

        # Calibration Point Status & Re-pick
        target = st.session_state.active_cal_target
        badges_html = ['<div class="pd-cal-badges">']
        for key_name, short_label in [("p0", "P0 Origin"), ("p1", "P1 X-ref"), ("p2", "P2 Y-ref")]:
            is_set = cal[key_name] is not None
            is_target = st.session_state.mode == "calibrate" and target == key_name
            cls = "pd-badge target" if is_target else ("pd-badge set" if is_set else "pd-badge")
            icon = "●" if is_set else "○"
            badges_html.append(f'<span class="{cls}">{icon} {short_label}</span>')
        badges_html.append("</div>")
        st.markdown("".join(badges_html), unsafe_allow_html=True)

        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        if pcol1.button("Pick P0", width="stretch", help="Click to re-pick Origin (P0)"):
            st.session_state.mode = "calibrate"
            st.session_state.active_cal_target = "p0"
            st.rerun()
        if pcol2.button("Pick P1", width="stretch", help="Click to re-pick X-axis reference (P1)"):
            st.session_state.mode = "calibrate"
            st.session_state.active_cal_target = "p1"
            st.rerun()
        if pcol3.button("Pick P2", width="stretch", help="Click to re-pick Y-axis reference (P2)"):
            st.session_state.mode = "calibrate"
            st.session_state.active_cal_target = "p2"
            st.rerun()
        if pcol4.button("Reset", width="stretch", help="Clear P0, P1, and P2"):
            cal["p0"] = None
            cal["p1"] = None
            cal["p2"] = None
            st.session_state.mode = "calibrate"
            st.session_state.active_cal_target = "p0"
            st.rerun()

        if cal_valid:
            st.caption(f"Rotation corrected: **{cal_meta['angle_deg']:+.2f}°** (2D affine basis)")

        # Axis Labels & Scales
        lcol1, lcol2 = st.columns(2)
        cal["x_label"] = lcol1.text_input("X-Axis Label", value=cal["x_label"], max_chars=48)
        cal["y_label"] = lcol2.text_input("Y-Axis Label", value=cal["y_label"], max_chars=48)

        scol1, scol2 = st.columns(2)
        x_scale = scol1.selectbox(
            "X Scale",
            options=["Linear", "Log"],
            index=0 if cal["x_scale"] == "Linear" else 1,
        )
        y_scale = scol2.selectbox(
            "Y Scale",
            options=["Linear", "Log"],
            index=0 if cal["y_scale"] == "Linear" else 1,
        )
        cal["x_scale"] = x_scale
        cal["y_scale"] = y_scale

        # If user switches to Log while default 0.0 is still there, auto-nudge only if untouched? Better: show clear inline error.
        vcol1, vcol2 = st.columns(2)
        cal["x0"] = vcol1.number_input(
            "Origin X (x₀)",
            value=float(cal["x0"]),
            format="%g",
            help="X value at P0 (must be > 0 for Log X)",
        )
        cal["y0"] = vcol2.number_input(
            "Origin Y (y₀)",
            value=float(cal["y0"]),
            format="%g",
            help="Y value at P0 (must be > 0 for Log Y)",
        )
        vcol3, vcol4 = st.columns(2)
        cal["x1"] = vcol3.number_input(
            "X-Ref Value (x₁)",
            value=float(cal["x1"]),
            format="%g",
            help="X value at P1 (must be > 0 for Log X)",
        )
        cal["y1"] = vcol4.number_input(
            "Y-Ref Value (y₁)",
            value=float(cal["y1"]),
            format="%g",
            help="Y value at P2 (must be > 0 for Log Y)",
        )

        if cal_error and (cal["p0"] and cal["p1"] and cal["p2"]):
            st.error(cal_error)

        st.divider()

        # 3. Datasets Management
        st.markdown("### 3. Datasets")
        datasets = st.session_state.datasets
        active_ds = get_active_dataset()

        dcol_add, _ = st.columns([1.4, 1.0])
        if dcol_add.button("＋ New Dataset", width="stretch"):
            num = st.session_state.next_dataset_num
            st.session_state.next_dataset_num += 1
            new_ds = make_dataset(num, f"Dataset {num}", next_available_color(datasets))
            datasets.append(new_ds)
            st.session_state.active_dataset_id = new_ds["id"]
            if cal_valid:
                st.session_state.mode = "digitize"
            st.session_state.editor_version += 1
            st.rerun()

        ds_ids = [d["id"] for d in datasets]
        ds_map = {d["id"]: d for d in datasets}
        active_idx = ds_ids.index(active_ds["id"])
        selected_id = st.selectbox(
            "Active Dataset",
            options=ds_ids,
            index=active_idx,
            format_func=lambda did: ds_map[did]["name"],
        )
        if selected_id != st.session_state.active_dataset_id:
            st.session_state.active_dataset_id = selected_id
            active_ds = ds_map[selected_id]
            st.rerun()

        st.markdown(
            f'<div style="font-size:0.83rem;margin:-0.25rem 0 0.4rem 0;">'
            f'<span class="pd-swatch" style="background:{active_ds["color"]};"></span>'
            f'<b>{len(active_ds["points"])}</b> point{"s" if len(active_ds["points"]) != 1 else ""} &nbsp;•&nbsp; '
            f'<code>{active_ds["color"]}</code></div>',
            unsafe_allow_html=True,
        )

        new_name = st.text_input(
            "Rename Active Dataset",
            value=active_ds["name"],
            key=f"rename_ds_{active_ds['id']}",
            max_chars=48,
        )
        cleaned_name = new_name.strip() or f"Dataset {active_ds['id']}"
        if cleaned_name != active_ds["name"]:
            active_ds["name"] = cleaned_name

        b1, b2, b3 = st.columns(3)
        if b1.button("Undo Pt", disabled=len(active_ds["points"]) == 0, width="stretch", help="Remove last clicked point"):
            active_ds["points"].pop()
            st.session_state.editor_version += 1
            st.rerun()
        if b2.button("Clear", disabled=len(active_ds["points"]) == 0, width="stretch", help="Clear all points in active dataset"):
            active_ds["points"].clear()
            st.session_state.editor_version += 1
            st.rerun()
        if b3.button("Delete", width="stretch", help="Delete active dataset"):
            datasets[:] = [d for d in datasets if d["id"] != active_ds["id"]]
            if not datasets:
                num = st.session_state.next_dataset_num
                st.session_state.next_dataset_num += 1
                fresh = make_dataset(num, "Dataset 1", PALETTE[0])
                datasets.append(fresh)
            st.session_state.active_dataset_id = datasets[0]["id"]
            st.session_state.editor_version += 1
            st.rerun()

        st.session_state.show_point_numbers = st.checkbox(
            "Show point numbers on plot",
            value=st.session_state.show_point_numbers,
        )
        st.session_state.connect_canvas_points = st.checkbox(
            "Connect points on plot",
            value=st.session_state.connect_canvas_points,
        )

        st.divider()

        # 4. Quick Export
        st.markdown("### 4. Export CSV")
        csv_text = build_export_csv(datasets, cal) if cal_valid else ""
        total_pts = sum(len(d["points"]) for d in datasets)
        st.download_button(
            "⬇ Download CSV",
            data=csv_text,
            file_name="digitized_plot_data.csv",
            mime="text/csv",
            type="primary",
            disabled=not (cal_valid and total_pts > 0),
            width="stretch",
        )
        if not cal_valid:
            st.caption("Complete calibration to enable CSV export.")
        elif total_pts == 0:
            st.caption("Digitize at least one point to export.")


def render_data_and_preview_panels(cal: dict[str, Any]) -> None:
    """Render real-time editable table, CSV preview, and live Plotly verification chart."""
    datasets = st.session_state.datasets
    active_ds = get_active_dataset()
    x_label = (cal.get("x_label") or "x").strip() or "x"
    y_label = (cal.get("y_label") or "y").strip() or "y"

    # Avoid duplicate column keys in DataFrame when user enters identical x and y labels
    if x_label == y_label:
        x_col = f"{x_label} (X)"
        y_col = f"{y_label} (Y)"
    else:
        x_col = x_label
        y_col = y_label

    col_data, col_chart = st.columns([1.0, 1.35], gap="large")

    # ---------------- Left Column: Editable Table & CSV ----------------
    with col_data:
        st.subheader("Extracted Data")
        tab_edit, tab_csv = st.tabs(["Edit Points", "CSV Preview & Export"])

        with tab_edit:
            ds_ids = [d["id"] for d in datasets]
            ds_map = {d["id"]: d for d in datasets}
            default_idx = ds_ids.index(active_ds["id"])
            edit_ds_id = st.selectbox(
                "Dataset to edit",
                options=ds_ids,
                index=default_idx,
                format_func=lambda did: ds_map[did]["name"],
                key="table_dataset_selector",
            )
            edit_ds = ds_map[edit_ds_id]
            xy_pts = get_dataset_xy(edit_ds, cal)

            df = pd.DataFrame(
                {
                    x_col: [float(p[0]) for p in xy_pts],
                    y_col: [float(p[1]) for p in xy_pts],
                }
            )
            editor_key = f"editor_{edit_ds_id}_{st.session_state.editor_version}"

            st.caption(
                "Edit any X/Y cell, delete rows, or add rows below — markers on the plot update in real time."
            )
            st.data_editor(
                df,
                key=editor_key,
                num_rows="dynamic",
                width="stretch",
                hide_index=False,
                column_config={
                    x_col: st.column_config.NumberColumn(x_col, format="%.6g", required=True),
                    y_col: st.column_config.NumberColumn(y_col, format="%.6g", required=True),
                },
                on_change=handle_table_edit,
                args=(edit_ds_id, editor_key, x_col, y_col),
            )

            if st.session_state.table_warning:
                st.warning(st.session_state.table_warning)

        with tab_csv:
            csv_text = build_export_csv(datasets, cal)
            if not csv_text:
                st.info("No digitized points yet. Click points on the plot to populate the CSV.")
            else:
                non_empty = [d for d in datasets if d["points"]]
                series_xy = [get_dataset_xy(d, cal) for d in non_empty]
                max_len = max(len(s) for s in series_xy)

                # Display clean preview table matching CSV column structure
                preview_rows: list[list[str]] = []
                header_row = []
                for d in non_empty:
                    header_row.extend([f"{d['name']} ({x_label})", f"{d['name']} ({y_label})"])
                for r in range(max_len):
                    row_vals: list[str] = []
                    for pts in series_xy:
                        if r < len(pts):
                            row_vals.extend([f"{pts[r][0]:.6g}", f"{pts[r][1]:.6g}"])
                        else:
                            row_vals.extend(["", ""])
                    preview_rows.append(row_vals)

                preview_df = pd.DataFrame(preview_rows, columns=header_row)
                st.dataframe(preview_df, width="stretch", hide_index=True)

                with st.expander("View Raw CSV Format"):
                    st.code(csv_text, language="csv")

                st.download_button(
                    "⬇ Download Formatted CSV",
                    data=csv_text,
                    file_name="digitized_plot_data.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                    key="main_csv_download",
                )

    # ---------------- Right Column: Live Verification Plot & Curve Fit ----------------
    with col_chart:
        st.subheader("Digitized Preview & Curve Fit")
        non_empty = [d for d in datasets if d["points"]]

        c_ctrl1, c_ctrl2 = st.columns([1.1, 1.2])
        plot_style = c_ctrl1.radio(
            "Display",
            options=["Markers + Lines", "Markers Only"],
            horizontal=True,
            label_visibility="collapsed",
        )
        enable_fit = c_ctrl2.toggle("Enable Quick Curve Fit", value=False)

        fig = go.Figure()
        mode_str = "lines+markers" if plot_style == "Markers + Lines" else "markers"

        for ds in non_empty:
            pts = get_dataset_xy(ds, cal)
            xs_vals = [p[0] for p in pts]
            ys_vals = [p[1] for p in pts]
            fig.add_trace(
                go.Scatter(
                    x=xs_vals,
                    y=ys_vals,
                    mode=mode_str,
                    name=ds["name"],
                    marker={"color": ds["color"], "size": 8, "line": {"color": "#ffffff", "width": 1}},
                    line={"color": ds["color"], "width": 2},
                )
            )

        fit_result: dict[str, Any] | None = None
        if enable_fit and non_empty:
            fcol1, fcol2 = st.columns(2)
            fit_ds_ids = [d["id"] for d in non_empty]
            fit_ds_map = {d["id"]: d for d in non_empty}
            default_fit_idx = fit_ds_ids.index(active_ds["id"]) if active_ds["id"] in fit_ds_ids else 0
            fit_ds_id = fcol1.selectbox(
                "Dataset to fit",
                options=fit_ds_ids,
                index=default_fit_idx,
                format_func=lambda did: fit_ds_map[did]["name"],
            )
            fit_model = fcol2.selectbox(
                "Fit model",
                options=[
                    "Linear",
                    "Polynomial (deg 2)",
                    "Polynomial (deg 3)",
                    "Polynomial (deg 4)",
                    "Power Law (y = a·x^b)",
                    "Exponential (y = a·e^(b·x))",
                ],
            )
            fit_ds = fit_ds_map[fit_ds_id]
            fit_pts = get_dataset_xy(fit_ds, cal)
            xs_arr = np.array([p[0] for p in fit_pts], dtype=np.float64)
            ys_arr = np.array([p[1] for p in fit_pts], dtype=np.float64)
            fit_result = compute_curve_fit(
                xs_arr, ys_arr, fit_model, x_is_log=(cal["x_scale"] == "Log")
            )
            if fit_result["ok"]:
                fig.add_trace(
                    go.Scatter(
                        x=fit_result["x_curve"],
                        y=fit_result["y_curve"],
                        mode="lines",
                        name=f"{fit_ds['name']} Fit",
                        line={"color": fit_ds["color"], "width": 2.4, "dash": "dash"},
                    )
                )

        fig.update_layout(
            height=410,
            margin={"l": 16, "r": 16, "t": 20, "b": 16},
            xaxis_title=x_label,
            yaxis_title=y_label,
            xaxis_type="log" if cal["x_scale"] == "Log" else "linear",
            yaxis_type="log" if cal["y_scale"] == "Log" else "linear",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            hovermode="closest",
        )
        fig.update_xaxes(showgrid=True, zeroline=True)
        fig.update_yaxes(showgrid=True, zeroline=True)

        if not non_empty:
            st.info("Digitize points on the image above to see a live verification plot.")
        else:
            st.plotly_chart(fig, width="stretch")

        if enable_fit and fit_result is not None:
            if fit_result["ok"]:
                st.markdown(
                    f'<div class="pd-fit-card">'
                    f'<b>Equation:</b> <code>{fit_result["equation"]}</code> &nbsp;|&nbsp; '
                    f'<b>R²:</b> <code>{fit_result["r2"]:.5f}</code> &nbsp;|&nbsp; '
                    f'<b>RMSE:</b> <code>{fit_result["rmse"]:.4g}</code>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.warning(fit_result["error"])


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Plot Digitizer",
        page_icon="📐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    init_state()

    # Render sidebar first so upload/removal actions update session_state before main canvas logic
    render_sidebar()

    has_image = bool(st.session_state.image_b64 and st.session_state.image_size)
    cal = st.session_state.cal
    cal_valid, cal_error, cal_meta = validate_calibration(cal)
    total_points = sum(len(d["points"]) for d in st.session_state.datasets)

    st.title("📐 Plot Digitizer")
    render_stepper(has_image, cal_valid, st.session_state.mode, total_points)

    if not has_image:
        st.markdown(
            """
            <div class="pd-empty-card">
                <h3 style="margin-top:0;">Extract accurate x–y data from any chart image</h3>
                <p style="opacity:0.82;max-width:640px;margin:0.4rem auto 0 auto;">
                    Upload a PNG, JPG, GIF, or TIFF plot using the sidebar on the left,
                    or load the sample tilted graph to try out the digitizer right away.
                </p>
                <div class="pd-empty-steps">
                    <div class="pd-empty-step"><b>1. Upload</b><br/>Supports color &amp; greyscale scans (PNG, JPG, GIF, TIFF).</div>
                    <div class="pd-empty-step"><b>2. Calibrate</b><br/>Click 3 points (P0, P1, P2) to calibrate Linear, Semi-Log, or Log-Log axes — even on rotated scans.</div>
                    <div class="pd-empty-step"><b>3. Digitize</b><br/>Zoom up to 10× with a 4× loupe to capture multiple color-coded datasets.</div>
                    <div class="pd-empty-step"><b>4. Verify &amp; Export</b><br/>Edit coordinates live, inspect the verification chart &amp; curve fit, and download CSV.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, c_mid, _ = st.columns([1.2, 1.0, 1.2])
        if c_mid.button("Try Sample Tilted Plot →", type="primary", width="stretch"):
            load_image_into_state(generate_sample_plot_bytes(), "sample_tilted_plot.png", "sample")
            st.rerun()
        return

    if not st.session_state.is_likely_graph and not st.session_state.graph_override:
        st.warning(
            "**This image doesn't appear to be a graph.** Please upload an image of a graph "
            "(PNG, JPG, GIF, or TIFF)."
        )
        if st.session_state.graph_check_reason:
            st.caption(st.session_state.graph_check_reason)

        col_prev, col_actions = st.columns([1.2, 1.0], gap="large", vertical_alignment="center")
        with col_prev:
            st.image(
                base64.b64decode(st.session_state.image_b64),
                caption=f"Uploaded: {st.session_state.image_name}",
                width="stretch",
            )
        with col_actions:
            st.markdown(
                """
                For best results, upload a chart or plot image with visible **X and Y axes**
                and data curves or markers.
                """
            )
            if st.button("Upload a Different Image", type="primary", width="stretch"):
                clear_image_state(reset_uploader=True)
                st.rerun()
            if st.button("This is a graph — continue anyway", width="stretch"):
                st.session_state.graph_override = True
                st.rerun()
        return

    render_action_banner(cal_valid, cal_error, cal_meta)
    render_calibration_guide(cal_valid)

    image_size = st.session_state.get("image_size")
    if not image_size or len(image_size) != 2:
        return
    w, h = image_size
    payload = {
        "imageId": st.session_state.image_hash,
        "imageB64": st.session_state.image_b64,
        "imageWidth": w,
        "imageHeight": h,
        "mode": st.session_state.mode,
        "activeCalTarget": st.session_state.active_cal_target,
        "activeDatasetId": st.session_state.active_dataset_id,
        "showPointNumbers": st.session_state.show_point_numbers,
        "connectPoints": st.session_state.connect_canvas_points,
        "cal": {
            "p0": cal["p0"],
            "p1": cal["p1"],
            "p2": cal["p2"],
            "x0": float(cal["x0"]),
            "y0": float(cal["y0"]),
            "x1": float(cal["x1"]),
            "y1": float(cal["y1"]),
            "xScale": cal["x_scale"],
            "yScale": cal["y_scale"],
            "isValid": cal_valid,
        },
        "datasets": st.session_state.datasets,
    }

    PLOT_CANVAS_COMPONENT(
        key="digitizer_canvas",
        data=payload,
        on_click_change=handle_canvas_click,
        width="stretch",
        height=600,
    )

    if cal_valid:
        st.divider()
        render_data_and_preview_panels(cal)


if __name__ == "__main__":
    main()
