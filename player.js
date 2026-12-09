/**
 * RepCompare Frame Player
 *
 * Why this exists: driving two <video> elements in lock-step on iOS Safari (seek, play,
 * playbackRate nudging, loop restarts) is inherently glitchy — every loop restart or clip state
 * change forces an async seek + decoder flush. Instead, each rep window is decoded ONCE into
 * memory, and playback simply draws the right frame for each clip from a single master clock.
 * Result: perfectly synchronized, seamless loops, frame-accurate scrubbing, smooth slow motion,
 * and time-warped Phase mode — with zero seeking during playback.
 */

import { captureFrameGrid, interpolatePoint, orientedSize, drawVideoOriented } from './engine.js?v=15';

const TOTAL_BUDGET_BYTES = 200 * 1024 * 1024; // both clips together
const MAX_LONG_SIDE = 720;

/**
 * Decodes [t0, t1] of `video` into an array of bitmaps at `fps`, sized to fit the memory budget.
 */
export async function decodeFrameWindow(video, t0, t1, { fps = 30, budgetBytes = TOTAL_BUDGET_BYTES / 2, onProgress, rotation = 0 } = {}) {
  const dur = Number.isFinite(video.duration) ? video.duration : t1;
  const start = Math.max(0, t0);
  const end = Math.min(Math.max(start + 0.1, t1), Math.max(0.1, dur - 0.02));
  const count = Math.max(2, Math.round((end - start) * fps) + 1);

  // Frames are stored upright (rotation applied once here, never during playback).
  const [vw, vh] = orientedSize(video.videoWidth || 1080, video.videoHeight || 1920, rotation);
  const maxPixels = budgetBytes / (4 * count);
  let scale = Math.min(1, MAX_LONG_SIDE / Math.max(vw, vh), Math.sqrt(maxPixels / (vw * vh)));
  const w = Math.max(64, Math.round(vw * scale));
  const h = Math.max(64, Math.round(vh * scale));

  const canBitmap = typeof createImageBitmap === 'function';
  const pool = [];
  const getCanvas = () => {
    let c = pool.find((x) => !x.busy);
    if (!c) {
      c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      c.ctx2d = c.getContext('2d');
      pool.push(c);
    }
    c.busy = true;
    return c;
  };

  const gridTimes = [];
  for (let i = 0; i < count; i++) gridTimes.push(Math.min(end, start + i / fps));
  const frames = new Array(count);
  const pending = [];

  await captureFrameGrid(video, gridTimes, (i, v) => {
    if (canBitmap) {
      const c = getCanvas();
      drawVideoOriented(c.ctx2d, v, rotation, w, h);
      pending.push(createImageBitmap(c).then((bmp) => { frames[i] = bmp; }).finally(() => { c.busy = false; }));
    } else {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      drawVideoOriented(c.getContext('2d'), v, rotation, w, h);
      frames[i] = c;
    }
  }, { onProgress, strict: false });
  await Promise.all(pending);
  pool.length = 0;
  // Never leave holes (defensive: reuse the previous frame).
  for (let i = 0; i < count; i++) if (!frames[i]) frames[i] = frames[i - 1] || frames.find(Boolean);
  return { frames, t0: start, fps, w, h, count, srcW: vw, srcH: vh };
}

export function releaseFrameWindow(cache) {
  if (!cache) return;
  cache.frames.forEach((f) => { if (typeof f.close === 'function') f.close(); });
  cache.frames.length = 0;
}

export function aspectFitRect(srcW, srcH, dstW, dstH) {
  const sw = Math.max(1, srcW);
  const sh = Math.max(1, srcH);
  const scale = Math.min(dstW / sw, dstH / sh);
  const w = sw * scale;
  const h = sh * scale;
  return { x: (dstW - w) / 2, y: (dstH - h) / 2, w, h };
}

/**
 * Smallest crop of the (upright) frame that contains `roi` and matches the pane's aspect, so the
 * lifter, bar and plates are always fully visible and the pane is filled with real picture
 * instead of black bars. Falls back to letterboxing only when the frame itself runs out.
 * Returns the crop in source pixels.
 */
export function cropForPane(srcW, srcH, roi, paneW, paneH) {
  const r = roi || { x0: 0, y0: 0, x1: 1, y1: 1 };
  let cw = (r.x1 - r.x0) * srcW;
  let ch = (r.y1 - r.y0) * srcH;
  const cx = ((r.x0 + r.x1) / 2) * srcW;
  const cy = ((r.y0 + r.y1) / 2) * srcH;
  const target = paneW / Math.max(1, paneH);
  if (cw / ch < target) cw = ch * target;
  else ch = cw / target;
  cw = Math.min(cw, srcW);
  ch = Math.min(ch, srcH);
  const x = Math.max(0, Math.min(srcW - cw, cx - cw / 2));
  const y = Math.max(0, Math.min(srcH - ch, cy - ch / 2));
  return { x, y, w: cw, h: ch };
}

/**
 * Draws the clip frame at source time `t` into `rect`, cropped to the clip's region of interest,
 * cross-fading neighbouring frames for smooth slow motion. Returns the rect the FULL frame maps
 * to (overlays such as the bar path use it).
 */
export function drawClipFrame(ctx, cache, t, rect, alpha = 1, roi = null) {
  if (!cache || cache.frames.length === 0) return rect;
  const crop = cropForPane(cache.w, cache.h, roi, rect.w, rect.h);
  const scale = Math.min(rect.w / crop.w, rect.h / crop.h);
  const dx = rect.x + (rect.w - crop.w * scale) / 2;
  const dy = rect.y + (rect.h - crop.h * scale) / 2;
  const full = { x: dx - crop.x * scale, y: dy - crop.y * scale, w: cache.w * scale, h: cache.h * scale };
  const pos = Math.max(0, Math.min(cache.count - 1, (t - cache.t0) * cache.fps));
  const i0 = Math.floor(pos);
  const i1 = Math.min(cache.count - 1, i0 + 1);
  const frac = pos - i0;
  ctx.save();
  ctx.beginPath();
  ctx.rect(rect.x, rect.y, rect.w, rect.h);
  ctx.clip();
  ctx.globalAlpha = alpha;
  ctx.drawImage(cache.frames[i0], full.x, full.y, full.w, full.h);
  if (frac > 0.04 && i1 !== i0) {
    ctx.globalAlpha = alpha * frac;
    ctx.drawImage(cache.frames[i1], full.x, full.y, full.w, full.h);
  }
  ctx.restore();
  return full;
}

/**
 * Draws the bar path trail (from rep start to `t`) and the current bar dot.
 */
export function drawBarPath(ctx, clip, t, fitRect, color, scale = 1, clipRect = null) {
  if (!clip?.hasReliableBarTrack || !clip.points?.length) return;
  const startT = Math.min(clip.markers.repStart, t);
  const toXY = (p) => [fitRect.x + p.x * fitRect.w, fitRect.y + (1 - p.y) * fitRect.h];
  ctx.save();
  if (clipRect) {
    ctx.beginPath();
    ctx.rect(clipRect.x, clipRect.y, clipRect.w, clipRect.h);
    ctx.clip();
  }
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const trail = clip.points.filter((p) => p.time >= startT && p.time <= t);
  const cur = interpolatePoint(clip.points, t);
  if (trail.length >= 2) {
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 2.5 * scale;
    ctx.beginPath();
    trail.forEach((p, i) => {
      const [px, py] = toXY(p);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    if (cur) ctx.lineTo(...toXY(cur));
    ctx.stroke();
  }
  if (cur) {
    const [cx, cy] = toXY(cur);
    ctx.globalAlpha = 1;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(cx, cy, 5 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6 * scale;
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * Master clock. Never touches media elements: advancing time just schedules a redraw.
 */
export class MasterClock {
  constructor(onFrame) {
    this.onFrame = onFrame;
    this.time = 0;
    this.duration = 1;
    this.speed = 0.5;
    this.loop = true;
    this.playing = false;
    this.loopHold = 0.25; // brief rest on the final frame so the finish registers each loop
    this._holdLeft = 0;
    this._raf = 0;
    this._last = 0;
    this._tick = this._tick.bind(this);
  }

  setDuration(d) {
    this.duration = Math.max(0.05, d);
    this.time = Math.min(this.time, this.duration);
  }

  play() {
    if (this.playing) return;
    if (this.time >= this.duration - 1e-3) this.time = 0;
    this.playing = true;
    this._holdLeft = 0;
    this._last = performance.now();
    cancelAnimationFrame(this._raf);
    this._raf = requestAnimationFrame(this._tick);
    this.onFrame(this.time, true);
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this._raf);
    this.onFrame(this.time, false);
  }

  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }

  seek(t) {
    this.time = Math.max(0, Math.min(this.duration, t));
    this._holdLeft = 0;
    this.onFrame(this.time, this.playing);
  }

  _tick(now) {
    if (!this.playing) return;
    const dt = Math.min(0.1, Math.max(0, (now - this._last) / 1000));
    this._last = now;
    if (this._holdLeft > 0) {
      this._holdLeft -= dt;
      if (this._holdLeft <= 0) this.time = 0;
    } else {
      this.time += dt * this.speed;
      if (this.time >= this.duration) {
        if (this.loop) {
          this.time = this.duration;
          this._holdLeft = this.loopHold;
        } else {
          this.time = this.duration;
          this.playing = false;
          this.onFrame(this.time, false);
          return;
        }
      }
    }
    this.onFrame(this.time, true);
    this._raf = requestAnimationFrame(this._tick);
  }
}
