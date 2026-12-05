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

import { captureFrameGrid, interpolatePoint } from './engine.js?v=5';

const TOTAL_BUDGET_BYTES = 200 * 1024 * 1024; // both clips together
const MAX_LONG_SIDE = 720;

/**
 * Decodes [t0, t1] of `video` into an array of bitmaps at `fps`, sized to fit the memory budget.
 */
export async function decodeFrameWindow(video, t0, t1, { fps = 30, budgetBytes = TOTAL_BUDGET_BYTES / 2, onProgress } = {}) {
  const dur = Number.isFinite(video.duration) ? video.duration : t1;
  const start = Math.max(0, t0);
  const end = Math.min(Math.max(start + 0.1, t1), Math.max(0.1, dur - 0.02));
  const count = Math.max(2, Math.round((end - start) * fps) + 1);

  const vw = video.videoWidth || 1080;
  const vh = video.videoHeight || 1920;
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
      c.ctx2d.drawImage(v, 0, 0, w, h);
      pending.push(createImageBitmap(c).then((bmp) => { frames[i] = bmp; }).finally(() => { c.busy = false; }));
    } else {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      c.getContext('2d').drawImage(v, 0, 0, w, h);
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
 * Draws the clip frame at source time `t`, cross-fading neighbouring frames for buttery
 * slow motion. Returns the drawn rect (for overlays).
 */
export function drawClipFrame(ctx, cache, t, rect, alpha = 1, view = null) {
  if (!cache || cache.frames.length === 0) return rect;
  const fit = aspectFitRect(cache.w, cache.h, rect.w, rect.h);
  // Smart framing: zoom in (up to view.maxZoom) toward the bar so the lifter fills the pane
  // instead of sitting in letterbox bars. The returned rect is what overlays must use.
  let w = fit.w;
  let h = fit.h;
  if (view && view.maxZoom > 1) {
    const cover = Math.max(rect.w / fit.w, rect.h / fit.h);
    const z = Math.max(1, Math.min(view.maxZoom, cover));
    w *= z;
    h *= z;
  }
  const place = (paneStart, paneLen, len, focus) => {
    if (len <= paneLen + 0.5) return paneStart + (paneLen - len) / 2;
    const ideal = paneStart + paneLen / 2 - focus * len;
    return Math.max(paneStart + paneLen - len, Math.min(paneStart, ideal));
  };
  const x = place(rect.x, rect.w, w, view?.fx ?? 0.5);
  const y = place(rect.y, rect.h, h, view?.fy ?? 0.5);
  const pos = Math.max(0, Math.min(cache.count - 1, (t - cache.t0) * cache.fps));
  const i0 = Math.floor(pos);
  const i1 = Math.min(cache.count - 1, i0 + 1);
  const frac = pos - i0;
  ctx.save();
  ctx.beginPath();
  ctx.rect(rect.x, rect.y, rect.w, rect.h);
  ctx.clip();
  ctx.globalAlpha = alpha;
  ctx.drawImage(cache.frames[i0], x, y, w, h);
  if (frac > 0.04 && i1 !== i0) {
    ctx.globalAlpha = alpha * frac;
    ctx.drawImage(cache.frames[i1], x, y, w, h);
  }
  ctx.restore();
  return { x, y, w, h };
}

/**
 * Draws the bar path trail (from rep start to `t`) and the current bar dot.
 */
export function drawBarPath(ctx, clip, t, fitRect, color, scale = 1) {
  if (!clip?.hasReliableBarTrack || !clip.points?.length) return;
  const startT = Math.min(clip.markers.repStart, t);
  const toXY = (p) => [fitRect.x + p.x * fitRect.w, fitRect.y + (1 - p.y) * fitRect.h];
  ctx.save();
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
