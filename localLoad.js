/**
 * RepCompare On-Device Barbell Load Estimation Engine (`onnxruntime-web`: WebGPU / WASM SIMD)
 *
 * Zero API key, 100% local, ~15–35 ms inference across stationary native-resolution stills:
 *   Stage 1 (`./models/sleeve_yolo11n_pose.onnx` — YOLOv11n-pose, 320×320):
 *     Detects Left & Right lifted barbell sleeves (fused with temporal motion `|lockout - rest|` and
 *     3D BlazePose wrist height so static background squat-rack pegs & floor plate trees are ignored)
 *     and localizes 4 projective 3D keypoints:
 *       - K0: Inner collar flange center (`z = 0 mm` on sleeve axis)
 *       - K1: Outer plate stack face center (`z = L_stack mm` on sleeve axis)
 *       - K2: Outer Olympic sleeve tip center (`z = 415 mm` on sleeve axis)
 *       - K3: Perpendicular `225 mm` full-plate radius anchor at `z = 0 mm`
 *
 *   Stage 2 (`./models/plate_metrology_net.onnx` — SleeveMetrologyNet, 384×192 + 5-float geom):
 *     Similarity-rectifies each sleeve into a canonical horizontal `384×192` metrology strip (`K0` on
 *     left → plate stack bevel grooves → `K2` sleeve tip on right, `450 mm` diameter = `136 px` tall)
 *     and predicts 8 ordered inner→outer plate slots, unit system (`kg` vs `lb`), plate style, refined
 *     `415 mm` sleeve fill fraction, and bevel-seam plate count.
 *
 *   Stage 3 (415 mm Physical Sleeve Beam Consensus):
 *     Jointly decodes Left + Right sleeves across stationary `lockout` & `rest` stills with monotonic
 *     beam search constrained by `415 mm` Olympic sleeve thickness physics.
 */

import { LB_PER_KG, toKg } from './load.js?v=18';

const ORT_BUNDLE_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs';
const ORT_WASM_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const YOLO_MODEL_URL = './models/sleeve_yolo11n_pose.onnx?v=18';
const PLATE_MODEL_URL = './models/plate_metrology_net.onnx?v=18';

export const SLOT_CLASSES = [
  'EMPTY',        // 0
  'KG_25_RED',    // 1
  'KG_20_BLUE',   // 2
  'KG_20_BLACK',  // 3
  'KG_15_YELLOW', // 4
  'KG_10_GREEN',  // 5
  'KG_10_BLACK',  // 6
  'KG_5',         // 7
  'KG_2_5',       // 8
  'KG_1_25',      // 9
  'LB_45',        // 10
  'LB_35',        // 11
  'LB_25',        // 12
  'LB_15',        // 13
  'LB_10',        // 14
  'LB_5',         // 15
  'LB_2_5',       // 16
];

export const SLOT_WEIGHT_VALUE = [
  0,
  25, 20, 20, 15, 10, 10, 5, 2.5, 1.25,
  45, 35, 25, 15, 10, 5, 2.5,
];

export const PLATE_STYLES = [
  'competition_bumper',      // 0
  'metric_mixed_commercial', // 1
  'calibrated_steel',        // 2
  'slotted_grip_lb',         // 3
  'black_bumper_lb',         // 4
  'colored_bumper_lb',       // 5
];

const BASE_THICKNESS_MM = [
  0.0,  // 0: EMPTY
  50.5, // 1: KG_25_RED
  45.5, // 2: KG_20_BLUE
  47.0, // 3: KG_20_BLACK
  38.0, // 4: KG_15_YELLOW
  30.5, // 5: KG_10_GREEN
  28.0, // 6: KG_10_BLACK
  21.5, // 7: KG_5
  16.5, // 8: KG_2_5
  13.0, // 9: KG_1_25
  48.5, // 10: LB_45
  36.0, // 11: LB_35
  31.0, // 12: LB_25
  25.5, // 13: LB_15
  21.0, // 14: LB_10
  15.5, // 15: LB_5
  12.0, // 16: LB_2_5
];

export function plateThicknessFrac(clsIdx, styleIdx) {
  if (!clsIdx) return 0;
  let w = BASE_THICKNESS_MM[clsIdx] || 25.0;
  const style = PLATE_STYLES[styleIdx] || 'competition_bumper';
  if (style === 'calibrated_steel' && clsIdx >= 1 && clsIdx <= 6) {
    w *= 0.50;
  } else if (clsIdx === 10) {
    if (style === 'black_bumper_lb') w = 55.5;
    else if (style === 'colored_bumper_lb') w = 50.0;
  }
  return w / 415.0;
}

function softmax1D(arr) {
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
  const out = new Float64Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const e = Math.exp(arr[i] - max);
    out[i] = e;
    sum += e;
  }
  const inv = 1 / Math.max(1e-12, sum);
  for (let i = 0; i < arr.length; i++) out[i] *= inv;
  return out;
}

let modelsPromise = null;

function isSoftwareGpu() {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return true;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const r = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : '';
    return /SwiftShader|llvmpipe|Software|Microsoft Basic Render/i.test(r);
  } catch {
    return true;
  }
}

async function getLocalLoadModels() {
  if (typeof window === 'undefined' || typeof document === 'undefined') return null;
  if (modelsPromise) return modelsPromise;

  modelsPromise = (async () => {
    try {
      const ort = await import(ORT_BUNDLE_URL);
      const { InferenceSession, Tensor, env } = ort;
      env.wasm.wasmPaths = ORT_WASM_DIST;
      env.wasm.simd = true;
      if (!globalThis.crossOriginIsolated) {
        env.wasm.numThreads = 1;
      }

      const providers = (!isSoftwareGpu() && typeof navigator !== 'undefined' && 'gpu' in navigator)
        ? ['webgpu', 'wasm']
        : ['wasm'];

      const createWithFallback = async (url) => {
        for (const ep of providers) {
          try {
            return await InferenceSession.create(url, {
              executionProviders: [ep],
              graphOptimizationLevel: 'all',
            });
          } catch {
            // fall back from webgpu to wasm
          }
        }
        return await InferenceSession.create(url, { executionProviders: ['wasm'] });
      };

      const [yoloSess, plateSess] = await Promise.all([
        createWithFallback(YOLO_MODEL_URL),
        createWithFallback(PLATE_MODEL_URL),
      ]);
      return { InferenceSession, Tensor, yoloSess, plateSess };
    } catch (err) {
      console.warn('[RepCompare] On-device ONNX load models unavailable:', err);
      modelsPromise = null;
      return null;
    }
  })();

  return modelsPromise;
}

/**
 * Computes a compact 160-wide temporal motion map `|primary - secondary|` in `[0, 1]` so static
 * background plates on rack pegs or floor trees are suppressed during Stage 1 sleeve selection.
 */
function buildTemporalMotionGrid(primaryCanvas, secondaryCanvas) {
  if (!secondaryCanvas || secondaryCanvas === primaryCanvas) return null;
  const W = primaryCanvas.width, H = primaryCanvas.height;
  if (W < 32 || H < 32) return null;
  const gw = 160;
  const gh = Math.max(90, Math.round((H / W) * gw));
  const c1 = document.createElement('canvas');
  const c2 = document.createElement('canvas');
  c1.width = c2.width = gw;
  c1.height = c2.height = gh;
  const x1 = c1.getContext('2d', { willReadFrequently: true });
  const x2 = c2.getContext('2d', { willReadFrequently: true });
  x1.drawImage(primaryCanvas, 0, 0, gw, gh);
  x2.drawImage(secondaryCanvas, 0, 0, gw, gh);
  const d1 = x1.getImageData(0, 0, gw, gh).data;
  const d2 = x2.getImageData(0, 0, gw, gh).data;
  const grid = new Float32Array(gw * gh);
  for (let i = 0, p = 0; p < grid.length; p++, i += 4) {
    const diff = (Math.abs(d1[i] - d2[i]) + Math.abs(d1[i + 1] - d2[i + 1]) + Math.abs(d1[i + 2] - d2[i + 2])) / 3;
    grid[p] = Math.min(1, diff / 28);
  }
  return { grid, gw, gh, W, H };
}

function boxMotionEnergy(mGrid, bbox) {
  if (!mGrid) return 0.75;
  const [bx0, by0, bx1, by1] = bbox;
  const gx0 = Math.max(0, Math.floor((bx0 / mGrid.W) * mGrid.gw));
  const gy0 = Math.max(0, Math.floor((by0 / mGrid.H) * mGrid.gh));
  const gx1 = Math.min(mGrid.gw - 1, Math.ceil((bx1 / mGrid.W) * mGrid.gw));
  const gy1 = Math.min(mGrid.gh - 1, Math.ceil((by1 / mGrid.H) * mGrid.gh));
  if (gx1 <= gx0 || gy1 <= gy0) return 0.5;
  let sum = 0, cnt = 0;
  for (let y = gy0; y <= gy1; y += 2) {
    const row = y * mGrid.gw;
    for (let x = gx0; x <= gx1; x += 2) {
      sum += mGrid.grid[row + x];
      cnt++;
    }
  }
  return cnt > 0 ? sum / cnt : 0.5;
}

/**
 * Exact JS mirror of `ml/synth_barbell.py:compute_rectification_matrix`.
 */
export function rectifySleeveGeometry(keypoints, outW = 384, outH = 192) {
  const [k0, k1, k2, k3] = keypoints;
  const ax = k2[0] - k0[0];
  const ay = k2[1] - k0[1];
  const axisLen = Math.hypot(ax, ay);
  const rx = k3[0] - k0[0];
  const ry = k3[1] - k0[1];
  const rPx = Math.hypot(rx, ry);

  let ux = 1, uy = 0;
  if (axisLen > 3.0) {
    ux = ax / axisLen;
    uy = ay / axisLen;
  } else if (rPx > 3.0) {
    ux = -ry / rPx;
    uy = rx / rPx;
  }

  let vx = -uy, vy = ux;
  if (vx * rx + vy * ry > 0) {
    vx = -vx;
    vy = -vy;
  }

  const refR = Math.max(12.0, rPx > 6.0 ? rPx : axisLen * (225.0 / 415.0));
  const u0 = 96.0;
  const v0 = outH * 0.5;
  let scale = 68.0 / refR;
  if (axisLen * scale > outW - u0 - 20.0) {
    scale = (outW - u0 - 20.0) / Math.max(1.0, axisLen);
  }

  const m00 = scale * ux, m01 = scale * uy;
  const m10 = scale * vx, m11 = scale * vy;
  const tx = u0 - (m00 * k0[0] + m01 * k0[1]);
  const ty = v0 - (m10 * k0[0] + m11 * k0[1]);

  const uK0 = u0 / outW;
  const uK1 = Math.max(0, Math.min(1, (m00 * k1[0] + m01 * k1[1] + tx) / outW));
  const uK2 = Math.max(0, Math.min(1, (u0 + axisLen * scale) / outW));
  const sinYaw = Math.max(0, Math.min(1, (axisLen / Math.max(1, refR)) * (225.0 / 415.0)));
  const fSleeve = Math.max(0, Math.min(1.15, (uK1 - uK0) / Math.max(0.02, uK2 - uK0)));

  return {
    matrix: [m00, m01, tx, m10, m11, ty],
    geom: new Float32Array([uK0, uK1, uK2, sinYaw, fSleeve]),
  };
}

function warpSleeveToTensor(srcCanvas, keypoints, outW = 384, outH = 192) {
  const { matrix, geom } = rectifySleeveGeometry(keypoints, outW, outH);
  const [m00, m01, tx, m10, m11, ty] = matrix;

  const dst = document.createElement('canvas');
  dst.width = outW;
  dst.height = outH;
  const ctx = dst.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#24262B';
  ctx.fillRect(0, 0, outW, outH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  // W3C Canvas 2D setTransform(a, b, c, d, e, f): u = a*x + c*y + e, v = b*x + d*y + f
  ctx.setTransform(m00, m10, m01, m11, tx, ty);
  ctx.drawImage(srcCanvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  const rgba = ctx.getImageData(0, 0, outW, outH).data;
  const plane = outW * outH;
  const blob = new Float32Array(3 * plane);
  for (let p = 0, i = 0; p < plane; p++, i += 4) {
    blob[p] = rgba[i] / 255;
    blob[plane + p] = rgba[i + 1] / 255;
    blob[2 * plane + p] = rgba[i + 2] / 255;
  }
  return { blob, geom, canvas: dst };
}

function scoreRectifiedPlateBlob(blob, outW = 384, outH = 192) {
  const plane = outW * outH;
  let symDiff = 0, symCnt = 0;
  for (let dr = 10; dr < 70; dr += 2) {
    const yT = 96 - dr;
    const yB = 96 + dr;
    for (let x = 88; x < 204; x += 2) {
      const iT = yT * outW + x;
      const iB = yB * outW + x;
      symDiff += Math.abs(blob[iT] - blob[iB]) + Math.abs(blob[plane + iT] - blob[plane + iB]) + Math.abs(blob[2 * plane + iT] - blob[2 * plane + iB]);
      symCnt += 3;
    }
  }
  const sym = Math.max(0, Math.min(1, 1 - 2.1 * (symDiff / Math.max(1, symCnt))));

  const meanBox = (xa, xb, ya, yb) => {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = ya; y < yb; y += 2) {
      for (let x = xa; x < xb; x += 2) {
        const idx = y * outW + x;
        r += blob[idx]; g += blob[plane + idx]; b += blob[2 * plane + idx]; n++;
      }
    }
    const inv = 1 / Math.max(1, n);
    return [r * inv, g * inv, b * inv];
  };
  const dTop = meanBox(88, 146, 34, 62);
  const bTop = meanBox(88, 146, 2, 16);
  const dBot = meanBox(88, 146, 130, 158);
  const bBot = meanBox(88, 146, 176, 190);
  const cTop = Math.hypot(dTop[0] - bTop[0], dTop[1] - bTop[1], dTop[2] - bTop[2]);
  const cBot = Math.hypot(dBot[0] - bBot[0], dBot[1] - bBot[1], dBot[2] - bBot[2]);

  let eTopSum = 0, eBotSum = 0, rimCols = 0;
  for (let x = 88; x < 152; x += 2) {
    let mxT = 0, mxB = 0;
    for (let y = 20; y < 38; y++) {
      const i0 = y * outW + x, i1 = (y + 1) * outW + x;
      const d = Math.abs((blob[i1] + blob[plane + i1] + blob[2 * plane + i1] - blob[i0] - blob[plane + i0] - blob[2 * plane + i0]) / 3);
      if (d > mxT) mxT = d;
    }
    for (let y = 152; y < 172; y++) {
      const i0 = y * outW + x, i1 = (y + 1) * outW + x;
      const d = Math.abs((blob[i1] + blob[plane + i1] + blob[2 * plane + i1] - blob[i0] - blob[plane + i0] - blob[2 * plane + i0]) / 3);
      if (d > mxB) mxB = d;
    }
    eTopSum += mxT;
    eBotSum += mxB;
    rimCols++;
  }
  const eTop = eTopSum / Math.max(1, rimCols);
  const eBot = eBotSum / Math.max(1, rimCols);
  const sTop = 1.75 * cTop + 1.85 * eTop;
  const sBot = 1.75 * cBot + 1.85 * eBot;
  const rimOk = Math.max(0.12, Math.min(1.18, 0.75 * Math.min(sTop, sBot) + 0.25 * (0.5 * (sTop + sBot))));

  // Protruding 50 mm Olympic sleeve cylinder centered at y in [88..104] must stand out from BOTH y in [60..76] AND y in [116..132]
  let protSum = 0, protCols = 0;
  for (let x = 142; x < 260; x += 2) {
    let mR = 0, mG = 0, mB = 0, aR = 0, aG = 0, aB = 0, bR = 0, bG = 0, bB = 0;
    for (let k = 0; k < 16; k += 2) {
      const im = (88 + k) * outW + x;
      const ia = (60 + k) * outW + x;
      const ib = (116 + k) * outW + x;
      mR += blob[im]; mG += blob[plane + im]; mB += blob[2 * plane + im];
      aR += blob[ia]; aG += blob[plane + ia]; aB += blob[2 * plane + ia];
      bR += blob[ib]; bG += blob[plane + ib]; bB += blob[2 * plane + ib];
    }
    const dAbv = Math.hypot((mR - aR) / 8, (mG - aG) / 8, (mB - aB) / 8);
    const dBlw = Math.hypot((mR - bR) / 8, (mG - bG) / 8, (mB - bB) / 8);
    protSum += Math.min(dAbv, dBlw);
    protCols++;
  }
  const sleeveProt = protSum / Math.max(1, protCols);
  const sleeveMult = Math.max(0.22, Math.min(1.18, (sleeveProt - 0.09) / 0.16));

  return Math.pow(sym, 1.15) * rimOk * sleeveMult;
}

function locateSleeveZoomWindows(frameCanvas, mGrid = null, yCenter = null) {
  const W = frameCanvas.width;
  const H = frameCanvas.height;
  const pw = 180;
  const ph = Math.max(90, Math.round((H / Math.max(1, W)) * pw));
  const c = document.createElement('canvas');
  c.width = pw;
  c.height = ph;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(frameCanvas, 0, 0, pw, ph);
  const data = ctx.getImageData(0, 0, pw, ph).data;

  const energy = new Float32Array(pw * ph);
  const y0 = Math.max(2, Math.round(0.10 * ph));
  const y1 = Math.min(ph - 3, Math.round(0.75 * ph));
  for (let y = y0; y <= y1; y++) {
    for (let x = 1; x < pw - 2; x++) {
      const i = (y * pw + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const iR = i + 4, iD = i + pw * 4;
      const grad = Math.abs(r - data[iR]) + Math.abs(g - data[iR + 1]) + Math.abs(b - data[iR + 2])
        + Math.abs(r - data[iD]) + Math.abs(g - data[iD + 1]) + Math.abs(b - data[iD + 2]);
      const sat = Math.max(r, g, b) - Math.min(r, g, b);
      let mw = 1.0;
      if (mGrid) {
        const gx = Math.min(mGrid.gw - 1, Math.floor((x / pw) * mGrid.gw));
        const gy = Math.min(mGrid.gh - 1, Math.floor((y / ph) * mGrid.gh));
        const mv = mGrid.grid[gy * mGrid.gw + gx];
        mw = mv >= 0.12 ? (0.45 + 1.45 * mv) : 0.12;
      }
      energy[y * pw + x] = (grad + 1.05 * sat) * mw;
    }
  }

  const winX = Math.max(5, Math.round(0.08 * pw));
  const winY = Math.max(5, Math.round(0.07 * ph));
  const yPrior = yCenter != null ? (yCenter / H) * ph : null;

  const peakIn = (xa, xb) => {
    let bestS = -1, bx = 0.5 * (xa + xb), by = 0.45 * ph;
    for (let cy = y0; cy < y1; cy += 3) {
      for (let cx = xa; cx < xb; cx += 3) {
        let s = 0;
        for (let yy = Math.max(0, cy - winY); yy < Math.min(ph, cy + winY); yy += 2) {
          const row = yy * pw;
          for (let xx = Math.max(0, cx - winX); xx < Math.min(pw, cx + winX); xx += 2) {
            s += energy[row + xx];
          }
        }
        if (yPrior != null) {
          const dy = (cy - yPrior) / (0.40 * ph);
          s *= (1 - 0.28 * Math.min(2, dy * dy));
        }
        if (s > bestS) { bestS = s; bx = cx; by = cy; }
      }
    }
    return { x: (bx / pw) * W, y: (by / ph) * H };
  };

  const pL = peakIn(2, Math.max(6, Math.round(0.44 * pw)));
  const pC = peakIn(Math.round(0.24 * pw), Math.round(0.76 * pw));
  const pR = peakIn(Math.min(pw - 7, Math.round(0.56 * pw)), pw - 3);

  const cw = Math.max(96, Math.min(Math.round(W * 0.50), Math.round(Math.max(W * 0.42, H * 0.26))));
  const ch = Math.max(96, Math.round(cw * 0.85));
  return [pL, pC, pR].map((pk, idx) => {
    const wx = Math.max(0, Math.min(Math.max(0, W - cw), Math.round(pk.x - cw * 0.5)));
    const wy = Math.max(0, Math.min(Math.max(0, H - ch), Math.round(pk.y - ch * 0.5)));
    return { tag: `zoom_${idx}`, wx, wy, ww: Math.min(W - wx, cw), wh: Math.min(H - wy, ch) };
  });
}

async function detectSleevesOnCanvas(ortCtx, frameCanvas, { secondaryCanvas = null, barNormY = null } = {}) {
  const { Tensor, yoloSess } = ortCtx;
  const W = frameCanvas.width;
  const H = frameCanvas.height;
  if (W < 48 || H < 48) return [];

  const mGrid = buildTemporalMotionGrid(frameCanvas, secondaryCanvas);
  const yCenter = Number.isFinite(barNormY) ? (1 - barNormY) * H : null;
  const yWin0 = yCenter != null ? Math.max(0, Math.round(yCenter - 0.40 * H)) : Math.round(H * 0.02);
  const yWinH = Math.min(H - yWin0, Math.round(H * 0.82));

  const windows = [
    ...locateSleeveZoomWindows(frameCanvas, mGrid, yCenter),
    { tag: 'left_roi', wx: 0, wy: yWin0, ww: Math.round(W * 0.58), wh: yWinH },
    { tag: 'center_roi', wx: Math.round(W * 0.18), wy: yWin0, ww: Math.round(W * 0.64), wh: yWinH },
    { tag: 'right_roi', wx: Math.round(W * 0.42), wy: yWin0, ww: W - Math.round(W * 0.42), wh: yWinH },
    { tag: 'full', wx: 0, wy: 0, ww: W, wh: H },
  ];

  const padCanvas = document.createElement('canvas');
  padCanvas.width = 320;
  padCanvas.height = 320;
  const pctx = padCanvas.getContext('2d', { willReadFrequently: true });
  const inName = yoloSess.inputNames[0];
  const rawDets = [];

  for (const { tag, wx, wy, ww, wh } of windows) {
    if (ww < 32 || wh < 32) continue;
    const scale = Math.min(320 / ww, 320 / wh);
    const nw = Math.max(1, Math.round(ww * scale));
    const nh = Math.max(1, Math.round(wh * scale));
    const padX = Math.floor((320 - nw) * 0.5);
    const padY = Math.floor((320 - nh) * 0.5);

    pctx.fillStyle = '#222222';
    pctx.fillRect(0, 0, 320, 320);
    pctx.imageSmoothingQuality = 'high';
    pctx.drawImage(frameCanvas, wx, wy, ww, wh, padX, padY, nw, nh);

    const rgba = pctx.getImageData(0, 0, 320, 320).data;
    const plane = 320 * 320;
    const inputArr = new Float32Array(3 * plane);
    for (let p = 0, i = 0; p < plane; p++, i += 4) {
      inputArr[p] = rgba[i] / 255;
      inputArr[plane + p] = rgba[i + 1] / 255;
      inputArr[2 * plane + p] = rgba[i + 2] / 255;
    }

    const tensor = new Tensor('float32', inputArr, [1, 3, 320, 320]);
    const outMap = await yoloSess.run({ [inName]: tensor });
    const pred = outMap[yoloSess.outputNames[0]].data;
    const N = 2100;

    const cands = [];
    for (let j = 0; j < N; j++) {
      const conf = pred[4 * N + j];
      if (conf >= 0.28) cands.push({ j, conf });
    }
    cands.sort((a, b) => b.conf - a.conf);

    for (const { j, conf } of cands.slice(0, 10)) {
      const cx = pred[0 * N + j];
      const cy = pred[1 * N + j];
      const bw = pred[2 * N + j];
      const bh = pred[3 * N + j];

      if (tag.startsWith('zoom_')) {
        if ((wx > 4 && cx < padX + 9) || (wx + ww < W - 4 && cx > padX + nw - 9)) continue;
        if ((wy > 4 && cy < padY + 9) || (wy + wh < H - 4 && cy > padY + nh - 9)) continue;
      }

      const bx0 = wx + ((cx - 0.5 * bw) - padX) / scale;
      const by0 = wy + ((cy - 0.5 * bh) - padY) / scale;
      const bx1 = wx + ((cx + 0.5 * bw) - padX) / scale;
      const by1 = wy + ((cy + 0.5 * bh) - padY) / scale;

      let keypoints = [];
      const kpConfs = [];
      for (let ki = 0; ki < 4; ki++) {
        const kx = wx + (pred[(5 + ki * 3) * N + j] - padX) / scale;
        const ky = wy + (pred[(6 + ki * 3) * N + j] - padY) / scale;
        const kv = pred[(7 + ki * 3) * N + j];
        keypoints.push([kx, ky]);
        kpConfs.push(kv);
      }

      if (Math.min(kpConfs[0], kpConfs[3]) < 0.50 || kpConfs[1] < 0.42) continue;
      if (keypoints[0][1] > 0.78 * H || keypoints[0][1] < 0.14 * H) continue;

      const [k0, k1, k2, k3] = keypoints;
      const ax = k2[0] - k0[0], ay = k2[1] - k0[1];
      const sx = k1[0] - k0[0], sy = k1[1] - k0[1];
      const rx = k3[0] - k0[0], ry = k3[1] - k0[1];
      const axL = Math.hypot(ax, ay);
      const stL = Math.hypot(sx, sy);
      const rPx = Math.hypot(rx, ry);

      if (rPx < Math.max(10, 0.030 * Math.min(H, W)) || rPx > 0.56 * Math.max(H, W) || axL > 2.02 * rPx) continue;
      if (axL >= 0.18 * rPx) {
        if (Math.abs(rx * ax + ry * ay) / Math.max(1e-6, rPx * axL) > 0.64) continue;
        if (Math.abs(ay) > 0.90 * Math.max(1.0, Math.abs(ax))) continue;
      }

      const inwardShaft = (k0[0] > 0.58 * W && ax < -0.12 * rPx) || (k0[0] < 0.42 * W && ax > 0.12 * rPx);
      let outwardMult = 1.0;
      if (inwardShaft) {
        keypoints = [
          k0,
          [k0[0] - 0.24 * ax, k0[1] - 0.24 * ay],
          [k0[0] - 0.58 * ax, k0[1] - 0.58 * ay],
          k3,
        ];
        outwardMult = 0.45;
      } else if (axL >= 0.18 * rPx && (sx * ax + sy * ay < -0.08 * axL * rPx || stL > 1.18 * axL)) {
        continue;
      }

      const warped = warpSleeveToTensor(frameCanvas, keypoints, 384, 192);
      const qCrop = scoreRectifiedPlateBlob(warped.blob, 384, 192);
      if (qCrop < 0.25) continue;

      const sinYaw = warped.geom[3];
      const edgeClip = (bx0 < 3 || bx1 > W - 3) ? 0.72 : 1.0;
      const sizeFactor = Math.min(1.16, 0.74 + 1.6 * (rPx / Math.max(1, Math.min(H, W))));
      const motionE = boxMotionEnergy(mGrid, [bx0, by0, bx1, by1]);
      const motionMult = mGrid ? (motionE >= 0.12 ? (0.28 + 1.55 * Math.pow(Math.min(1, motionE), 1.35)) : 0.14) : 1.0;
      const cyOrig = keypoints[0][1];
      const poseMult = yCenter != null ? (1.0 - 0.48 * Math.min(1, Math.abs(cyOrig - yCenter) / (0.36 * H))) : 1.0;
      const rankScore = conf * Math.pow(qCrop, 1.35) * outwardMult * motionMult * poseMult * (0.45 + 0.55 * sinYaw) * edgeClip * sizeFactor;

      rawDets.push({
        tag,
        rawConf: conf,
        conf: rankScore,
        qCrop,
        outwardMult,
        rPx,
        bbox: [bx0, by0, bx1, by1],
        keypoints,
        warped,
      });
    }
  }

  rawDets.sort((a, b) => b.conf - a.conf);
  const finalDets = [];
  for (const d of rawDets) {
    const [ax0, ay0, ax1, ay1] = d.bbox;
    const aArea = Math.max(1, (ax1 - ax0) * (ay1 - ay0));
    let dup = false;
    for (const f of finalDets) {
      const [fx0, fy0, fx1, fy1] = f.bbox;
      const ix0 = Math.max(ax0, fx0), iy0 = Math.max(ay0, fy0);
      const ix1 = Math.min(ax1, fx1), iy1 = Math.min(ay1, fy1);
      const inter = Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
      const fArea = Math.max(1, (fx1 - fx0) * (fy1 - fy0));
      const iou = inter / (aArea + fArea - inter + 1e-6);
      const rEst = Math.max(16, f.rPx, d.rPx);
      const hubDist = Math.hypot(d.keypoints[0][0] - f.keypoints[0][0], d.keypoints[0][1] - f.keypoints[0][1]);
      if (iou > 0.38 || hubDist < 0.75 * rEst) {
        dup = true;
        break;
      }
    }
    if (!dup) finalDets.push(d);
  }

  if (!finalDets.length) return [];
  const primary = finalDets[0];
  const pK0 = primary.keypoints[0];
  const pVx = primary.keypoints[2][0] - pK0[0];
  const pVy = primary.keypoints[2][1] - pK0[1];
  const pAx = Math.hypot(pVx, pVy);
  const bux = pAx > 4 ? pVx / pAx : (pK0[0] > 0.5 * W ? 1 : -1);
  const buy = pAx > 4 ? pVy / pAx : 0;
  const partners = [];
  for (const d of finalDets.slice(1)) {
    if ((d.qCrop ?? 0) < 0.40) continue;
    const dK0 = d.keypoints[0];
    const dDx = d.keypoints[2][0] - dK0[0];
    const sepX = Math.abs(dK0[0] - pK0[0]);
    const dx = dK0[0] - pK0[0];
    const dy = dK0[1] - pK0[1];
    const along = dx * bux + dy * buy;
    const perp = Math.abs(-dx * buy + dy * bux);
    const rRatio = Math.max(primary.rPx, d.rPx) / Math.max(1, Math.min(primary.rPx, d.rPx));
    if (sepX < 0.22 * W || along > -1.2 * primary.rPx || perp > 0.55 * Math.max(primary.rPx, d.rPx)) continue;
    if (rRatio > 1.75 || pVx * dDx > 0) continue;
    partners.push(d);
  }
  return [primary, partners[0]].filter(Boolean);
}

/**
 * Jointly decodes 1..4 sleeve views with monotonic beam search + 415 mm Olympic sleeve physics.
 * Exported for deterministic unit testing in Node as well as browser execution.
 */
export function decodeConsensusLoad(views) {
  if (!Array.isArray(views) || views.length === 0) return null;

  let wSum = 0;
  for (const v of views) wSum += Math.max(1e-6, v.obsWeight || 1);

  const slotProbs = Array.from({ length: 8 }, () => new Float64Array(17));
  const unitProbs = new Float64Array(2);
  const styleProbs = new Float64Array(6);
  let fSleeve = 0;
  let estCount = 0;

  for (const v of views) {
    const w = Math.max(1e-6, v.obsWeight || 1) / wSum;
    for (let s = 0; s < 8; s++) {
      for (let c = 0; c < 17; c++) slotProbs[s][c] += w * v.slotProbs[s][c];
    }
    unitProbs[0] += w * v.unitProbs[0];
    unitProbs[1] += w * v.unitProbs[1];
    for (let st = 0; st < 6; st++) styleProbs[st] += w * v.styleProbs[st];
    fSleeve += w * v.sleeveFill;
    estCount += w * v.plateCount;
  }

  const isLb = unitProbs[1] > unitProbs[0];
  const unit = isLb ? 'lb' : 'kg';
  const allowed = [0, ...(isLb ? [10, 11, 12, 13, 14, 15, 16] : [1, 2, 3, 4, 5, 6, 7, 8, 9])];
  const validStyles = isLb ? [3, 4, 5] : [0, 1, 2];
  let bestStyle = validStyles[0];
  for (const si of validStyles) {
    if (styleProbs[si] > styleProbs[bestStyle]) bestStyle = si;
  }

  let beam = [{ lp: 0, seq: [], lastW: 1e9 }];
  for (let slotI = 0; slotI < 8; slotI++) {
    const pRow = slotProbs[slotI];
    const topC = [...allowed].sort((a, b) => pRow[b] - pRow[a]).slice(0, 5);
    const nextBeam = [];
    for (const item of beam) {
      const alreadyEmpty = item.seq.length > 0 && item.seq[item.seq.length - 1] === 0;
      for (const c of topC) {
        if (alreadyEmpty && c !== 0) continue;
        const wVal = SLOT_WEIGHT_VALUE[c];
        if (c !== 0 && wVal > item.lastW + 1e-3) continue;
        nextBeam.push({
          lp: item.lp + Math.log(Math.max(1e-6, pRow[c])),
          seq: [...item.seq, c],
          lastW: c !== 0 ? wVal : 0,
        });
      }
    }
    nextBeam.sort((a, b) => b.lp - a.lp);
    beam = nextBeam.slice(0, 24);
  }

  let bestScore = -Infinity;
  let bestSeq = null;
  for (const item of beam) {
    const nonEmpty = item.seq.filter((c) => c !== 0);
    if (!nonEmpty.length) continue;
    let expFill = 0;
    const baseW = SLOT_WEIGHT_VALUE[nonEmpty[0]];
    const subCounts = new Map();
    let nonCanonicalPen = 0;
    for (const c of nonEmpty) {
      expFill += plateThicknessFrac(c, bestStyle);
      const wv = SLOT_WEIGHT_VALUE[c];
      if (wv < baseW - 1e-3) {
        const nextCnt = (subCounts.get(wv) || 0) + 1;
        subCounts.set(wv, nextCnt);
        if (nextCnt >= 2 && (wv * nextCnt >= baseW - 5.1)) {
          nonCanonicalPen += 0.65;
        }
      }
    }
    const fillErr = expFill - fSleeve;
    const cntErr = nonEmpty.length - estCount;
    const physScore = item.lp - 28.0 * fillErr * fillErr - 1.15 * cntErr * cntErr - nonCanonicalPen;
    if (physScore > bestScore) {
      bestScore = physScore;
      bestSeq = nonEmpty;
    }
  }
  if (!bestSeq?.length) return null;

  const platesPerSide = [];
  for (const c of bestSeq) {
    const wVal = SLOT_WEIGHT_VALUE[c];
    const prev = platesPerSide[platesPerSide.length - 1];
    if (prev && Math.abs(prev.weight - wVal) < 1e-4) {
      prev.count += 1;
    } else {
      platesPerSide.push({ weight: wVal, count: 1, cls: SLOT_CLASSES[c] });
    }
  }

  const barWeight = isLb ? 45 : 20;
  let perSide = 0;
  for (const p of platesPerSide) perSide += p.weight * p.count;
  const total = barWeight + 2 * perSide;
  const kg = toKg(total, unit);

  let slotConfSum = 0;
  let expFill = 0;
  for (let i = 0; i < bestSeq.length; i++) {
    slotConfSum += slotProbs[i][bestSeq[i]];
    expFill += plateThicknessFrac(bestSeq[i], bestStyle);
  }
  const slotConf = slotConfSum / bestSeq.length;
  const fillAgree = Math.max(0, 1 - Math.abs(expFill - fSleeve) * 3.0);
  const confidence = Math.max(0.25, Math.min(0.98, 0.55 * slotConf + 0.25 * Math.max(unitProbs[0], unitProbs[1]) + 0.20 * fillAgree));

  const fmt = (v) => (Math.round(v * 100) / 100).toString();
  const bd = platesPerSide.map((p) => `${p.count}×${fmt(p.weight)}`).join(' + ');
  const summary = `${bd} per side + ${fmt(barWeight)} bar`;
  const sliceAudit = bestSeq.map((c, idx) => `#${idx + 1}:${SLOT_CLASSES[c]}`).join(' → ');

  return {
    unit,
    total,
    kg,
    barWeight,
    platesPerSide,
    confidence: Math.round(confidence * 1000) / 1000,
    summary,
    plateStyle: PLATE_STYLES[bestStyle],
    sleeveFillPct: Math.round(fSleeve * 1000) / 10,
    sliceAudit,
    model: 'yolo11n-pose+plate-metrology-onnx',
  };
}

/**
 * Runs complete 2-stage on-device ONNX load estimation across stationary native stills (`top` & `rest`).
 * Returns `{ unit, total, kg, confidence, summary, plateStyle, sleeveFillPct, sliceAudit, model }` or `null`.
 */
export async function estimateClipLoadOnDevice(nativeStills, { pose = null, markers = null } = {}) {
  if (!nativeStills?.top?.canvas) return null;
  const ortCtx = await getLocalLoadModels();
  if (!ortCtx) return null;

  const { Tensor, plateSess } = ortCtx;
  const topCanvas = nativeStills.top.canvas;
  const restCanvas = nativeStills.rest?.canvas && nativeStills.rest.canvas !== topCanvas
    ? nativeStills.rest.canvas
    : null;

  // Estimate lifter's grip height at lockout & rest from 3D BlazePose if available
  let topBarY = null;
  let restBarY = null;
  if (pose?.gripPoints?.length && markers) {
    const gp = pose.gripPoints;
    const findY = (t) => {
      let best = gp[0], bd = Infinity;
      for (const p of gp) {
        const d = Math.abs(p.time - t);
        if (d < bd) { bd = d; best = p; }
      }
      return best?.smoothY ?? null;
    };
    topBarY = findY(nativeStills.top.time ?? markers.lockout);
    if (restCanvas) restBarY = findY(nativeStills.rest.time ?? markers.concentricOnset);
  }

  const runJob = async (primary, secondary, barY, weightBoost) => {
    const dets = await detectSleevesOnCanvas(ortCtx, primary, {
      secondaryCanvas: secondary,
      barNormY: barY,
    });
    for (const d of dets) {
      if (d.rawConf < 0.28) continue;
      const { blob, geom } = d.warped || warpSleeveToTensor(primary, d.keypoints, 384, 192);
      const imgTensor = new Tensor('float32', blob, [1, 3, 192, 384]);
      const geomTensor = new Tensor('float32', geom, [1, 5]);
      const outs = await plateSess.run({ image: imgTensor, geom: geomTensor });

      const sData = outs.slot_logits.data;   // [8 * 17]
      const uData = outs.unit_logits.data;   // [2]
      const stData = outs.style_logits.data; // [6]
      const metData = outs.metrology.data;   // [2]

      const slotProbs = [];
      for (let s = 0; s < 8; s++) {
        slotProbs.push(softmax1D(sData.subarray(s * 17, (s + 1) * 17)));
      }
      const unitProbs = softmax1D(uData);
      const styleProbs = softmax1D(stData);

      let slot1PlateCert = 0;
      for (let c = 1; c < 17; c++) {
        if (slotProbs[0][c] > slot1PlateCert) slot1PlateCert = slotProbs[0][c];
      }
      const sinYaw = geom[3];
      const obsWeight = d.conf * (0.25 + 0.75 * sinYaw) * Math.pow(0.12 + 0.88 * slot1PlateCert, 1.5) * weightBoost;

      views.push({
        obsWeight,
        slotProbs,
        unitProbs,
        styleProbs,
        sleeveFill: metData[0],
        plateCount: metData[1],
      });
    }
  };

  const views = [];
  await runJob(topCanvas, restCanvas, topBarY, 1.0);
  if (views.length === 0 && restCanvas) {
    await runJob(restCanvas, topCanvas, restBarY, 0.92);
  }

  return decodeConsensusLoad(views);
}
