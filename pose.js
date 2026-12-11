/**
 * RepCompare On-Device 3D Human Pose & Biomechanical Calibration Engine
 *
 * Uses Google MediaPipe Pose Landmarker (BlazePose GHUM 3D world landmarks in real meters + 2D
 * normalized image landmarks) entirely on-device via WebAssembly / WebGL (zero API key, zero upload):
 *
 *   1. True Barbell Center Depth Plane (Z_lifter):
 *      Tracks the lifter's left & right hands/wrists gripping the barbell shaft symmetrically around
 *      the lifter's sagittal plane — immune to oblique camera yaw where the near sleeve (Z_0 - ΔZ)
 *      and far sleeve (Z_0 + ΔZ) suffer opposite perspective magnification.
 *   2. 3D Camera-Angle-Invariant Joint Kinematics:
 *      Computes 3D hip, knee, elbow, and torso angles in metric GHUM world coordinates so standing
 *      lockout is detected right when joint extension finishes (eliminating top-hold tremor bleed and
 *      post-lockout backward lean-back).
 *   3. Multi-Segment 3D-to-2D Foreshortening-Corrected Metric Scale (metersPerNormY & bodyRulerNormY):
 *      Projects un-foreshortened rigid anatomical segments (upright torso, thigh, tibia) from 3D
 *      metric world space onto the upright 2D image plane, providing an angle-compensated physical
 *      meter scale AND an invariant per-lifter skeletal ruler across Video A and Video B.
 */

import { enrichTrackPoints } from './engine.js?v=18';

const MP_VISION_BUNDLE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
const MP_WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const MP_POSE_MODEL_LITE = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

// BlazePose landmark indices
const IDX = {
  NOSE: 0,
  L_SHOULDER: 11,
  R_SHOULDER: 12,
  L_ELBOW: 13,
  R_ELBOW: 14,
  L_WRIST: 15,
  R_WRIST: 16,
  L_PINKY: 17,
  R_PINKY: 18,
  L_INDEX: 19,
  R_INDEX: 20,
  L_HIP: 23,
  R_HIP: 24,
  L_KNEE: 25,
  R_KNEE: 26,
  L_ANKLE: 27,
  R_ANKLE: 28,
  L_HEEL: 29,
  R_HEEL: 30,
  L_FOOT: 31,
  R_FOOT: 32,
};

// Canonical adult anthropometric segment lengths (meters, ~1.76 m reference stature; also normalized
// against GHUM 3D world skeleton proportions so relative cross-clip scaling is exact for any lifter).
const REF_TORSO_M = 0.515; // hip center -> shoulder center
const REF_THIGH_M = 0.430; // hip -> knee
const REF_SHANK_M = 0.420; // knee -> ankle

let landmarkerPromise = null;

function withTimeout(promise, ms) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('pose-load-timeout')), ms);
    promise.then(
      (v) => { clearTimeout(t); resolve(v); },
      (e) => { clearTimeout(t); reject(e); }
    );
  });
}

function prefersCpuDelegate() {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return true;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '')
      : String(gl.getParameter(gl.RENDERER) || '');
    return /SwiftShader|llvmpipe|Software|Microsoft Basic Render/i.test(renderer);
  } catch {
    return false;
  }
}

function withCleanTfliteConsole(fn) {
  if (typeof console === 'undefined' || typeof console.error !== 'function') return fn();
  const origErr = console.error;
  console.error = (...args) => {
    if (typeof args[0] === 'string' && args[0].startsWith('INFO: Created TensorFlow Lite')) return;
    origErr.apply(console, args);
  };
  const restore = () => {
    if (console.error !== origErr) console.error = origErr;
  };
  try {
    const out = fn();
    if (out && typeof out.then === 'function') {
      return out.finally(restore);
    }
    restore();
    return out;
  } catch (e) {
    restore();
    throw e;
  }
}

async function getPoseLandmarker() {
  if (typeof window === 'undefined' || typeof document === 'undefined') return null;
  if (landmarkerPromise) return landmarkerPromise;

  landmarkerPromise = (async () => {
    try {
      const mp = await withTimeout(import(MP_VISION_BUNDLE), 7000);
      const { FilesetResolver, PoseLandmarker } = mp;
      const vision = await withTimeout(FilesetResolver.forVisionTasks(MP_WASM_ROOT), 7000);
      const delegates = prefersCpuDelegate() ? ['CPU', 'GPU'] : ['GPU', 'CPU'];
      for (const delegate of delegates) {
        try {
          const lm = await withCleanTfliteConsole(() => withTimeout(PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: MP_POSE_MODEL_LITE,
              delegate,
            },
            runningMode: 'IMAGE',
            numPoses: 1,
            minPoseDetectionConfidence: 0.45,
            minPosePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          }), 8000));
          return lm;
        } catch {
          // fall through to alternate delegate
        }
      }
      return null;
    } catch {
      landmarkerPromise = null;
      return null;
    }
  })();

  return landmarkerPromise;
}

function visOf(lm) {
  if (!lm) return 0;
  return Number.isFinite(lm.visibility) ? lm.visibility : 0.8;
}

function angle3D(a, b, c) {
  if (!a || !b || !c) return null;
  const ux = a.x - b.x, uy = a.y - b.y, uz = (a.z || 0) - (b.z || 0);
  const vx = c.x - b.x, vy = c.y - b.y, vz = (c.z || 0) - (b.z || 0);
  const nu = Math.hypot(ux, uy, uz);
  const nv = Math.hypot(vx, vy, vz);
  if (nu < 1e-5 || nv < 1e-5) return null;
  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy + uz * vz) / (nu * nv)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function median(arr) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function interpLinear(tGrid, tSrc, vSrc) {
  if (!tSrc.length) return tGrid.map(() => null);
  return tGrid.map((t) => {
    if (t <= tSrc[0]) return vSrc[0];
    if (t >= tSrc[tSrc.length - 1]) return vSrc[vSrc.length - 1];
    let lo = 0, hi = tSrc.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (tSrc[mid] <= t) lo = mid;
      else hi = mid;
    }
    const f = (t - tSrc[lo]) / Math.max(1e-6, tSrc[hi] - tSrc[lo]);
    const a = vSrc[lo], b = vSrc[hi];
    return a != null && b != null ? a + f * (b - a) : (a ?? b ?? null);
  });
}

/**
 * Pure biomechanical & 3D projective metric calibration from per-frame BlazePose landmarks.
 * `poseSamples`: Array of `{ time, landmarks, worldLandmarks }` on ALREADY-UPRIGHT frames (`uprightW × uprightH`).
 * `allTimes`: Full kinematic timestamp grid (`20–30 fps`) to interpolate onto.
 */
export function computePoseBiomechanicsFromLandmarks(poseSamples, allTimes, uprightW, uprightH, sampleFPS = 20) {
  if (!Array.isArray(poseSamples) || poseSamples.length < 5 || !Array.isArray(allTimes) || allTimes.length < 5) {
    return null;
  }
  const aspect = Math.max(0.3, Math.min(3.5, (uprightW || 720) / Math.max(1, uprightH || 1280)));

  const validGrip = [];
  const validAngles = [];
  const floorYs = [];
  const stanceRatios = [];
  const scaleObsUpright = [];
  const scaleObsAll = [];      // meters per normY at Z_lifter
  const torsoRulerObs = [];    // un-foreshortened upright torso length in normY-equivalent units
  const shankRulerObs = [];    // un-foreshortened tibia length in normY-equivalent units

  // First pass: measure subject's consistent 3D GHUM bone lengths so GHUM-to-anthropometric
  // normalization is jitter-free across frames.
  const ghumTorso3D = [];
  const ghumThigh3D = [];
  const ghumShank3D = [];

  for (const s of poseSamples) {
    const W = s.worldLandmarks;
    const L = s.landmarks;
    if (!W || W.length < 29 || !L || L.length < 29) continue;
    const dist3 = (i, j) => Math.hypot(W[i].x - W[j].x, W[i].y - W[j].y, (W[i].z || 0) - (W[j].z || 0));
    if (visOf(L[IDX.L_SHOULDER]) > 0.5 && visOf(L[IDX.R_SHOULDER]) > 0.5 && visOf(L[IDX.L_HIP]) > 0.5 && visOf(L[IDX.R_HIP]) > 0.5) {
      const shMid = {
        x: 0.5 * (W[IDX.L_SHOULDER].x + W[IDX.R_SHOULDER].x),
        y: 0.5 * (W[IDX.L_SHOULDER].y + W[IDX.R_SHOULDER].y),
        z: 0.5 * ((W[IDX.L_SHOULDER].z || 0) + (W[IDX.R_SHOULDER].z || 0)),
      };
      const hpMid = {
        x: 0.5 * (W[IDX.L_HIP].x + W[IDX.R_HIP].x),
        y: 0.5 * (W[IDX.L_HIP].y + W[IDX.R_HIP].y),
        z: 0.5 * ((W[IDX.L_HIP].z || 0) + (W[IDX.R_HIP].z || 0)),
      };
      const dT = Math.hypot(shMid.x - hpMid.x, shMid.y - hpMid.y, shMid.z - hpMid.z);
      if (dT > 0.25 && dT < 0.85) ghumTorso3D.push(dT);
    }
    for (const [hI, kI, aI] of [[IDX.L_HIP, IDX.L_KNEE, IDX.L_ANKLE], [IDX.R_HIP, IDX.R_KNEE, IDX.R_ANKLE]]) {
      if (visOf(L[hI]) > 0.55 && visOf(L[kI]) > 0.55) {
        const d = dist3(hI, kI);
        if (d > 0.22 && d < 0.70) ghumThigh3D.push(d);
      }
      if (visOf(L[kI]) > 0.55 && visOf(L[aI]) > 0.55) {
        const d = dist3(kI, aI);
        if (d > 0.22 && d < 0.68) ghumShank3D.push(d);
      }
    }
  }

  const medGhumTorso = median(ghumTorso3D) || REF_TORSO_M;
  const medGhumThigh = median(ghumThigh3D) || REF_THIGH_M;
  const medGhumShank = median(ghumShank3D) || REF_SHANK_M;
  // Blend 65% GHUM subject-specific 3D meter prediction + 35% canonical adult segment prior to damp monocular global-scale bias
  const torsoMeters = 0.65 * medGhumTorso + 0.35 * REF_TORSO_M;
  const thighMeters = 0.65 * medGhumThigh + 0.35 * REF_THIGH_M;
  const shankMeters = 0.65 * medGhumShank + 0.35 * REF_SHANK_M;

  for (const s of poseSamples) {
    const L = s.landmarks;
    const W = s.worldLandmarks;
    if (!L || L.length < 29) continue;

    // 1. Barbell Grip Center (midpoint of left & right hand/wrist on the shaft -> exact depth Z_lifter!)
    const handPoint = (wIdx, iIdx, pIdx) => {
      const lw = L[wIdx];
      if (!lw || visOf(lw) < 0.35) return null;
      const li = L[iIdx], lp = L[pIdx];
      let x = lw.x, y = 1 - lw.y, wSum = 0.62;
      x *= 0.62; y *= 0.62;
      if (li && visOf(li) >= 0.35) { x += 0.22 * li.x; y += 0.22 * (1 - li.y); wSum += 0.22; }
      if (lp && visOf(lp) >= 0.35) { x += 0.16 * lp.x; y += 0.16 * (1 - lp.y); wSum += 0.16; }
      return { x: x / wSum, y: y / wSum, vis: visOf(lw) };
    };
    const hL = handPoint(IDX.L_WRIST, IDX.L_INDEX, IDX.L_PINKY);
    const hR = handPoint(IDX.R_WRIST, IDX.R_INDEX, IDX.R_PINKY);
    if (hL && hR && Math.min(hL.vis, hR.vis) >= 0.42) {
      const worldY = W && W[IDX.L_WRIST] && W[IDX.R_WRIST]
        ? -0.5 * (W[IDX.L_WRIST].y + W[IDX.R_WRIST].y)
        : null;
      validGrip.push({
        time: s.time,
        x: 0.5 * (hL.x + hR.x),
        y: 0.5 * (hL.y + hR.y),
        gripSpanX: Math.abs(hR.x - hL.x),
        worldY,
        conf: 0.5 * (hL.vis + hR.vis),
      });
    } else if (hL || hR) {
      const h = hL || hR;
      if (h.vis >= 0.62) {
        validGrip.push({ time: s.time, x: h.x, y: h.y, gripSpanX: null, worldY: null, conf: h.vis * 0.75 });
      }
    }

    // 2. Shoe-sole / floor ground plane
    const footCandidates = [IDX.L_HEEL, IDX.R_HEEL, IDX.L_FOOT, IDX.R_FOOT, IDX.L_ANKLE, IDX.R_ANKLE]
      .map((idx) => (L[idx] && visOf(L[idx]) >= 0.48 ? 1 - L[idx].y : null))
      .filter((v) => v != null && v > 0.01 && v < 0.65);
    if (footCandidates.length >= 2) {
      floorYs.push(Math.min(...footCandidates));
    }

    // 3. 3D Joint Extension Angles (camera-angle invariant!)
    const src = W && W.length >= 29 ? W : L;
    const hipL = visOf(L[IDX.L_SHOULDER]) > 0.4 && visOf(L[IDX.L_HIP]) > 0.4 && visOf(L[IDX.L_KNEE]) > 0.4
      ? angle3D(src[IDX.L_SHOULDER], src[IDX.L_HIP], src[IDX.L_KNEE]) : null;
    const hipR = visOf(L[IDX.R_SHOULDER]) > 0.4 && visOf(L[IDX.R_HIP]) > 0.4 && visOf(L[IDX.R_KNEE]) > 0.4
      ? angle3D(src[IDX.R_SHOULDER], src[IDX.R_HIP], src[IDX.R_KNEE]) : null;
    const kneeL = visOf(L[IDX.L_HIP]) > 0.4 && visOf(L[IDX.L_KNEE]) > 0.4 && visOf(L[IDX.L_ANKLE]) > 0.4
      ? angle3D(src[IDX.L_HIP], src[IDX.L_KNEE], src[IDX.L_ANKLE]) : null;
    const kneeR = visOf(L[IDX.R_HIP]) > 0.4 && visOf(L[IDX.R_KNEE]) > 0.4 && visOf(L[IDX.R_ANKLE]) > 0.4
      ? angle3D(src[IDX.R_HIP], src[IDX.R_KNEE], src[IDX.R_ANKLE]) : null;
    const elbL = visOf(L[IDX.L_SHOULDER]) > 0.4 && visOf(L[IDX.L_ELBOW]) > 0.4 && visOf(L[IDX.L_WRIST]) > 0.4
      ? angle3D(src[IDX.L_SHOULDER], src[IDX.L_ELBOW], src[IDX.L_WRIST]) : null;
    const elbR = visOf(L[IDX.R_SHOULDER]) > 0.4 && visOf(L[IDX.R_ELBOW]) > 0.4 && visOf(L[IDX.R_WRIST]) > 0.4
      ? angle3D(src[IDX.R_SHOULDER], src[IDX.R_ELBOW], src[IDX.R_WRIST]) : null;

    const avg2 = (a, b, wa = 1, wb = 1) => {
      if (a != null && b != null) return (a * wa + b * wb) / (wa + wb);
      return a ?? b ?? null;
    };
    const hipDeg = avg2(hipL, hipR, visOf(L[IDX.L_HIP]), visOf(L[IDX.R_HIP]));
    const kneeDeg = avg2(kneeL, kneeR, visOf(L[IDX.L_KNEE]), visOf(L[IDX.R_KNEE]));
    const elbowDeg = avg2(elbL, elbR, visOf(L[IDX.L_ELBOW]), visOf(L[IDX.R_ELBOW]));

    let torsoDeg = null;
    if (W && W[IDX.L_SHOULDER] && W[IDX.R_SHOULDER] && W[IDX.L_HIP] && W[IDX.R_HIP]) {
      const dx = 0.5 * (W[IDX.L_SHOULDER].x + W[IDX.R_SHOULDER].x) - 0.5 * (W[IDX.L_HIP].x + W[IDX.R_HIP].x);
      const dy = 0.5 * (W[IDX.L_SHOULDER].y + W[IDX.R_SHOULDER].y) - 0.5 * (W[IDX.L_HIP].y + W[IDX.R_HIP].y);
      const dz = 0.5 * ((W[IDX.L_SHOULDER].z || 0) + (W[IDX.R_SHOULDER].z || 0)) - 0.5 * ((W[IDX.L_HIP].z || 0) + (W[IDX.R_HIP].z || 0));
      const len = Math.hypot(dx, dy, dz);
      if (len > 1e-4) torsoDeg = (Math.acos(Math.max(-1, Math.min(1, -dy / len))) * 180) / Math.PI;
    }

    if (hipDeg != null || kneeDeg != null || elbowDeg != null) {
      validAngles.push({ time: s.time, hipDeg, kneeDeg, elbowDeg, torsoDeg });
    }

    // 4. Foreshortening-Corrected 3D-to-2D Metric Scale at Lifter/Bar-Center Plane Z_lifter
    if (W && W.length >= 29) {
      const measureSeg = (p2dA, p2dB, p3dA, p3dB, metricLenM, visMin) => {
        if (visMin < 0.55) return null;
        const du = (p2dA.x - p2dB.x) * aspect;
        const dv = (1 - p2dA.y) - (1 - p2dB.y);
        const len2D = Math.hypot(du, dv);
        if (len2D < 0.045 || len2D > 0.65) return null;

        const dx3 = p3dA.x - p3dB.x;
        const dy3 = p3dA.y - p3dB.y;
        const dz3 = (p3dA.z || 0) - (p3dB.z || 0);
        const len3D = Math.hypot(dx3, dy3, dz3);
        if (len3D < 0.15) return null;
        // Out-of-plane foreshortening factor cos(ψ) = frontal_plane_len / 3D_len
        const cosPsi = Math.hypot(dx3, dy3) / len3D;
        if (cosPsi < 0.76) return null; // skip segments pointing strongly toward/away from camera!
        const unforeshortenedNormY = len2D / cosPsi;
        const mPerNormY = (metricLenM * cosPsi) / len2D;
        if (mPerNormY < 1.1 || mPerNormY > 8.5) return null;
        return { mPerNormY, unforeshortenedNormY, cosPsi, weight: visMin * cosPsi };
      };

      // Upright torso midpoint (hipMid -> shoulderMid): zero left/right depth offset, sits right at Z_lifter!
      const vTorso = Math.min(visOf(L[IDX.L_SHOULDER]), visOf(L[IDX.R_SHOULDER]), visOf(L[IDX.L_HIP]), visOf(L[IDX.R_HIP]));
      if (vTorso >= 0.55) {
        const sh2 = { x: 0.5 * (L[IDX.L_SHOULDER].x + L[IDX.R_SHOULDER].x), y: 0.5 * (L[IDX.L_SHOULDER].y + L[IDX.R_SHOULDER].y) };
        const hp2 = { x: 0.5 * (L[IDX.L_HIP].x + L[IDX.R_HIP].x), y: 0.5 * (L[IDX.L_HIP].y + L[IDX.R_HIP].y) };
        const sh3 = { x: 0.5 * (W[IDX.L_SHOULDER].x + W[IDX.R_SHOULDER].x), y: 0.5 * (W[IDX.L_SHOULDER].y + W[IDX.R_SHOULDER].y), z: 0.5 * ((W[IDX.L_SHOULDER].z || 0) + (W[IDX.R_SHOULDER].z || 0)) };
        const hp3 = { x: 0.5 * (W[IDX.L_HIP].x + W[IDX.R_HIP].x), y: 0.5 * (W[IDX.L_HIP].y + W[IDX.R_HIP].y), z: 0.5 * ((W[IDX.L_HIP].z || 0) + (W[IDX.R_HIP].z || 0)) };
        const obsT = measureSeg(sh2, hp2, sh3, hp3, torsoMeters, vTorso);
        if (obsT) {
          scaleObsAll.push(obsT.mPerNormY, obsT.mPerNormY);
          if (obsT.cosPsi >= 0.88) {
            scaleObsUpright.push(obsT.mPerNormY, obsT.mPerNormY);
            torsoRulerObs.push(obsT.unforeshortenedNormY);
          }
        }
      }

      // Average left & right shanks (cancels oblique left/right leg depth offset!)
      const shL = measureSeg(L[IDX.L_KNEE], L[IDX.L_ANKLE], W[IDX.L_KNEE], W[IDX.L_ANKLE], shankMeters, Math.min(visOf(L[IDX.L_KNEE]), visOf(L[IDX.L_ANKLE])));
      const shR = measureSeg(L[IDX.R_KNEE], L[IDX.R_ANKLE], W[IDX.R_KNEE], W[IDX.R_ANKLE], shankMeters, Math.min(visOf(L[IDX.R_KNEE]), visOf(L[IDX.R_ANKLE])));
      if (shL && shR) {
        const centerShankScale = 0.5 * (shL.mPerNormY + shR.mPerNormY);
        scaleObsAll.push(centerShankScale);
        if (Math.min(shL.cosPsi, shR.cosPsi) >= 0.88) {
          scaleObsUpright.push(centerShankScale);
          shankRulerObs.push((2 * shL.unforeshortenedNormY * shR.unforeshortenedNormY) / (shL.unforeshortenedNormY + shR.unforeshortenedNormY));
        }
      }

      // Average left & right thighs when extended (near standing)
      if ((kneeDeg ?? 0) >= 152) {
        const thL = measureSeg(L[IDX.HIP ?? IDX.L_HIP], L[IDX.L_KNEE], W[IDX.L_HIP], W[IDX.L_KNEE], thighMeters, Math.min(visOf(L[IDX.L_HIP]), visOf(L[IDX.L_KNEE])));
        const thR = measureSeg(L[IDX.R_HIP], L[IDX.R_KNEE], W[IDX.R_HIP], W[IDX.R_KNEE], thighMeters, Math.min(visOf(L[IDX.R_HIP]), visOf(L[IDX.R_KNEE])));
        if (thL && thR) {
          const centerThighScale = 0.5 * (thL.mPerNormY + thR.mPerNormY);
          scaleObsAll.push(centerThighScale);
          if (Math.min(thL.cosPsi, thR.cosPsi) >= 0.88) scaleObsUpright.push(centerThighScale);
        }
      }

      // Stance width ratio (distinguishes wide-stance Sumo vs narrow Conventional deadlift!)
      if (visOf(L[IDX.L_ANKLE]) > 0.55 && visOf(L[IDX.R_ANKLE]) > 0.55 && visOf(L[IDX.L_HIP]) > 0.55 && visOf(L[IDX.R_HIP]) > 0.55) {
        const ankleSpan = Math.hypot((L[IDX.L_ANKLE].x - L[IDX.R_ANKLE].x) * aspect, L[IDX.L_ANKLE].y - L[IDX.R_ANKLE].y);
        const hipSpan = Math.max(0.03, Math.hypot((L[IDX.L_HIP].x - L[IDX.R_HIP].x) * aspect, L[IDX.L_HIP].y - L[IDX.R_HIP].y));
        stanceRatios.push(ankleSpan / hipSpan);
      }
    }
  }

  const scaleObs = scaleObsUpright.length >= 4 ? scaleObsUpright : scaleObsAll;
  if (validGrip.length < 4 && scaleObs.length < 3) return null;

  // Interpolate 2D grip trajectory onto full `allTimes` kinematic grid
  let gripPoints = null;
  let meanGripConf = 0;
  if (validGrip.length >= 4) {
    const tG = validGrip.map((g) => g.time);
    const gx = interpLinear(allTimes, tG, validGrip.map((g) => g.x));
    const gy = interpLinear(allTimes, tG, validGrip.map((g) => g.y));
    const gc = interpLinear(allTimes, tG, validGrip.map((g) => g.conf));
    const rawPts = allTimes.map((t, i) => ({
      time: t,
      x: gx[i] ?? 0.5,
      y: gy[i] ?? 0.5,
      smoothY: gy[i] ?? 0.5,
      velocityNormY: 0,
      confidence: gc[i] ?? 0.5,
    }));
    gripPoints = enrichTrackPoints(rawPts, sampleFPS);
    meanGripConf = validGrip.reduce((a, b) => a + b.conf, 0) / validGrip.length;
  }

  // Interpolate 3D joint angles onto full `allTimes` grid
  let angles = null;
  if (validAngles.length >= 4) {
    const tA = validAngles.map((a) => a.time);
    angles = {
      times: allTimes,
      hipDeg: interpLinear(allTimes, tA, validAngles.map((a) => a.hipDeg)),
      kneeDeg: interpLinear(allTimes, tA, validAngles.map((a) => a.kneeDeg)),
      elbowDeg: interpLinear(allTimes, tA, validAngles.map((a) => a.elbowDeg)),
      torsoDeg: interpLinear(allTimes, tA, validAngles.map((a) => a.torsoDeg)),
    };
  }

  const metersPerNormY = median(scaleObs);
  const medTorsoNormY = median(torsoRulerObs);
  const medShankNormY = median(shankRulerObs);
  // Invariant 1-meter body ruler in normY units (proportional to 1 / Z_lifter for this exact athlete)
  let bodyRulerNormY = null;
  if (medTorsoNormY && medShankNormY) {
    bodyRulerNormY = (medTorsoNormY + medShankNormY) / (REF_TORSO_M + REF_SHANK_M);
  } else if (medTorsoNormY) {
    bodyRulerNormY = medTorsoNormY / REF_TORSO_M;
  } else if (metersPerNormY) {
    bodyRulerNormY = 1 / metersPerNormY;
  }

  const spread = scaleObs.length >= 4
    ? (() => {
        const s = [...scaleObs].sort((a, b) => a - b);
        const iqr = s[Math.floor(s.length * 0.75)] - s[Math.floor(s.length * 0.25)];
        return iqr / Math.max(1e-4, metersPerNormY);
      })()
    : 0.25;
  const scaleConfidence = metersPerNormY
    ? Math.max(0.25, Math.min(0.95, (Math.min(1, scaleObs.length / 14)) * (1 - Math.min(0.6, spread * 1.4))))
    : 0;

  return {
    gripPoints,
    meanGripConf,
    gripSpanX: median(validGrip.map((g) => g.gripSpanX).filter((v) => v != null)),
    angles,
    floorY: median(floorYs),
    stanceWidthRatio: median(stanceRatios),
    poseScale: metersPerNormY ? {
      metersPerNormY,
      bodyRulerNormY,
      confidence: scaleConfidence,
      observations: scaleObs.length,
    } : null,
  };
}

/**
 * Runs on-device MediaPipe 3D Pose Landmarker across upright RGB frames captured during video analysis.
 * Never throws or blocks if offline or in Node CLI environments.
 */
export async function analyzePoseOnUprightFrames(uprightCanvases, sampleTimes, allTimes, uprightW, uprightH, sampleFPS = 20) {
  const m = Array.isArray(uprightCanvases) ? uprightCanvases.length : 0;
  if (m < 5) return null;
  const landmarker = await getPoseLandmarker();
  if (!landmarker) return null;

  // Evaluate even-strided anchor frames first, then fill odd frames within a 4.5s wall-clock budget
  // (hardware WebGL GPU finishes all 14 frames in ~60 ms; headless software WebGL stays snappy too).
  const order = [];
  for (let i = 0; i < m; i += 2) order.push(i);
  for (let i = 1; i < m; i += 2) order.push(i);

  const poseSamples = [];
  const tStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
  for (const i of order) {
    if (poseSamples.length >= 7 && ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - tStart) > 4500) {
      break;
    }
    const canvas = uprightCanvases[i];
    if (!canvas) continue;
    try {
      const res = withCleanTfliteConsole(() => landmarker.detect(canvas));
      const lm = res?.landmarks?.[0];
      const wlm = res?.worldLandmarks?.[0];
      if (lm && lm.length >= 29) {
        poseSamples.push({
          time: sampleTimes[i],
          landmarks: lm,
          worldLandmarks: wlm || null,
        });
      }
    } catch {
      // skip single frame decode hiccup
    }
  }
  poseSamples.sort((a, b) => a.time - b.time);

  return computePoseBiomechanicsFromLandmarks(poseSamples, allTimes, uprightW, uprightH, sampleFPS);
}
