/**
 * RepCompare Core Biomechanics, Tracking & Synchronization Engine (100% On-Device)
 *
 * - Unified per-clip rep anchors (`getRepAnchors`: start / bottom / lockout)
 * - Multi-candidate rigid barbell/plate tracker with strict reliability gating
 * - Vertical moving-pixel optical-flow fallback for accurate rep timestamps without fake torso dots
 * - Zero-phase Savitzky-Golay smoothing & VFR-safe local regression velocity
 * - Hardened multi-rep detector (sticking-point safe onset + guaranteed top-of-descent start)
 * - 5 alignment modes with zero dead-time tails and exact 0%-50%-100% phase normalization
 */

/**
 * Motion patterns are detected automatically from the bar trajectory — the user never picks a lift.
 *  - eccentricFirst: starts high, descends to a bottom, drives back up (squat, bench, …)
 *  - concentricFirst: starts low, drives up to lockout (deadlift, press from the shoulders, …)
 */
export const MOTION_PATTERNS = {
  eccentricFirst: { id: 'eccentricFirst', isConcentricFirst: false, onsetLabel: 'Bottom' },
  concentricFirst: { id: 'concentricFirst', isConcentricFirst: true, onsetLabel: 'Lift-off' },
};

/**
 * Velocity → RPE profiles using mean concentric velocity (MCV) at RPE 10 (mvt) and m/s per RPE
 * point (perRPE). Calibrated to trained-lifter MCV data (Helms et al. 2017: 1RM MCV ~0.10–0.14 m/s
 * bench, ~0.23–0.25 m/s squat, ~0.14 m/s deadlift) rather than novice/MPV tables, which run
 * ~0.05 m/s faster and overestimate RPE on experienced lifters.
 * `typicalROM` is only used to estimate speed from rep timing when no plate could be measured.
 */
export const RPE_PROFILES = {
  pressShortROM: { id: 'pressShortROM', label: 'bench-style', mvt: 0.12, perRPE: 0.06, typicalROM: 0.40 },
  squatLongROM: { id: 'squatLongROM', label: 'squat-style', mvt: 0.25, perRPE: 0.07, typicalROM: 0.60 },
  eccentricGeneric: { id: 'eccentricGeneric', label: 'descent-first', mvt: 0.18, perRPE: 0.06, typicalROM: 0.45 },
  pullFromFloor: { id: 'pullFromFloor', label: 'pull-style', mvt: 0.14, perRPE: 0.05, typicalROM: 0.55 },
};

/**
 * RTS / Tuchscherer RPE chart (as used by Helms et al.): %1RM for a single rep at RPE 5–10 in
 * half-point steps. A rep at RPE r with load L implies 1RM ≈ L / pct(r).
 */
export const RTS_PCT_1REP = [
  [5, 83.7], [5.5, 85.0], [6, 86.3], [6.5, 87.8], [7, 89.2], [7.5, 90.7],
  [8, 92.2], [8.5, 93.9], [9, 95.5], [9.5, 97.8], [10, 100],
];

export function rtsPercentForRPE(rpe) {
  const r = Math.max(5, Math.min(10, Number(rpe) || 0));
  for (let i = 1; i < RTS_PCT_1REP.length; i++) {
    const [r1, p1] = RTS_PCT_1REP[i];
    if (r <= r1) {
      const [r0, p0] = RTS_PCT_1REP[i - 1];
      return p0 + ((r - r0) / (r1 - r0)) * (p1 - p0);
    }
  }
  return 100;
}

/** Estimated 1RM (same unit as `load`) from one rep's load and RPE. Null when load is unknown. */
export function estimateOneRepMax(load, rpe) {
  if (!(load > 0) || !Number.isFinite(rpe)) return null;
  return load / (rtsPercentForRPE(rpe) / 100);
}

export const ALIGNMENT_MODES = [
  {
    id: 'concentricOnset',
    shortTitle: 'Drive',
    subtitle: 'Both drives start together in real time — best for speed & RPE',
    isRealTime: true,
  },
  {
    id: 'repStart',
    shortTitle: 'Start',
    subtitle: 'Both reps start together in real time — compare tempo & pauses',
    isRealTime: true,
  },
  {
    id: 'lockout',
    shortTitle: 'Lockout',
    subtitle: 'Both finish together in real time — see who started driving first',
    isRealTime: true,
  },
  {
    id: 'phaseNormalized',
    shortTitle: 'Phase',
    subtitle: 'Start → Bottom → Lockout warped together — compare form & bar path',
    isRealTime: false,
  },
];

/**
 * Classifies the motion pattern from the direction of the first large excursion away from the
 * starting bar height.
 */
export function classifyMotionPattern(points) {
  if (!points || points.length < 8) return 'eccentricFirst';
  const ys = points.map((p) => p.smoothY ?? p.y);
  const n = ys.length;
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const span = maxY - minY;
  if (span < 0.02) return 'eccentricFirst';
  const head = ys.slice(0, Math.max(3, Math.round(n * 0.08))).sort((a, b) => a - b);
  const startLevel = head[Math.floor(head.length / 2)];
  for (let i = 0; i < n; i++) {
    const d = ys[i] - startLevel;
    if (Math.abs(d) >= span * 0.35) return d < 0 ? 'eccentricFirst' : 'concentricFirst';
  }
  return (startLevel - minY) >= (maxY - startLevel) ? 'eccentricFirst' : 'concentricFirst';
}

export function chooseRPEProfile(pattern, romMeters) {
  if (pattern === 'concentricFirst') return RPE_PROFILES.pullFromFloor;
  if (romMeters != null) return romMeters < 0.50 ? RPE_PROFILES.pressShortROM : RPE_PROFILES.squatLongROM;
  return RPE_PROFILES.eccentricGeneric;
}

// MARK: - Single Source of Truth for Per-Clip Rep Anchors

/**
 * Canonical anchor extraction used by ALL alignment modes and metrics.
 * Guarantees Start <= Bottom < Lockout within [0, clip.duration].
 */
export function getRepAnchors(clip) {
  const dur = Math.max(0.15, clip.duration || 1);
  const clamped = clampMarkers(clip.markers, dur);
  const start = clamped.repStart;
  const bottom = clamped.concentricOnset;
  const lockout = clamped.lockout;
  return {
    start,
    bottom,
    lockout,
    eccDuration: Math.max(0, bottom - start),
    conDuration: Math.max(0.05, lockout - bottom),
    totalDuration: Math.max(0.05, lockout - start),
    clipDuration: dur,
  };
}

// MARK: - Signal Processing

function reflectedIndex(idx, count) {
  if (count <= 1) return 0;
  let i = idx;
  while (i < 0 || i >= count) {
    if (i < 0) i = -i;
    else if (i >= count) i = 2 * count - 2 - i;
  }
  return i;
}

export function savitzkyGolaySmooth(values, halfWindow) {
  const n = values.length;
  if (n < 5) return values.slice();
  const m = Math.max(2, Math.min(halfWindow, Math.floor((n - 1) / 2)));
  if (m < 2) return values.slice();

  const denom = (2 * m - 1) * (2 * m + 1) * (2 * m + 3);
  const c0 = 3 * m * m + 3 * m - 1;
  const weights = new Float64Array(2 * m + 1);
  for (let k = -m; k <= m; k++) {
    weights[k + m] = (3 * (c0 - 5 * k * k)) / denom;
  }

  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -m; k <= m; k++) {
      acc += weights[k + m] * values[reflectedIndex(i + k, n)];
    }
    out[i] = acc;
  }
  return out;
}

export function localRegressionVelocity(times, values, halfWindow) {
  const n = Math.min(times.length, values.length);
  if (n < 2) return new Array(n).fill(0);
  const m = Math.max(1, Math.min(halfWindow, Math.floor(n / 2)));
  const vel = new Array(n).fill(0);

  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - m);
    const hi = Math.min(n - 1, i + m);
    const count = hi - lo + 1;
    if (count < 2) continue;

    let meanT = 0;
    let meanY = 0;
    for (let j = lo; j <= hi; j++) {
      meanT += times[j];
      meanY += values[j];
    }
    meanT /= count;
    meanY /= count;

    let num = 0;
    let den = 0;
    for (let j = lo; j <= hi; j++) {
      const dt = times[j] - meanT;
      const dy = values[j] - meanY;
      num += dt * dy;
      den += dt * dt;
    }
    vel[i] = den > 1e-10 ? num / den : 0;
  }
  return vel;
}

export function enrichTrackPoints(rawPoints, sampleFPS = 20) {
  if (!rawPoints || rawPoints.length === 0) return [];
  const sorted = [...rawPoints].sort((a, b) => a.time - b.time);
  const times = sorted.map((p) => p.time);
  const ys = sorted.map((p) => p.y);
  const smoothHalf = Math.max(2, Math.min(6, Math.round(sampleFPS * 0.10)));
  const velHalf = Math.max(2, smoothHalf - 1);

  const smoothY = savitzkyGolaySmooth(ys, smoothHalf);
  const velY = localRegressionVelocity(times, smoothY, velHalf);

  return sorted.map((p, i) => ({
    ...p,
    smoothY: smoothY[i],
    velocityNormY: velY[i],
  }));
}

export function interpolatePoint(points, time) {
  if (!points || points.length === 0) return null;
  if (time <= points[0].time) return points[0];
  if (time >= points[points.length - 1].time) return points[points.length - 1];

  let lo = 0;
  let hi = points.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].time <= time) lo = mid;
    else hi = mid;
  }
  const p0 = points[lo];
  const p1 = points[hi];
  const dt = p1.time - p0.time;
  if (dt <= 1e-6) return p0;
  const u = (time - p0.time) / dt;
  return {
    time,
    x: p0.x + (p1.x - p0.x) * u,
    y: p0.y + (p1.y - p0.y) * u,
    smoothY: p0.smoothY + (p1.smoothY - p0.smoothY) * u,
    velocityNormY: p0.velocityNormY + (p1.velocityNormY - p0.velocityNormY) * u,
    confidence: Math.min(p0.confidence ?? 1, p1.confidence ?? 1),
  };
}

function interpolatedCrossingTime(times, values, idx0, idx1, threshold) {
  if (idx0 < 0 || idx1 < 0 || idx0 >= times.length || idx1 >= times.length) {
    return times[0] ?? 0;
  }
  const v0 = values[idx0] - threshold;
  const v1 = values[idx1] - threshold;
  const denom = v1 - v0;
  if (Math.abs(denom) <= 1e-9) return times[idx0];
  const frac = Math.max(0, Math.min(1, -v0 / denom));
  return times[idx0] + (times[idx1] - times[idx0]) * frac;
}

export function clampMarkers(markers, clipDuration) {
  const dur = Math.max(0.15, clipDuration);
  const repStart = Math.max(0, Math.min(markers.repStart, dur - 0.08));
  const concentricOnset = Math.max(repStart, Math.min(markers.concentricOnset, dur - 0.04));
  const lockout = Math.max(concentricOnset + 0.04, Math.min(markers.lockout, dur));
  return { repStart, concentricOnset, lockout };
}

// MARK: - Hardened Rep Detection

export function detectReps(points, pattern = 'auto', clipDuration) {
  const resolved = pattern === 'auto' ? classifyMotionPattern(points) : pattern;
  const isConcentricFirst = resolved === 'concentricFirst';
  const safeDur = Math.max(0.2, clipDuration);
  if (!points || points.length < 8) {
    return [fallbackRep(safeDur, isConcentricFirst)];
  }

  const times = points.map((p) => p.time);
  const ys = points.map((p) => p.smoothY);
  const vys = points.map((p) => p.velocityNormY);

  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const span = maxY - minY;
  if (span < 0.02) {
    return [fallbackRep(safeDur, isConcentricFirst)];
  }

  const detected = isConcentricFirst
    ? detectConcentricFirstReps(points, times, ys, vys, span, safeDur)
    : detectEccentricFirstReps(points, times, ys, vys, span, safeDur);

  return detected.length > 0 ? detected : [fallbackRep(safeDur, isConcentricFirst)];
}

export function primaryRepIndex(reps) {
  if (!reps || reps.length === 0) return 0;
  let bestIdx = 0;
  let bestProm = reps[0].prominence;
  for (let i = 1; i < reps.length; i++) {
    if (reps[i].prominence > bestProm * 1.12) {
      bestProm = reps[i].prominence;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function firstIndexAtOrAfter(times, target) {
  for (let i = 0; i < times.length; i++) {
    if (times[i] >= target) return i;
  }
  return 0;
}

function lastIndexAtOrBefore(times, target) {
  for (let i = times.length - 1; i >= 0; i--) {
    if (times[i] <= target) return i;
  }
  return Math.max(0, times.length - 1);
}

/**
 * Detects concentric lockout (end of the upward drive) from instantaneous bar speed rather than
 * peak position alone:
 *  - Uses median-3 filtered position (preserving sharp stops and sharp drop reversals without
 *    smearing velocity across a wide regression window).
 *  - Stops before any real descent (> 12 % drop from the running concentric top).
 *  - Picks the first moment in the upper pull where forward bar speed drops into the stop band
 *    (<= ~5 % of peak speed / noise floor) and no active upward drive follows before either a
 *    >= 0.45 s still lockout hold or descent.
 *  - Sub-frame interpolates the velocity crossing on 1-step midpoint speeds.
 */
export function findConcentricLockout(points, onsetTime, boundTime, { minTopY = null } = {}) {
  const n = points ? points.length : 0;
  if (n < 4) return Math.max(onsetTime + 0.12, boundTime);
  const times = points.map((pt) => pt.time);
  const rawYs = points.map((pt) => (Number.isFinite(pt.y) ? pt.y : pt.smoothY));
  const smoothYs = points.map((pt) => (Number.isFinite(pt.smoothY) ? pt.smoothY : pt.y));
  const macroVs = points.map((pt) => pt.velocityNormY ?? 0);

  const iOnset = firstIndexAtOrAfter(times, onsetTime);
  const iBound = Math.max(iOnset + 1, lastIndexAtOrBefore(times, boundTime));
  if (iBound - iOnset < 2) return Math.max(onsetTime + 0.12, times[iBound] ?? boundTime);

  const dts = [];
  for (let i = 1; i < n; i++) dts.push(Math.max(1e-4, times[i] - times[i - 1]));
  dts.sort((a, b) => a - b);
  const dtMed = dts[Math.floor(dts.length / 2)] || 0.05;

  const yMed = median3Filter(rawYs);
  const yTight = yMed.slice();
  if (dtMed < 0.035) {
    for (let i = 1; i < n - 1; i++) {
      yTight[i] = 0.2 * yMed[i - 1] + 0.6 * yMed[i] + 0.2 * yMed[i + 1];
    }
  }

  const vStep = new Float64Array(n - 1);
  const tMid = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const dt = Math.max(1e-4, times[i + 1] - times[i]);
    vStep[i] = (yTight[i + 1] - yTight[i]) / dt;
    tMid[i] = 0.5 * (times[i] + times[i + 1]);
  }

  const kShort = Math.max(1, Math.round(0.085 / dtMed));
  const kMed = Math.max(kShort + 1, Math.round(0.17 / dtMed));
  const forwardVel = (i, span) => {
    const j = Math.min(n - 1, i + span);
    return j > i ? (yTight[j] - yTight[i]) / Math.max(1e-4, times[j] - times[i]) : 0;
  };
  const backwardVel = (i, span) => {
    const j = Math.max(0, i - span);
    return i > j ? (yTight[i] - yTight[j]) / Math.max(1e-4, times[i] - times[j]) : 0;
  };

  // Cap concentric window right at the apex if a real descent (> 12 % drop) begins.
  const baseY = Math.min(yTight[iOnset], smoothYs[iOnset]);
  let maxWindowY = baseY;
  for (let i = iOnset; i <= iBound; i++) if (yTight[i] > maxWindowY) maxWindowY = yTight[i];
  const windowRise = maxWindowY - baseY;
  if (!(windowRise > 1e-4)) return Math.max(onsetTime + 0.12, times[iBound]);

  let iConEnd = iBound;
  let runTopY = baseY;
  let runTopIdx = iOnset;
  for (let i = iOnset; i <= iBound; i++) {
    if (yTight[i] >= runTopY) {
      runTopY = yTight[i];
      runTopIdx = i;
    } else if (
      runTopY - baseY >= windowRise * 0.45
      && runTopY - yTight[i] > Math.max((runTopY - baseY) * 0.12, 0.012)
    ) {
      iConEnd = runTopIdx;
      break;
    }
  }
  const conRise = Math.max(1e-4, yTight[iConEnd] - baseY, runTopY - baseY);

  let peakV = 0;
  for (let i = iOnset; i <= iConEnd; i++) {
    const v = Math.max(macroVs[i], backwardVel(i, kShort));
    if (v > peakV) peakV = v;
  }
  if (!(peakV > 1e-4)) return Math.max(onsetTime + 0.12, times[iConEnd]);

  const diffs = [];
  for (let i = 1; i < vStep.length; i++) diffs.push(Math.abs(vStep[i] - vStep[i - 1]) * 0.7071);
  diffs.sort((a, b) => a - b);
  const noiseV = diffs.length ? Math.min(peakV * 0.07, Math.max(0.003, diffs[Math.floor(diffs.length * 0.30)])) : 0.005;
  const stopVel = Math.max(peakV * 0.05, noiseV * 1.6, 0.006);

  const floorGateY = minTopY != null
    ? Math.min(minTopY, baseY + conRise * 0.72)
    : baseY + conRise * 0.68;

  let lockIdx = iConEnd;
  for (let k = iOnset + 1; k <= iConEnd; k++) {
    if (yTight[k] < floorGateY) continue;
    const vSh = forwardVel(k, kShort);
    const vMd = forwardVel(k, kMed);
    const stepHere = k < n - 1 ? vStep[k] : 0;
    const arrested = vSh <= stopVel && (vMd <= stopVel * 1.15 || stepHere <= 0);
    if (!arrested) continue;

    const riseSoFar = Math.max(1e-4, yTight[k] - baseY);
    let resumedDrive = false;
    let holdStart = times[k];
    for (let m = k + 1; m <= iConEnd; m++) {
      const gain = yTight[m] - yTight[k];
      const vM = forwardVel(m, kShort);
      if (gain <= riseSoFar * 0.045 && Math.abs(vStep[m - 1]) <= Math.max(stopVel * 2.0, peakV * 0.12)) {
        if (times[m] - holdStart >= 0.45) break;
      } else {
        holdStart = times[m];
      }
      if (gain > riseSoFar * 0.055 || (vM > Math.max(peakV * 0.15, stopVel * 2.5) && gain > riseSoFar * 0.025)) {
        resumedDrive = true;
        break;
      }
    }
    if (!resumedDrive) {
      lockIdx = k;
      break;
    }
  }

  let lockTime = times[lockIdx];
  const jHi = Math.min(n - 2, lockIdx);
  const jLo = Math.max(iOnset, lockIdx - 2);
  for (let j = jHi; j > jLo; j--) {
    const v0 = vStep[j - 1];
    const v1 = vStep[j];
    if (v0 > stopVel && v1 <= stopVel) {
      const target = v1 < -stopVel ? 0 : Math.min(stopVel, v0 * 0.35);
      const frac = Math.max(0, Math.min(1, (v0 - target) / Math.max(1e-9, v0 - v1)));
      lockTime = tMid[j - 1] + (tMid[j] - tMid[j - 1]) * frac;
      break;
    }
  }
  return Math.max(onsetTime + 0.12, Math.min(boundTime, lockTime));
}

function detectEccentricFirstReps(points, times, ys, vys, totalSpan, clipDuration) {
  const n = ys.length;
  const minSep = 0.75;
  const promThresh = totalSpan * 0.30;
  const radius = Math.max(2, Math.floor(n / 36));
  const candidates = [];

  for (let i = 1; i < n - 1; i++) {
    const lo = Math.max(0, i - radius);
    const hi = Math.min(n - 1, i + radius);
    let isMin = true;
    for (let j = lo; j <= hi; j++) {
      if (j !== i && ys[j] < ys[i]) {
        isMin = false;
        break;
      }
    }
    if (!isMin) continue;

    const lb = firstIndexAtOrAfter(times, times[i] - 5.0);
    const rb = lastIndexAtOrBefore(times, times[i] + 5.0);
    let leftPeak = ys[i];
    for (let j = lb; j <= i; j++) if (ys[j] > leftPeak) leftPeak = ys[j];
    let rightPeak = ys[i];
    for (let j = i; j <= rb; j++) if (ys[j] > rightPeak) rightPeak = ys[j];

    const depth = Math.min(leftPeak - ys[i], rightPeak - ys[i]);
    if (depth >= promThresh) {
      candidates.push({ index: i, prominence: depth });
    }
  }

  if (candidates.length === 0) {
    let gMin = 0;
    for (let i = 1; i < n; i++) if (ys[i] < ys[gMin]) gMin = i;
    let lp = ys[gMin];
    for (let j = 0; j <= gMin; j++) if (ys[j] > lp) lp = ys[j];
    let rp = ys[gMin];
    for (let j = gMin; j < n; j++) if (ys[j] > rp) rp = ys[j];
    const d = Math.max(lp - ys[gMin], rp - ys[gMin]);
    if (d >= totalSpan * 0.18) candidates.push({ index: gMin, prominence: d });
  }

  candidates.sort((a, b) => b.prominence - a.prominence);
  const filtered = [];
  for (const c of candidates) {
    if (!filtered.some((f) => Math.abs(times[f.index] - times[c.index]) < minSep)) {
      filtered.push(c);
    }
  }
  filtered.sort((a, b) => a.index - b.index);
  // A sticking-point wiggle mid-ascent (or double-bounce at the bottom) creates a second local min
  // without a real lockout + new descent in between: merge into the deeper bottom.
  for (let changed = true; changed && filtered.length > 1;) {
    changed = false;
    for (let k = 0; k + 1 < filtered.length; k++) {
      const b1 = filtered[k].index;
      const b2 = filtered[k + 1].index;
      let peakBetween = ys[b1];
      for (let j = b1; j <= b2; j++) if (ys[j] > peakBetween) peakBetween = ys[j];
      const refDepth = Math.max(filtered[k].prominence, filtered[k + 1].prominence);
      if (peakBetween - ys[b1] < refDepth * 0.45 || peakBetween - ys[b2] < refDepth * 0.45) {
        const keep = ys[b1] <= ys[b2] ? filtered[k] : filtered[k + 1];
        keep.prominence = refDepth;
        filtered.splice(k, 2, keep);
        changed = true;
        break;
      }
    }
  }

  return filtered.map((item, ord) => {
    const bIdx = item.index;
    const prevBound = ord > 0 ? Math.floor((filtered[ord - 1].index + bIdx) / 2) : 0;
    const nextBound = ord + 1 < filtered.length ? Math.floor((bIdx + filtered[ord + 1].index) / 2) : n - 1;

    const bottomY = ys[bIdx];

    // 1. Pre-descent top peak (gives reference lockout height before descent!)
    let prePeakIdx = prevBound;
    for (let j = prevBound; j <= bIdx; j++) {
      if (ys[j] > ys[prePeakIdx]) prePeakIdx = j;
    }
    const prePeakY = ys[prePeakIdx];
    const eccSpan = Math.max(0.01, prePeakY - bottomY);

    // 2. Find the true post-bottom lockout peak: scan forward from bIdx for the FIRST
    // sustained top peak that recovers >= 82% of descent depth (ignoring later re-rack moves!).
    let postPeakIdx = bIdx;
    for (let j = bIdx; j <= nextBound; j++) {
      if (ys[j] > ys[postPeakIdx]) postPeakIdx = j;
    }
    const fullPostSpan = Math.max(0.01, ys[postPeakIdx] - bottomY);
    const targetTopY = bottomY + Math.min(eccSpan * 0.85, fullPostSpan * 0.85);

    // Find first local peak after bIdx that crosses targetTopY and where upward velocity stops
    let bestTopIdx = postPeakIdx;
    let reachedHigh = false;
    let localPeakIdx = bIdx;
    for (let j = bIdx + 1; j <= nextBound; j++) {
      if (ys[j] >= ys[localPeakIdx]) {
        localPeakIdx = j;
      }
      if (ys[j] >= targetTopY) {
        reachedHigh = true;
      }
      if (reachedHigh && vys[j] <= 0 && j > bIdx + 3) {
        // Confirm we've truly crested (not a tiny 1-frame wiggle)
        const nextCheck = Math.min(nextBound, j + 2);
        if (ys[nextCheck] <= ys[localPeakIdx] + fullPostSpan * 0.03) {
          bestTopIdx = localPeakIdx;
          break;
        }
      }
    }

    const postPeakY = Math.max(ys[bestTopIdx], bottomY + item.prominence * 0.8);
    const conSpan = Math.max(0.01, postPeakY - bottomY);

    // 3. Peak upward velocity strictly between bottom and lockout peak
    let peakUpIdx = bIdx;
    let peakUpVel = 0;
    for (let j = bIdx; j <= bestTopIdx; j++) {
      if (vys[j] > peakUpVel) {
        peakUpVel = vys[j];
        peakUpIdx = j;
      }
    }

    // 4. Concentric onset: walk forward from bIdx past any flat bottom pause
    // while staying strictly in the bottom band (prevents sticking-point false triggers!)
    const onsetVelThresh = Math.max(peakUpVel * 0.08, 0.008);
    let pauseEndIdx = bIdx;
    for (let j = bIdx; j <= peakUpIdx; j++) {
      if (ys[j] - bottomY <= conSpan * 0.035 && vys[j] <= onsetVelThresh) {
        pauseEndIdx = j;
      } else if (ys[j] - bottomY > conSpan * 0.08) {
        break;
      }
    }
    const onsetIdx = pauseEndIdx;

    let concentricOnset = times[onsetIdx];
    if (onsetIdx + 1 < n && vys[onsetIdx] <= 0 && vys[onsetIdx + 1] > 0) {
      concentricOnset = interpolatedCrossingTime(times, vys, onsetIdx, onsetIdx + 1, 0);
    } else if (onsetIdx + 1 < n && vys[onsetIdx] < onsetVelThresh && vys[onsetIdx + 1] >= onsetVelThresh) {
      concentricOnset = interpolatedCrossingTime(times, vys, onsetIdx, onsetIdx + 1, onsetVelThresh * 0.5);
    }

    // 5. Lockout: bar-speed arrest at the top of the drive (immune to later J-hook racking or walk-in).
    const minRecoveryTop = bottomY + Math.min(eccSpan * 0.78, fullPostSpan * 0.78);
    const lockout = findConcentricLockout(points, concentricOnset, times[nextBound], { minTopY: minRecoveryTop });

    // 6. Rep Start (TOP / lockout right before eccentric descent — NEVER at the bottom!)
    let peakDownIdx = prePeakIdx;
    let peakDownSpeed = 0;
    // Only look in the mid-descent band: a quick unrack/settle wobble near the top of the
    // clip must not be mistaken for the descent itself.
    const midBandTop = bottomY + eccSpan * 0.75;
    for (let j = prePeakIdx; j <= bIdx; j++) {
      if (ys[j] <= midBandTop && -vys[j] > peakDownSpeed) {
        peakDownSpeed = -vys[j];
        peakDownIdx = j;
      }
    }

    const startVelThresh = Math.max(peakDownSpeed * 0.18, 0.008);
    let startIdx = prePeakIdx;
    if (peakDownIdx > prePeakIdx) {
      let j = peakDownIdx;
      while (j >= prePeakIdx) {
        const nearTop = ys[j] >= bottomY + eccSpan * 0.70;
        if (nearTop && (-vys[j] <= startVelThresh || vys[j] >= 0)) {
          startIdx = j;
          break;
        }
        j--;
      }
    }

    if (ys[startIdx] < bottomY + eccSpan * 0.70) {
      startIdx = prePeakIdx;
    }

    let repStart = times[startIdx];
    if (startIdx + 1 <= peakDownIdx && -vys[startIdx] < startVelThresh && -vys[startIdx + 1] >= startVelThresh) {
      repStart = interpolatedCrossingTime(times, vys, startIdx, startIdx + 1, -startVelThresh * 0.5);
    }
    repStart = Math.min(repStart, concentricOnset - 0.10);

    return {
      index: ord,
      title: `Rep ${ord + 1}`,
      prominence: item.prominence,
      markers: clampMarkers({ repStart, concentricOnset, lockout }, clipDuration),
    };
  });
}

function detectConcentricFirstReps(points, times, ys, vys, totalSpan, clipDuration) {
  const n = ys.length;
  const minSep = 0.85;
  const promThresh = totalSpan * 0.32;
  const radius = Math.max(2, Math.floor(n / 36));
  const candidates = [];

  // Include i = n - 1 so clips trimmed right at deadlift lockout never miss the top plateau.
  for (let i = 1; i < n; i++) {
    const lo = Math.max(0, i - radius);
    const hi = Math.min(n - 1, i + radius);
    let isMax = true;
    for (let j = lo; j <= hi; j++) {
      if (j !== i && ys[j] > ys[i]) {
        isMax = false;
        break;
      }
    }
    if (!isMax) continue;

    const lb = firstIndexAtOrAfter(times, times[i] - 5.0);
    let floorMin = ys[i];
    for (let j = lb; j <= i; j++) if (ys[j] < floorMin) floorMin = ys[j];
    const rise = ys[i] - floorMin;
    if (rise >= promThresh) candidates.push({ index: i, prominence: rise });
  }

  if (candidates.length === 0) {
    let gMax = 0;
    for (let i = 1; i < n; i++) if (ys[i] > ys[gMax]) gMax = i;
    let fMin = ys[gMax];
    for (let j = 0; j <= gMax; j++) if (ys[j] < fMin) fMin = ys[j];
    const rise = ys[gMax] - fMin;
    if (rise >= totalSpan * 0.22) candidates.push({ index: gMax, prominence: rise });
  }

  candidates.sort((a, b) => b.prominence - a.prominence);
  const filtered = [];
  for (const c of candidates) {
    if (!filtered.some((f) => Math.abs(times[f.index] - times[c.index]) < minSep)) {
      filtered.push(c);
    }
  }
  filtered.sort((a, b) => a.index - b.index);
  // A stall or hitch at knee height makes a local peak too. If the bar never came back down
  // between two peaks (it dipped less than half its rise), they're ONE pull: keep the higher one.
  for (let changed = true; changed && filtered.length > 1;) {
    changed = false;
    for (let k = 0; k + 1 < filtered.length; k++) {
      const p1 = filtered[k].index;
      const p2 = filtered[k + 1].index;
      let dip = ys[p1];
      for (let j = p1; j <= p2; j++) if (ys[j] < dip) dip = ys[j];
      const lb = k > 0 ? filtered[k - 1].index : firstIndexAtOrAfter(times, times[p1] - 5.0);
      let floor = ys[p1];
      for (let j = lb; j <= p1; j++) if (ys[j] < floor) floor = ys[j];
      const riseHere = ys[p1] - floor;
      if (riseHere > 0 && ys[p1] - dip < riseHere * 0.5) {
        const keep = ys[p2] >= ys[p1] ? filtered[k + 1] : filtered[k];
        keep.prominence = Math.max(filtered[k].prominence, filtered[k + 1].prominence);
        filtered.splice(k, 2, keep);
        changed = true;
        break;
      }
    }
  }

  return filtered.map((item, ord) => {
    const peakIdx = item.index;
    const prevBound = ord > 0 ? Math.floor((filtered[ord - 1].index + peakIdx) / 2) : 0;
    const nextBound = ord + 1 < filtered.length ? Math.floor((peakIdx + filtered[ord + 1].index) / 2) : n - 1;

    let floorIdx = prevBound;
    for (let j = prevBound; j <= peakIdx; j++) if (ys[j] < ys[floorIdx]) floorIdx = j;
    const floorY = ys[floorIdx];
    const rise = Math.max(0.01, ys[peakIdx] - floorY);

    let peakUpIdx = floorIdx;
    let peakUpVel = 0;
    for (let j = floorIdx; j <= peakIdx; j++) {
      if (vys[j] > peakUpVel) {
        peakUpVel = vys[j];
        peakUpIdx = j;
      }
    }

    const liftThresh = Math.max(peakUpVel * 0.10, 0.015);
    let onsetIdx = floorIdx;
    for (let j = floorIdx; j <= peakUpIdx; j++) {
      if (ys[j] - floorY <= rise * 0.04 && vys[j] <= liftThresh) {
        onsetIdx = j;
      } else if (ys[j] - floorY > rise * 0.08) {
        break;
      }
    }

    let concentricOnset = times[onsetIdx];
    if (onsetIdx + 1 < n && vys[onsetIdx] < liftThresh && vys[onsetIdx + 1] >= liftThresh) {
      concentricOnset = interpolatedCrossingTime(times, vys, onsetIdx, onsetIdx + 1, liftThresh * 0.5);
    }

    // Floor-start lifts begin when the plates break the floor (no slack-pull lead-in),
    // and end when upward bar speed arrests at lockout.
    const repStart = concentricOnset;
    const lockout = findConcentricLockout(points, concentricOnset, times[nextBound]);
    return {
      index: ord,
      title: `Rep ${ord + 1}`,
      prominence: item.prominence,
      markers: clampMarkers({ repStart, concentricOnset, lockout }, clipDuration),
    };
  });
}

function fallbackRep(duration, isConcentricFirst) {
  const markers = isConcentricFirst
    ? { repStart: duration * 0.24, concentricOnset: duration * 0.24, lockout: duration * 0.78 }
    : { repStart: duration * 0.15, concentricOnset: duration * 0.50, lockout: duration * 0.85 };
  return { index: 0, title: 'Rep 1', prominence: 0, markers };
}

// MARK: - Floor-start (deadlift-style) refinement against the measured bar signal

/** Rise of the measured signal inside a rep window (used to reject reps the bar never made). */
function measuredRise(points, t0, t1) {
  let lo = Infinity;
  let hi = -Infinity;
  let loT = t0;
  for (const p of points) {
    if (p.time < t0 || p.time > t1) continue;
    if (p.smoothY < lo) { lo = p.smoothY; loT = p.time; }
  }
  for (const p of points) {
    if (p.time < loT || p.time > t1) continue;
    if (p.smoothY > hi) hi = p.smoothY;
  }
  return Number.isFinite(lo) && Number.isFinite(hi) ? Math.max(0, hi - lo) : 0;
}

/**
 * Re-derives one floor-start rep's markers from the signal the speed is measured on:
 *  - concentricOnset = repStart = the moment the plates break the floor. Walk BACK from the
 *    fastest moment of the pull to the last low-speed, near-floor sample (so setup wobbles and a
 *    knee-height stall can't be mistaken for lift-off), take the bar's resting level there, then
 *    find the first instant the bar is clearly (2 % of the pull height) above it.
 *    Slack pulls are deliberately ignored: lift-off is the only point that lines up reliably.
 *  - lockout = bar arrives at the top and stops.
 */
function refineFloorStartRep(markers, points, lowerLimit, upperLimit, clipDuration) {
  const n = points.length;
  if (n < 8) return markers;
  const times = points.map((p) => p.time);
  const ys = points.map((p) => p.smoothY);
  const vs = points.map((p) => p.velocityNormY);

  const w0 = Math.max(lowerLimit, markers.concentricOnset - 2.0);
  const w1 = Math.min(upperLimit, markers.lockout + 2.0);
  const i0 = firstIndexAtOrAfter(times, w0);
  const i1 = lastIndexAtOrBefore(times, w1);
  if (i1 - i0 < 6) return markers;

  // Fastest point of the pull, kept inside the detected rep so a neighbouring rep can't win.
  const pLo = firstIndexAtOrAfter(times, Math.max(w0, markers.concentricOnset - 1.0));
  const pHi = lastIndexAtOrBefore(times, Math.min(w1, markers.lockout + 0.2));
  let P = pLo;
  for (let i = pLo; i <= pHi; i++) if (vs[i] > vs[P]) P = i;
  const peakV = vs[P];
  if (!(peakV > 0)) return markers;

  let T = P;
  for (let i = P; i <= i1; i++) if (ys[i] > ys[T]) T = i;
  let F = P;
  for (let i = i0; i <= P; i++) if (ys[i] < ys[F]) F = i;
  const rise = ys[T] - ys[F];
  if (!(rise > 0)) return markers;

  // Last moment the bar is resting on the floor: walk back while it is still clearly moving OR
  // clearly off the floor (a slow knee-height grind must not be mistaken for lift-off).
  const thr = peakV * 0.10;
  let j = P;
  while (j > i0 && (vs[j] > thr || ys[j] - ys[F] > rise * 0.25)) j--;
  // Resting level = the bar's height over the ~0.25 s before that moment (median → robust).
  const restVals = [];
  for (let k = j; k >= i0 && times[k] >= times[j] - 0.25; k--) restVals.push(ys[k]);
  restVals.sort((a, b) => a - b);
  const restY = restVals.length ? restVals[Math.floor(restVals.length / 2)] : ys[j];
  // Plates break the floor: first instant the bar is clearly above its resting level.
  const breakY = restY + rise * 0.02;
  let onset = times[j];
  for (let k = Math.max(i0, j - 3); k < P; k++) {
    if (ys[k] < breakY && ys[k + 1] >= breakY) {
      onset = interpolatedCrossingTime(times, ys, k, k + 1, breakY);
      break;
    }
  }

  // Lockout: instant upward bar speed finishes the pull (immune to post-lockout holds/shrugs/drops).
  const lockout = Math.max(findConcentricLockout(points, onset, w1), onset + 0.2);
  if (!(onset < lockout - 0.15)) return markers;

  return clampMarkers({ repStart: onset, concentricOnset: onset, lockout }, clipDuration);
}

/**
 * Floor-start lifts: refine every rep against the measured bar signal and drop "reps" the bar
 * never actually made (setup motion, walking in) when a real rep exists in the same clip.
 */
export function refineFloorStartReps(reps, points, clipDuration) {
  if (!reps || reps.length === 0 || !points || points.length < 8) return reps;
  const yRange = (t0, t1, fn) => {
    let v = null;
    for (const p of points) {
      if (p.time < t0 || p.time > t1) continue;
      v = v == null ? p.smoothY : fn(v, p.smoothY);
    }
    return v;
  };
  // Merge "reps" that are really one pull with a stall (bar never came back down in between).
  let merged = [...reps].sort((x, y) => x.markers.concentricOnset - y.markers.concentricOnset).map((r) => ({ ...r, markers: { ...r.markers } }));
  for (let changed = true; changed && merged.length > 1;) {
    changed = false;
    for (let k = 0; k + 1 < merged.length; k++) {
      const m1 = merged[k].markers;
      const m2 = merged[k + 1].markers;
      const floor1 = yRange(Math.max(0, m1.concentricOnset - 1.0), m1.concentricOnset + 0.1, Math.min);
      const top1 = yRange(m1.concentricOnset, m1.lockout + 0.2, Math.max);
      const dip = yRange(m1.lockout, m2.lockout, Math.min);
      if (floor1 == null || top1 == null || dip == null) continue;
      const rise1 = top1 - floor1;
      if (rise1 > 0 && top1 - dip < rise1 * 0.5) {
        const top2 = yRange(m2.concentricOnset, m2.lockout + 0.2, Math.max) ?? -Infinity;
        const lockout = top2 >= top1 ? m2.lockout : m1.lockout;
        merged.splice(k, 2, {
          ...merged[k],
          prominence: Math.max(merged[k].prominence || 0, merged[k + 1].prominence || 0),
          markers: { repStart: m1.repStart, concentricOnset: m1.concentricOnset, lockout },
        });
        changed = true;
        break;
      }
    }
  }
  const withRise = merged.map((r) => ({
    rep: r,
    rise: measuredRise(points, Math.max(0, r.markers.concentricOnset - 1.0), Math.min(clipDuration, r.markers.lockout + 0.3)),
  }));
  const maxRise = Math.max(...withRise.map((x) => x.rise));
  const kept = withRise.filter((x) => maxRise <= 0 || x.rise >= maxRise * 0.45).map((x) => x.rep);
  const out = [];
  let lowerLimit = 0;
  kept.forEach((r, ord) => {
    const nextOnset = ord + 1 < kept.length ? kept[ord + 1].markers.concentricOnset - 0.1 : clipDuration;
    const upperLimit = Math.max(r.markers.lockout + 0.2, Math.min(clipDuration, nextOnset));
    const refined = refineFloorStartRep(r.markers, points, lowerLimit, upperLimit, clipDuration);
    out.push({ ...r, index: ord, title: `Rep ${ord + 1}`, markers: refined });
    lowerLimit = refined.lockout + 0.1;
  });
  return out;
}

// MARK: - Unified Alignment Engine (All 5 Modes Share `getRepAnchors`)

/**
 * Every mode plays EACH rep in full — from its rep start (top of the descent for bench/squat; the
 * moment the plates break the floor for deadlifts, so no descent or slack pull) to lockout. The modes differ only in which instant both clips share:
 *   Drive   → the moment each bar starts driving up (bottom / lift-off)
 *   Start   → rep start
 *   Lockout → lockout
 * Whichever clip gets there sooner waits, frozen on its first (or last) frame, while the other
 * catches up — so neither rep is ever cut short and the sync point stays exact.
 */
export function buildTimeline(clipA, clipB, mode, manualOffsetB = 0) {
  const bothEccentricFirst = clipA.motionPattern !== 'concentricFirst' && clipB.motionPattern !== 'concentricFirst';
  const a = getRepAnchors(clipA);
  const b = getRepAnchors(clipB);

  let timeline;

  if (mode === 'phaseNormalized') {
    // 0% = rep start, 100% = lockout. Bench/squat: 50% = bottom (equal halves). Floor-start lifts
    // start at lift-off, so the whole warp is the pull.
    const hasEcc = a.eccDuration >= 0.06 && b.eccDuration >= 0.06;
    const avgCon = Math.max(0.50, 0.5 * (a.conDuration + b.conDuration));
    const rawAvgEcc = 0.5 * (a.eccDuration + b.eccDuration);
    let midMaster = 0;
    let totalDuration = avgCon;
    let midFrac = 0;
    if (hasEcc && bothEccentricFirst) {
      const halfDur = Math.max(0.60, 0.5 * (Math.max(0.50, rawAvgEcc) + avgCon));
      midMaster = halfDur;
      totalDuration = halfDur * 2.0;
      midFrac = 0.5;
    } else if (hasEcc) {
      const ecc = Math.max(0.25, rawAvgEcc);
      midMaster = ecc;
      totalDuration = ecc + avgCon;
      midFrac = ecc / totalDuration;
    }

    timeline = {
      mode,
      hasEcc,
      midFrac,
      duration: totalDuration,
      syncAnchorMasterTime: midMaster,
      phaseStartMaster: 0,
      phaseMidMaster: midMaster,
      phaseEndMaster: totalDuration,
      anchorA: a.bottom,
      anchorB: b.bottom,
      clipA,
      clipB,
      anchorsA: a,
      anchorsB: b,
    };
  } else if (mode === 'concentricOnset' || mode === 'repStart' || mode === 'lockout') {
    const key = mode === 'concentricOnset' ? 'bottom' : mode === 'repStart' ? 'start' : 'lockout';
    const anchorA = a[key];
    const anchorB = b[key];
    const before = Math.max(anchorA - a.start, anchorB - b.start, 0);
    const after = Math.max(a.lockout - anchorA, b.lockout - anchorB, 0);
    const duration = Math.max(0.1, before + after);
    timeline = {
      mode,
      hasEcc: false,
      duration,
      syncAnchorMasterTime: before,
      phaseStartMaster: 0,
      phaseMidMaster: before,
      phaseEndMaster: duration,
      anchorA,
      anchorB,
      clipA,
      clipB,
      anchorsA: a,
      anchorsB: b,
    };
  } else {
    // Manual offset mode anchored around concentricOnset + manualOffsetB
    const anchorA = a.bottom;
    const anchorB = Math.max(0, Math.min(b.clipDuration, b.bottom + manualOffsetB));
    const beforeAnchor = Math.max(0.25, Math.min(a.bottom, a.eccDuration + 0.2), Math.min(b.bottom, b.eccDuration + 0.2));
    const afterAnchor = Math.max(a.conDuration, Math.max(0.15, b.lockout - anchorB));
    timeline = {
      mode,
      hasEcc: false,
      duration: beforeAnchor + afterAnchor,
      syncAnchorMasterTime: beforeAnchor,
      phaseStartMaster: 0,
      phaseMidMaster: beforeAnchor,
      phaseEndMaster: beforeAnchor + afterAnchor,
      anchorA,
      anchorB,
      clipA,
      clipB,
      anchorsA: a,
      anchorsB: b,
    };
  }

  timeline.sample = (masterTime) => sampleTimeline(timeline, masterTime);
  return timeline;
}

function sampleTimeline(tl, masterTime) {
  const m = Math.max(0, Math.min(tl.duration, masterTime));
  const { anchorsA: a, anchorsB: b } = tl;

  let rawA, rawB, rateA, rateB;
  let phaseProgress = null;

  if (tl.mode !== 'phaseNormalized') {
    const delta = m - tl.syncAnchorMasterTime;
    rawA = tl.anchorA + delta;
    rawB = tl.anchorB + delta;
    // Each clip only ever shows its own rep: frozen on the rep-start frame until its rep begins,
    // frozen on the lockout frame once it has finished.
    const manual = tl.mode === 'manual';
    const minA = manual ? 0 : a.start;
    const minB = manual ? 0 : b.start;
    const maxA = manual ? a.clipDuration : a.lockout;
    const maxB = manual ? b.clipDuration : b.lockout;
    rateA = rawA >= minA && rawA < maxA ? 1.0 : 0.0;
    rateB = rawB >= minB && rawB < maxB ? 1.0 : 0.0;
    rawA = Math.max(minA, Math.min(maxA, rawA));
    rawB = Math.max(minB, Math.min(maxB, rawB));
  } else {
    if (tl.hasEcc && m <= tl.phaseMidMaster) {
      const seg = Math.max(0.05, tl.phaseMidMaster);
      const u = m / seg; // 0..1 across descent
      rawA = a.start + u * a.eccDuration;
      rawB = b.start + u * b.eccDuration;
      rateA = a.eccDuration / seg;
      rateB = b.eccDuration / seg;
      phaseProgress = u * tl.midFrac;
    } else {
      const segStart = tl.hasEcc ? tl.phaseMidMaster : 0;
      const seg = Math.max(0.05, tl.phaseEndMaster - segStart);
      const u = Math.max(0, Math.min(1, (m - segStart) / seg)); // 0..1 across press / pull
      rawA = a.bottom + u * a.conDuration;
      rawB = b.bottom + u * b.conDuration;
      rateA = a.conDuration / seg;
      rateB = b.conDuration / seg;
      phaseProgress = tl.hasEcc ? tl.midFrac + u * (1 - tl.midFrac) : u;
    }
    if (rawA < 0 || rawA >= a.lockout) rateA = 0;
    if (rawB < 0 || rawB >= b.lockout) rateB = 0;
  }

  const timeA = Math.max(0, Math.min(a.clipDuration, rawA));
  const timeB = Math.max(0, Math.min(b.clipDuration, rawB));

  // Signed time relative to each clip's own concentric onset (always defined -> chip never disappears!)
  const relToOnsetA = timeA - a.bottom;
  const relToOnsetB = timeB - b.bottom;
  const concentricElapsedA = relToOnsetA >= -1e-4 ? Math.min(a.conDuration, Math.max(0, relToOnsetA)) : null;
  const concentricElapsedB = relToOnsetB >= -1e-4 ? Math.min(b.conDuration, Math.max(0, relToOnsetB)) : null;

  return {
    masterTime: m,
    timeA,
    timeB,
    relToOnsetA,
    relToOnsetB,
    concentricElapsedA,
    concentricElapsedB,
    isAFinished: timeA >= a.lockout - 0.015,
    isBFinished: timeB >= b.lockout - 0.015,
    phaseProgress,
    relativeRateA: rateA,
    relativeRateB: rateB,
  };
}

// MARK: - Velocity & RPE Estimator

/**
 * Per-clip speed & RPE. With an automatically measured plate we use true m/s; otherwise mean
 * velocity is estimated from rep timing with a typical ROM for the detected pattern (flagged as
 * `isTimingEstimate`, and the UI shows rep time instead of m/s).
 */
export function computeClipMetrics(clip) {
  const anc = getRepAnchors(clip);
  const ecc = anc.eccDuration;
  const con = anc.conDuration;
  const total = anc.totalDuration;
  const cal = clip.plateCalibration && clip.plateCalibration.metersPerNormY ? clip.plateCalibration : null;

  let mcv = null;
  let peak = null;
  let minSticky = null;
  let disp = null;
  if (cal) {
    const scale = cal.metersPerNormY;
    const steps = Math.max(20, Math.round(con * 50));
    const vels = [];
    for (let i = 0; i <= steps; i++) {
      const pt = interpolatePoint(clip.points, anc.bottom + (i / steps) * con);
      if (pt) vels.push(pt.velocityNormY * scale);
    }
    const startY = interpolatePoint(clip.points, anc.bottom)?.smoothY ?? 0;
    const endY = interpolatePoint(clip.points, anc.lockout)?.smoothY ?? startY;
    disp = Math.max(0, (endY - startY) * scale);
    const posV = vels.map((v) => Math.max(0, v));
    const intMean = posV.length ? posV.reduce((s2, v) => s2 + v, 0) / posV.length : 0;
    mcv = disp > 0.05 ? disp / con : intMean;
    peak = posV.length ? Math.max(...posV) : mcv;
    const s0 = Math.floor(vels.length * 0.18);
    const s1 = Math.max(s0, Math.floor(vels.length * 0.82));
    if (s1 > s0) minSticky = Math.max(0, Math.min(...vels.slice(s0, s1 + 1)));
  }

  const profile = chooseRPEProfile(clip.motionPattern, disp);
  const speedForRPE = mcv != null ? mcv : profile.typicalROM / con;
  const estimatedRPE = clampRPE(10.0 - (speedForRPE - profile.mvt) / profile.perRPE);

  return {
    eccentricDuration: ecc,
    concentricDuration: con,
    totalDuration: total,
    meanConcentricVelocity: mcv,
    peakConcentricVelocity: peak,
    minStickingVelocity: minSticky,
    displacementMeters: disp,
    estimatedRPE,
    isMetricCalibrated: Boolean(cal),
    isTimingEstimate: !cal,
    profile,
  };
}

/**
 * Compares both reps. If the user tells us Rep A's actual RPE (or has a saved personal offset
 * for this lift profile), both estimates shift by the same offset — preserving the measured speed
 * difference while removing individual velocity-profile bias.
 */
export function compareMetrics(clipA, clipB, anchorClipARPE = null, personalOffset = 0) {
  const mA = computeClipMetrics(clipA);
  const mB = computeClipMetrics(clipB);

  // Use one shared profile so both reps are judged on the same scale
  const sharedProfile = mA.profile.id === mB.profile.id ? mA.profile : chooseRPEProfile(clipA.motionPattern, mA.displacementMeters ?? mB.displacementMeters);
  const bothMetric = mA.isMetricCalibrated && mB.isMetricCalibrated;
  const speedA = bothMetric ? mA.meanConcentricVelocity : sharedProfile.typicalROM / mA.concentricDuration;
  const speedB = bothMetric ? mB.meanConcentricVelocity : sharedProfile.typicalROM / mB.concentricDuration;
  const rawRPEA = 10.0 - (speedA - sharedProfile.mvt) / sharedProfile.perRPE;
  const rawRPEB = 10.0 - (speedB - sharedProfile.mvt) / sharedProfile.perRPE;
  const isAnchored = anchorClipARPE != null;
  const appliedOffset = isAnchored
    ? anchorClipARPE - rawRPEA
    : (Number.isFinite(personalOffset) ? personalOffset : 0);
  const isPersonalized = !isAnchored && Math.abs(appliedOffset) >= 0.05;
  const rpeA = isAnchored ? clampRPE(anchorClipARPE) : clampRPE(rawRPEA + appliedOffset);
  const rpeB = clampRPE(rawRPEB + appliedOffset);

  const concentricDurationDelta = mB.concentricDuration - mA.concentricDuration;
  // Positive => B's concentric was faster than A's
  const durationSpeedChangePct = ((mA.concentricDuration / Math.max(0.05, mB.concentricDuration)) - 1.0) * 100.0;
  const meanVelocityDelta = bothMetric ? mB.meanConcentricVelocity - mA.meanConcentricVelocity : null;

  return {
    metricsA: mA,
    metricsB: mB,
    bothMetric,
    concentricDurationDelta,
    durationSpeedChangePct,
    meanVelocityDelta,
    rawRPEA,
    rawRPEB,
    appliedOffset,
    resolvedRPEA: rpeA,
    resolvedRPEB: rpeB,
    deltaRPE: Math.round((rpeB - rpeA) * 10) / 10,
    isAnchored,
    isPersonalized,
    profile: sharedProfile,
  };
}

function clampRPE(val) {
  return Math.max(5.0, Math.min(10.0, Math.round(val * 10) / 10));
}

// MARK: - Video Frame Decoding & Real Barbell Tracking

export const seekStats = { timeouts: 0, seeks: 0 };

export function seekVideoOnce(video, targetTime, timeoutMs = 2500) {
  return new Promise((resolve) => {
    const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : targetTime + 1;
    const clamped = Math.max(0, Math.min(Math.max(0, dur - 0.01), targetTime));
    if (Math.abs(video.currentTime - clamped) < 0.008 && video.readyState >= 2 && !video.seeking) {
      resolve();
      return;
    }
    seekStats.seeks++;
    let done = false;
    const finish = (timedOut) => {
      if (done) return;
      done = true;
      if (timedOut === true) seekStats.timeouts++;
      video.removeEventListener('seeked', onSeeked);
      clearTimeout(timer);
      resolve();
    };
    const onSeeked = () => finish(false);
    const timer = setTimeout(() => finish(true), timeoutMs);
    video.addEventListener('seeked', onSeeked);
    video.currentTime = clamped;
  });
}

export const captureStats = { played: 0, playFailed: 0, filledBySeek: 0, captured: 0 };

// MARK: - Orientation (which way is up) & framing

/** Size of the upright image after rotating a vw×vh browser frame clockwise by `rot` degrees. */
export function orientedSize(vw, vh, rot = 0) {
  return rot === 90 || rot === 270 ? [vh, vw] : [vw, vh];
}

/**
 * Draws `src` (video / image) rotated clockwise by `rot` so it fills a dw×dh canvas region
 * (dw×dh is the UPRIGHT size).
 */
export function drawVideoOriented(ctx, src, rot, dw, dh) {
  if (!rot) { ctx.drawImage(src, 0, 0, dw, dh); return; }
  ctx.save();
  if (rot === 90) { ctx.translate(dw, 0); ctx.rotate(Math.PI / 2); ctx.drawImage(src, 0, 0, dh, dw); }
  else if (rot === 270) { ctx.translate(0, dh); ctx.rotate(-Math.PI / 2); ctx.drawImage(src, 0, 0, dh, dw); }
  else { ctx.translate(dw, dh); ctx.rotate(Math.PI); ctx.drawImage(src, 0, 0, dw, dh); }
  ctx.restore();
}

/** Rotates a w×h luma plane clockwise by `rot`. Returns { data, w, h }. */
export function rotateGray(src, w, h, rot) {
  if (!rot) return { data: src, w, h };
  const out = new Float32Array(w * h);
  if (rot === 180) {
    for (let i = 0, n = w * h; i < n; i++) out[n - 1 - i] = src[i];
    return { data: out, w, h };
  }
  const W = h; // rotated width
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      // 90° cw: (x, y) → (h-1-y, x); 270° cw: (x, y) → (y, w-1-x)
      const k = rot === 90 ? x * W + (h - 1 - y) : (w - 1 - x) * W + y;
      out[k] = src[row + x];
    }
  }
  return { data: out, w: h, h: w };
}

/**
 * Best vertical shift (px, +down) of the moving horizontal edges between two frames, or null when
 * too little moved. Shared by the bar-flow tracker and the orientation probe.
 */
function frameVerticalShift(prev, cur, w, h, maxShift) {
  const activeCoords = [];
  for (let y = maxShift + 1; y < h - maxShift - 1; y += 2) {
    const row = y * w;
    for (let x = 2; x < w - 2; x += 2) {
      const k = row + x;
      if (Math.abs(cur[k] - prev[k]) <= 11) continue;
      const gyPrev = Math.abs(prev[k + w] - prev[k - w]);
      const gyCur = Math.abs(cur[k + w] - cur[k - w]);
      if (gyPrev + gyCur < 22) continue;
      activeCoords.push(x, y);
    }
  }
  if (activeCoords.length < 20) return null;
  let bestS = 0;
  let bestErr = Infinity;
  const errs = new Float64Array(2 * maxShift + 1);
  for (let s = -maxShift; s <= maxShift; s++) {
    let err = 0;
    for (let i = 0; i < activeCoords.length; i += 2) {
      const x = activeCoords[i];
      const y = activeCoords[i + 1];
      err += Math.abs(cur[(y + s) * w + x] - prev[y * w + x]);
    }
    errs[s + maxShift] = err;
    if (err < bestErr) { bestErr = err; bestS = s; }
  }
  let refinedS = bestS;
  if (bestS > -maxShift && bestS < maxShift) {
    const eL = errs[bestS - 1 + maxShift];
    const eC = errs[bestS + maxShift];
    const eR = errs[bestS + 1 + maxShift];
    const denom = 2 * (eL - 2 * eC + eR);
    if (Math.abs(denom) > 1e-6) refinedS = bestS + Math.max(-0.5, Math.min(0.5, (eL - eR) / denom));
  }
  return { shift: refinedS, active: activeCoords.length / 2 };
}

/**
 * 2D translation (dx, dy in px, +right/+down) of the moving edges between two frames, or null when
 * too little moved. Searching 2D jointly avoids the 1D aperture illusion where a round plate or
 * angled limb sliding sideways looks like a vertical jump to a 1D matcher.
 */
function frameShift2D(prev, cur, w, h, maxShift) {
  const pts = [];
  const margin = maxShift + 2;
  for (let y = margin; y < h - margin; y += 2) {
    const row = y * w;
    for (let x = margin; x < w - margin; x += 2) {
      const k = row + x;
      if (Math.abs(cur[k] - prev[k]) <= 11) continue;
      const gx = Math.abs(prev[k + 1] - prev[k - 1]) + Math.abs(cur[k + 1] - cur[k - 1]);
      const gy = Math.abs(prev[k + w] - prev[k - w]) + Math.abs(cur[k + w] - cur[k - w]);
      if (gx + gy < 26) continue;
      pts.push(x, y);
    }
  }
  if (pts.length < 24) return null;
  // Cap work per pair by subsampling uniformly when large areas move.
  if (pts.length > 480) {
    const step = Math.ceil(pts.length / 480) * 2;
    const sub = [];
    for (let i = 0; i < pts.length; i += step) sub.push(pts[i], pts[i + 1]);
    pts.length = 0;
    pts.push(...sub);
  }
  const cost = (dx, dy) => {
    let err = 0;
    const off = dy * w + dx;
    for (let i = 0; i < pts.length; i += 2) {
      const k = pts[i + 1] * w + pts[i];
      err += Math.abs(cur[k + off] - prev[k]);
    }
    // Tiny norm tie-breaker so unconstrained motion along a straight bar shaft stays at 0.
    return err * (1 + 1e-3 * (dx * dx + dy * dy));
  };
  const e0 = cost(0, 0);
  let bestDx = 0, bestDy = 0, bestE = e0;
  for (let dy = -maxShift; dy <= maxShift; dy += 2) {
    for (let dx = -maxShift; dx <= maxShift; dx += 2) {
      const e = cost(dx, dy);
      if (e < bestE) { bestE = e; bestDx = dx; bestDy = dy; }
    }
  }
  const cx = bestDx, cy = bestDy;
  for (let dy = Math.max(-maxShift, cy - 1); dy <= Math.min(maxShift, cy + 1); dy++) {
    for (let dx = Math.max(-maxShift, cx - 1); dx <= Math.min(maxShift, cx + 1); dx++) {
      const e = cost(dx, dy);
      if (e < bestE) { bestE = e; bestDx = dx; bestDy = dy; }
    }
  }
  const drop = e0 - bestE;
  if (drop <= e0 * 0.12) return { dx: 0, dy: 0, gainX: 0, gainY: 0 };
  // Drop any axis component that barely improves on leaving that axis at 0 (bar-shaft aperture).
  const eNoX = bestDx === 0 ? bestE : cost(0, bestDy);
  const eNoY = bestDy === 0 ? bestE : cost(bestDx, 0);
  const gainX = Math.max(0, eNoX - bestE);
  const gainY = Math.max(0, eNoY - bestE);
  const dx = gainX < drop * 0.08 ? 0 : bestDx;
  const dy = gainY < drop * 0.08 ? 0 : bestDy;
  return { dx, dy, gainX, gainY };
}

/**
 * Works out how the browser's frames must be rotated so gravity points down.
 * 1. Axis: a barbell lift travels along gravity, so we measure 2D frame-to-frame motion (dx, dy)
 *    and compare horizontal vs vertical excursion and shift energy.
 * 2. Sign (only needed when the clip is sideways): ceilings, light fixtures and windows are
 *    brighter than gym floors, and a pull that ends at lockout moved upward from the floor.
 * Upright clips are never flipped 180° by these local cues (very rare; the AI check can).
 */
export function estimateOrientation(frames, w, h) {
  const n = frames.length;
  const maxShift = Math.max(6, Math.round(Math.max(w, h) * 0.055));
  const stride = Math.max(1, Math.floor(n / 50));
  let eV = 0, eH = 0, gV = 0, gH = 0;
  let cV = 0, cH = 0, loV = 0, hiV = 0, loH = 0, hiH = 0;
  const traceH = [0];
  let busy = 0, checked = 0;
  for (let f = stride; f < n; f += stride) {
    const a = frames[f - stride];
    const b = frames[f];
    const m = frameShift2D(a, b, w, h, maxShift);
    if (m) {
      eH += Math.abs(m.dx);
      eV += Math.abs(m.dy);
      gH += m.gainX;
      gV += m.gainY;
      cH += m.dx;
      cV += m.dy;
      loH = Math.min(loH, cH); hiH = Math.max(hiH, cH);
      loV = Math.min(loV, cV); hiV = Math.max(hiV, cV);
    }
    traceH.push(cH);
    // Whole-frame motion = camera moving, not the bar: don't trust the axis then.
    let changed = 0;
    for (let k = 0; k < a.length; k += 7) if (Math.abs(a[k] - b[k]) > 14) changed++;
    if (changed / Math.ceil(a.length / 7) > 0.45) busy++;
    checked++;
  }
  const rangeH = hiH - loH;
  const rangeV = hiV - loV;
  const energyRatio = (eH + 0.5) / (eV + 0.5);
  const rangeRatio = (rangeH + 1) / (rangeV + 1);
  const gainRatio = (gH + 10) / (gV + 10);
  const axisRatio = Math.sqrt(energyRatio * rangeRatio);
  const cameraMoving = checked > 0 && busy / checked > 0.4;
  const sideways = !cameraMoving && rangeH >= Math.min(6, w * 0.05) && axisRatio > 1.65 && gainRatio > 1.4;

  // Brightness & ceiling-light highlights on the left vs right bands (raw coordinates).
  const mean = new Float32Array(w * h);
  let samples = 0;
  for (let f = 0; f < n; f += Math.max(1, Math.floor(n / 24))) {
    const fr = frames[f];
    for (let k = 0; k < mean.length; k++) mean[k] += fr[k];
    samples++;
  }
  const inv = 1 / Math.max(1, samples);
  let maxV = 0;
  for (let k = 0; k < mean.length; k++) { mean[k] *= inv; if (mean[k] > maxV) maxV = mean[k]; }
  const band = Math.max(2, Math.round(w * 0.28));
  const hiThresh = Math.max(210, maxV * 0.9);
  let sumL = 0, sumR = 0, hiL = 0, hiR = 0, cnt = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < band; x++) {
      const l = mean[y * w + x];
      const r = mean[y * w + (w - 1 - x)];
      sumL += l; sumR += r; cnt++;
      if (l >= hiThresh) hiL++;
      if (r >= hiThresh) hiR++;
    }
  }
  const avg = (sumL + sumR) / Math.max(1, 2 * cnt);
  const lumaDiff = ((sumL - sumR) / Math.max(1, cnt)) / Math.max(1, avg);
  const hiDiff = hiL + hiR >= Math.max(6, cnt * 0.002) ? (hiL - hiR) / (hiL + hiR + 12) : 0;
  // Pull ending near lockout: bar started on the floor and moved UPWARD without returning.
  let pullCue = 0;
  if (traceH.length >= 8 && rangeH >= 8) {
    const k0 = Math.max(1, Math.floor(traceH.length * 0.15));
    const startH = traceH.slice(0, k0).reduce((a, b) => a + b, 0) / k0;
    const endH = traceH.slice(-k0).reduce((a, b) => a + b, 0) / k0;
    let peakH = startH;
    for (const v of traceH) if (Math.abs(v - startH) > Math.abs(peakH - startH)) peakH = v;
    const net = peakH - startH;
    if (Math.abs(net) >= 8 && Math.abs(endH - peakH) < 0.28 * Math.abs(net)) {
      // Moved toward left (net < 0) → left is up (90° cw, +); toward right (net > 0) → right is up (270° cw, -).
      pullCue = net < 0 ? 0.35 : -0.35;
    }
  }
  // >0 means the LEFT edge looks like the top (90° cw); <0 means the RIGHT edge (270° cw).
  const brightness = lumaDiff + 0.45 * hiDiff + pullCue;

  let rotation = 0;
  let confidence;
  if (sideways) {
    rotation = brightness >= 0 ? 90 : 270;
    confidence = Math.min(1, 0.45 + Math.abs(brightness) * 1.4);
  } else {
    confidence = cameraMoving ? 0.5 : Math.min(1, 0.55 + Math.max(0, 1 - axisRatio) * 0.5);
  }
  return { rotation, sideways, confidence, axisRatio, brightness, cameraMoving, rangeV, rangeH };
}

/**
 * Region (normalized, y down) that the lifter, bar and plates occupy during [t0, t1]: everything
 * that moves, with a margin. Null when nothing clearly moved (then the whole frame is shown).
 */
export function computeMotionROI(frames, times, w, h, t0, t1) {
  const n = frames.length;
  const count = new Uint16Array(w * h);
  let used = 0;
  for (let f = 1; f < n; f++) {
    if (times[f] < t0 || times[f] > t1) continue;
    const a = frames[f - 1];
    const b = frames[f];
    for (let k = 0; k < count.length; k++) if (Math.abs(a[k] - b[k]) > 14) count[k]++;
    used++;
  }
  if (used < 3) return null;
  const need = Math.max(2, Math.round(used * 0.08));
  const colMass = new Float64Array(w);
  const rowMass = new Float64Array(h);
  let total = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (count[y * w + x] >= need) { colMass[x]++; rowMass[y]++; total++; }
    }
  }
  if (total < w * h * 0.004) return null;
  const range = (mass, len) => {
    let acc = 0;
    let lo = 0;
    let hi = len - 1;
    for (let i = 0; i < len; i++) { acc += mass[i]; if (acc >= total * 0.015) { lo = i; break; } }
    acc = 0;
    for (let i = len - 1; i >= 0; i--) { acc += mass[i]; if (acc >= total * 0.015) { hi = i; break; } }
    return [lo / len, (hi + 1) / len];
  };
  let [x0, x1] = range(colMass, w);
  let [y0, y1] = range(rowMass, h);
  const mx = Math.max(0.14 * (x1 - x0), 0.05);
  const my = Math.max(0.14 * (y1 - y0), 0.05);
  x0 = Math.max(0, x0 - mx); x1 = Math.min(1, x1 + mx);
  y0 = Math.max(0, y0 - my); y1 = Math.min(1, y1 + my);
  if (x1 - x0 < 0.2 || y1 - y0 < 0.2) return null;
  return { x0, y0, x1, y1 };
}

/**
 * Visits every time in `gridTimes` (ascending) and calls `onFrame(i, video)` once per slot while
 * that frame is on the video element. Fast path: plays the muted clip through the range and
 * captures frames as they are presented (one decode pass instead of N seeks). Any slots the
 * playback pass missed are filled by seeking, so the result is always complete.
 * `onFrame` must read the frame synchronously (drawImage / getImageData / createImageBitmap).
 */
export async function captureFrameGrid(video, gridTimes, onFrame, { onProgress, rate = 1, strict = true } = {}) {
  const n = gridTimes.length;
  const filled = new Uint8Array(n);
  let count = 0;
  const mark = (i, mediaTime) => {
    if (i < 0 || i >= n || filled[i]) return;
    onFrame(i, video, mediaTime);
    filled[i] = 1;
    count++;
    if (onProgress) onProgress(count / n);
  };

  const canPlayCapture = n >= 6 && typeof video.requestVideoFrameCallback === 'function';
  if (canPlayCapture) {
    const t0 = gridTimes[0];
    const t1 = gridTimes[n - 1];
    const step = n > 1 ? (t1 - t0) / (n - 1) : 0.05;
    try {
      await seekVideoOnce(video, Math.max(0, t0 - 0.02));
      video.muted = true;
      video.playbackRate = rate;
      await new Promise((resolve, reject) => {
        let finished = false;
        let handle = 0;
        let lastMediaTime = -1;
        let frameDur = 1 / 60; // refined to the true source frame duration as frames arrive
        const end = () => {
          if (finished) return;
          finished = true;
          clearTimeout(guard);
          if (handle && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(handle);
          video.removeEventListener('ended', end);
          video.pause();
          resolve();
        };
        const guard = setTimeout(end, ((t1 - t0) / rate) * 1000 * 3 + 3000);
        const onVF = (_now, meta) => {
          if (finished) return;
          const mt = meta.mediaTime;
          if (mt > lastMediaTime) {
            if (lastMediaTime >= 0) frameDur = Math.min(frameDur, Math.max(1 / 480, mt - lastMediaTime));
            lastMediaTime = mt;
            // Same rule a seek uses: slot i gets the frame whose display interval [mt, mt+frameDur)
            // contains its time. Slots the pass misses (dropped frames) are filled by seeking,
            // which lands on the very same frame — so results never depend on playback timing.
            const eps = 1e-4;
            const iLo = Math.max(0, Math.ceil((mt - t0 - eps) / Math.max(1e-6, step)));
            const iHi = Math.min(n - 1, Math.floor((mt + frameDur - t0 - eps) / Math.max(1e-6, step)));
            for (let i = iLo; i <= iHi; i++) {
              if (gridTimes[i] >= mt - eps && gridTimes[i] < mt + frameDur - eps) mark(i, mt);
            }
            if (!strict) {
              // Display-only capture: a slot whose exact frame was dropped takes this frame if
              // it is within half a grid step (≤ 1 source frame off — visually identical).
              const j = Math.round((mt - t0) / Math.max(1e-6, step));
              if (j >= 0 && j < n && !filled[j] && Math.abs(gridTimes[j] - mt) <= step * 0.5) mark(j, mt);
              if (j - 1 >= 0 && !filled[j - 1] && mt - gridTimes[j - 1] <= step * 0.75) mark(j - 1, mt);
            }
          }
          if (mt >= t1 - 1e-3 || count >= n) { end(); return; }
          handle = video.requestVideoFrameCallback(onVF);
        };
        video.addEventListener('ended', end);
        handle = video.requestVideoFrameCallback(onVF);
        const p = video.play();
        if (p && p.catch) p.catch((err) => { if (!finished) { finished = true; clearTimeout(guard); reject(err); } });
      });
      captureStats.played++;
    } catch (_) {
      captureStats.playFailed++;
      try { video.pause(); } catch (_) { /* ignore */ }
    }
    video.playbackRate = 1;
  }

  captureStats.captured += count;
  for (let i = 0; i < n; i++) {
    if (filled[i]) continue;
    await seekVideoOnce(video, gridTimes[i]);
    captureStats.filledBySeek++;
    mark(i, gridTimes[i]);
  }
}

/**
 * Two-stage on-device video analyzer:
 * 1) Multi-candidate rigid-patch tracker seeking a high-contrast barbell/plate patch
 *    with strict ZNCC + vertical-ROM + straightness quality gating.
 * 2) Moving-pixel vertical optical-flow fallback (frame-to-frame shift correlation)
 *    that extracts clean vertical rep elevation without ever drifting onto the torso.
 *
 * Only sets `hasReliableBarTrack = true` when a genuine barbell/plate lock passes gating.
 */
export async function analyzeVideoAuto(video, onProgress, { rotation: forcedRotation = null } = {}) {
  const duration = Math.max(0.2, video.duration || 1);
  const aspect = (video.videoWidth || 1080) / Math.max(1, video.videoHeight || 1920);
  const longSide = 160;
  // Frames are captured exactly as the browser presents them, then turned upright below.
  const rw = aspect >= 1 ? longSide : Math.max(80, Math.round(longSide * aspect));
  const rh = aspect >= 1 ? Math.max(80, Math.round(longSide / aspect)) : longSide;
  const w0 = rw;
  const h0 = rh;

  const sampleFPS = Math.min(20, Math.max(12, 84 / duration));
  const frameCount = Math.max(28, Math.min(100, Math.round(duration * sampleFPS)));

  const canvas = document.createElement('canvas');
  canvas.width = w0;
  canvas.height = h0;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  const gridTimes = [];
  for (let i = 0; i < frameCount; i++) {
    gridTimes.push((i / Math.max(1, frameCount - 1)) * Math.max(0.05, duration - 0.03));
  }
  const frames = new Array(frameCount);
  const times = new Array(frameCount);

  await captureFrameGrid(video, gridTimes, (i, v) => {
    ctx.drawImage(v, 0, 0, w0, h0);
    const img = ctx.getImageData(0, 0, w0, h0).data;
    const gray = new Float32Array(w0 * h0);
    for (let p = 0, q = 0; p < img.length; p += 4, q++) {
      gray[q] = img[p] * 0.299 + img[p + 1] * 0.587 + img[p + 2] * 0.114;
    }
    frames[i] = gray;
    // Grid time (not presentation time) so the playback and seek paths give identical results.
    times[i] = gridTimes[i];
  }, {
    rate: duration > 8 ? 2 : 1,
    onProgress: onProgress ? (f) => onProgress(f * 0.62) : null,
  });
  // Guarantee strictly increasing times (velocity math divides by dt).
  for (let i = 1; i < frameCount; i++) {
    if (!(times[i] > times[i - 1] + 1e-4)) times[i] = times[i - 1] + 1e-3;
  }

  // Which way is up? (sideways phone recordings, wrong rotation flags). Everything downstream —
  // tracking, plate scale, playback, crops — works on upright frames.
  const orientation = forcedRotation != null
    ? { rotation: forcedRotation, sideways: forcedRotation % 180 !== 0, confidence: 1, forced: true }
    : estimateOrientation(frames, w0, h0);
  const rotation = orientation.rotation;
  const [w, h] = orientedSize(w0, h0, rotation);
  if (rotation) {
    for (let i = 0; i < frameCount; i++) frames[i] = rotateGray(frames[i], w0, h0, rotation).data;
  }

  // Stage 1: Compute horizontal-edge moving-pixel vertical optical flow (ignores vertical rack posts & static torso!)
  const flowRaw = extractVerticalOpticalFlowTrack(frames, times, w, h);
  const flowPoints = enrichTrackPoints(flowRaw, sampleFPS);
  if (onProgress) onProgress(0.74);

  // Stage 2: Search for a genuine 2D-corner rigid barbell/plate patch whose vertical trajectory
  // stays tightly locked (r >= 0.90, low residual) to global barbell optical flow across the ENTIRE clip!
  const rigidResult = findBestRigidBarbellTrack(frames, times, w, h, sampleFPS, flowPoints);
  if (onProgress) onProgress(0.92);

  let chosenPoints;
  let hasReliableBarTrack = false;
  let trackingSource = 'autoFlow';

  if (rigidResult && rigidResult.isReliableBarLock) {
    chosenPoints = rigidResult.points;
    hasReliableBarTrack = true;
    trackingSource = 'autoBar';
  } else {
    chosenPoints = flowPoints;
    hasReliableBarTrack = false;
    trackingSource = 'autoFlow';
  }

  // Lift pattern is read from the drift-free flow signal — never asked from the user.
  const motionPattern = classifyMotionPattern(flowPoints);
  // Rep timestamps come from the drift-free flow signal; the rigid bar track may refine them
  // only when it agrees (every marker within 0.25 s) — a bad patch lock can never hijack timing.
  const flowReps = detectReps(flowPoints, motionPattern, duration);
  let repSignal = flowPoints;
  let reps = flowReps;
  if (rigidResult && rigidResult.isReliableBarLock && rigidResult.flowCorr >= 0.96) {
    const rigidReps = detectReps(rigidResult.points, motionPattern, duration);
    const fm = flowReps[primaryRepIndex(flowReps)].markers;
    const rm = rigidReps[primaryRepIndex(rigidReps)].markers;
    const agree = rigidReps.length === flowReps.length
      && Math.abs(fm.repStart - rm.repStart) <= 0.25
      && Math.abs(fm.concentricOnset - rm.concentricOnset) <= 0.25
      && Math.abs(fm.lockout - rm.lockout) <= 0.65;
    if (agree) {
      repSignal = rigidResult.points;
      reps = rigidReps;
    }
  }
  // Floor-start lifts (deadlifts, cleans…): lift-off (plates break the floor) and lockout are
  // re-read from the signal the bar speed is measured on, so drive timing and m/s always describe
  // the same motion, and setup wobbles can't be taken for the start of the pull.
  if (motionPattern === 'concentricFirst') {
    reps = refineFloorStartReps(reps, chosenPoints, duration);
  }
  // Auto-crop: the region the lifter, bar and plates occupy during each rep.
  reps = reps.map((r) => ({
    ...r,
    roi: computeMotionROI(frames, times, w, h, r.markers.repStart - 0.4, r.markers.lockout + 0.3),
  }));
  const idx = primaryRepIndex(reps);
  if (onProgress) onProgress(1.0);

  return {
    rotation,
    orientation,
    motionPattern,
    flowPoints,
    rigidDiagnostics: rigidResult ? {
      flowCorr: rigidResult.flowCorr, maxResidualRatio: rigidResult.maxResidualRatio, meanZNCC: rigidResult.meanZNCC,
      vertROM: rigidResult.vertROM, vertRatio: rigidResult.vertRatio, maxStepY: rigidResult.maxStepY, jitterRMS: rigidResult.jitterRMS,
    } : null,
    points: chosenPoints,
    repSignalSource: repSignal === flowPoints ? 'flow' : 'rigid',
    repSignal,
    detectedReps: reps,
    selectedRepIndex: idx,
    markers: reps[idx].markers,
    trackingSource,
    hasReliableBarTrack,
  };
}

function median3Filter(values) {
  const n = values.length;
  if (n < 3) return values.slice();
  const out = values.slice();
  for (let i = 1; i < n - 1; i++) {
    const a = values[i - 1], b = values[i], c = values[i + 1];
    out[i] = a + b + c - Math.min(a, b, c) - Math.max(a, b, c);
  }
  return out;
}

function pearsonAndResidual(xs, ys) {
  const n = Math.min(xs.length, ys.length);
  if (n < 6) return { r: 0, maxResidualRatio: 1 };
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let num = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const den = Math.sqrt(dx2 * dy2);
  if (den <= 1e-8 || dy2 <= 1e-8) return { r: 0, maxResidualRatio: 1 };
  const r = num / den;
  // Best linear fit xs ≈ slope * ys + intercept -> check worst-frame drift!
  const slope = num / dy2;
  const intercept = mx - slope * my;
  const spanX = Math.max(1e-4, Math.max(...xs) - Math.min(...xs));
  let maxErr = 0;
  for (let i = 0; i < n; i++) {
    const err = Math.abs(xs[i] - (slope * ys[i] + intercept));
    if (err > maxErr) maxErr = err;
  }
  return { r, maxResidualRatio: maxErr / spanX };
}

/**
 * Shi-Tomasi minimum eigenvalue of the 2x2 gradient structure tensor inside a small window.
 * Rejects 1D edges (like vertical rack posts where gy ≈ 0 -> lambdaMin ≈ 0) while strongly
 * favoring 2D plate rims, sleeve collars, and barbell ends.
 */
function shiTomasiCornerScore(gray, w, h, cx, cy, r) {
  let sxx = 0, syy = 0, sxy = 0;
  const x0 = Math.max(1, cx - r), x1 = Math.min(w - 2, cx + r);
  const y0 = Math.max(1, cy - r), y1 = Math.min(h - 2, cy + r);
  for (let y = y0; y <= y1; y++) {
    const row = y * w;
    for (let x = x0; x <= x1; x++) {
      const gx = (gray[row + x + 1] - gray[row + x - 1]) * 0.5;
      const gy = (gray[row + w + x] - gray[row - w + x]) * 0.5;
      sxx += gx * gx;
      syy += gy * gy;
      sxy += gx * gy;
    }
  }
  const trace = sxx + syy;
  const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
  return 0.5 * (trace - disc);
}

/**
 * Searches 2D-corner high-motion rigid patches seeded at peak-motion frames and tracks them
 * with tight anti-teleport ZNCC, verifying physical lockstep against global barbell optical flow.
 */
function findBestRigidBarbellTrack(frames, times, w, h, sampleFPS, flowPoints) {
  const n = frames.length;
  if (n < 10) return null;

  const flowY = flowPoints.map((p) => p.smoothY);
  const flowV = flowPoints.map((p) => Math.abs(p.velocityNormY));

  // Pick 2 active peak-motion seed frames (mid-descent and mid-press, never dead pauses!)
  let seedFrame1 = Math.floor(n * 0.30);
  let bestV1 = -1;
  for (let i = Math.floor(n * 0.12); i < Math.floor(n * 0.52); i++) {
    if (flowV[i] > bestV1) { bestV1 = flowV[i]; seedFrame1 = i; }
  }
  let seedFrame2 = Math.floor(n * 0.70);
  let bestV2 = -1;
  for (let i = Math.floor(n * 0.52); i < Math.floor(n * 0.88); i++) {
    if (flowV[i] > bestV2) { bestV2 = flowV[i]; seedFrame2 = i; }
  }
  const seedFrameIndices = seedFrame1 === seedFrame2 ? [seedFrame1] : [seedFrame1, seedFrame2];

  const r = 7; // 15x15 rigid patch (better plate/collar uniqueness!)
  const margin = r + 5;
  const searchR = Math.max(5, Math.round(h * 0.04)); // tight anti-teleport radius (~6 px on 160 px frame)
  const candidates = [];

  for (const sIdx of seedFrameIndices) {
    const prev = frames[Math.max(0, sIdx - 1)];
    const cur = frames[sIdx];
    const next = frames[Math.min(n - 1, sIdx + 1)];

    const scored = [];
    for (let y = margin; y < h - margin; y += 5) {
      for (let x = margin; x < w - margin; x += 5) {
        const k = y * w + x;
        const localDiff = Math.abs(cur[k] - prev[k]) + Math.abs(next[k] - cur[k]);
        if (localDiff < 16) continue;
        const corner = shiTomasiCornerScore(cur, w, h, x, y, 4);
        if (corner < 1200) continue;
        scored.push({ x, y, sIdx, score: localDiff * Math.sqrt(corner) });
      }
    }
    scored.sort((a, b) => b.score - a.score);
    let added = 0;
    for (const c of scored) {
      if (added >= 8) break;
      if (!candidates.some((p) => p.sIdx === sIdx && Math.hypot(p.x - c.x, p.y - c.y) < 12)) {
        candidates.push(c);
        added++;
      }
    }
  }

  if (candidates.length === 0) return null;

  let best = null;

  for (const seed of candidates) {
    const sIdx = seed.sIdx;
    const tpl = extractTemplate(frames[sIdx], w, h, seed.x, seed.y, r);
    if (tpl.norm < 50) continue;

    const xsRaw = new Array(n);
    const ysRaw = new Array(n);
    const confs = new Array(n);
    xsRaw[sIdx] = seed.x / (w - 1);
    ysRaw[sIdx] = 1 - seed.y / (h - 1);
    confs[sIdx] = 1.0;

    let maxStepY = 0;
    let cx = seed.x, cy = seed.y;
    for (let i = sIdx + 1; i < n; i++) {
      const match = findBestZNCC(frames[i], w, h, tpl, r, cx, cy, searchR, 0.018);
      const stepY = Math.abs(match.y - cy) / Math.max(1, h - 1);
      if (match.score > 0.58) {
        if (stepY > maxStepY) maxStepY = stepY;
        cx = match.x;
        cy = match.y;
      }
      xsRaw[i] = cx / (w - 1);
      ysRaw[i] = 1 - cy / (h - 1);
      confs[i] = Math.max(0, match.score);
    }

    cx = seed.x; cy = seed.y;
    for (let i = sIdx - 1; i >= 0; i--) {
      const match = findBestZNCC(frames[i], w, h, tpl, r, cx, cy, searchR, 0.018);
      const stepY = Math.abs(match.y - cy) / Math.max(1, h - 1);
      if (match.score > 0.58) {
        if (stepY > maxStepY) maxStepY = stepY;
        cx = match.x;
        cy = match.y;
      }
      xsRaw[i] = cx / (w - 1);
      ysRaw[i] = 1 - cy / (h - 1);
      confs[i] = Math.max(0, match.score);
    }

    const xsClean = median3Filter(xsRaw);
    const ysClean = median3Filter(ysRaw);
    const raw = times.map((t, i) => ({
      time: t,
      x: xsClean[i],
      y: ysClean[i],
      smoothY: ysClean[i],
      velocityNormY: 0,
      confidence: confs[i],
    }));

    const enriched = enrichTrackPoints(raw, sampleFPS);
    const meanZNCC = confs.reduce((a, b) => a + b, 0) / n;
    const ys = enriched.map((p) => p.smoothY);
    const xs = enriched.map((p) => p.x);
    const vertROM = Math.max(...ys) - Math.min(...ys);
    const horizROM = Math.max(...xs) - Math.min(...xs);
    const vertRatio = vertROM / Math.max(0.018, horizROM);
    const { r: flowCorr, maxResidualRatio } = pearsonAndResidual(ys, flowY);

    let jitterSq = 0;
    for (let i = 0; i < enriched.length; i++) {
      const d = enriched[i].y - enriched[i].smoothY;
      jitterSq += d * d;
    }
    const jitterRMS = Math.sqrt(jitterSq / enriched.length);

    // Strict barbell lock gate:
    // - Requires tight correlation with global horizontal-edge bar flow (r >= 0.90)
    // - Rejects any patch that drifts/jumps off the bar at start or end (maxResidualRatio <= 0.24)
    const isReliableBarLock =
      meanZNCC >= 0.76 &&
      vertROM >= 0.055 &&
      vertROM <= 0.55 &&
      vertRatio >= 1.35 &&
      maxStepY <= 0.042 &&
      jitterRMS <= 0.016 &&
      flowCorr >= 0.90 &&
      maxResidualRatio <= 0.26;

    const quality = (isReliableBarLock ? 5.0 : 1.0) * Math.max(0, flowCorr) * (1 - Math.min(0.8, maxResidualRatio)) * meanZNCC * Math.min(0.22, vertROM);
    if (!best || quality > best.quality) {
      best = {
        points: enriched,
        meanZNCC,
        vertROM,
        vertRatio,
        flowCorr,
        maxResidualRatio,
        maxStepY,
        jitterRMS,
        isReliableBarLock,
        quality,
      };
    }
  }

  return best;
}

/**
 * Extracts vertical bar/plate elevation via horizontal-edge moving-pixel vertical shift
 * correlation between consecutive frames.
 * - Static torso / bench / walls have zero temporal diff -> ignored.
 * - Vertical rack posts have zero vertical gradient (|dy| ≈ 0) -> ignored!
 * - Horizontal barbell shaft + top/bottom plate rims have strong |dy| AND motion -> locked!
 */
export function extractVerticalOpticalFlowTrack(frames, times, w, h) {
  const n = frames.length;
  const maxShift = Math.max(5, Math.round(h * 0.05));
  const yIntegrated = new Float64Array(n);
  yIntegrated[0] = 0;

  const shifts = new Array(n).fill(null);
  const actives = [];
  for (let f = 1; f < n; f++) {
    // Horizontal-edge moving pixels only (barbell shaft & plate rims; not rack posts or torso).
    const res = frameVerticalShift(frames[f - 1], frames[f], w, h, maxShift);
    shifts[f] = res;
    if (res) actives.push(res.active);
  }
  actives.sort((a, b) => a - b);
  const p90Active = actives.length ? actives[Math.floor(actives.length * 0.9)] : 0;
  const refActive = Math.max(12, p90Active * 0.12);

  for (let f = 1; f < n; f++) {
    const res = shifts[f];
    if (!res) {
      yIntegrated[f] = yIntegrated[f - 1];
      continue;
    }
    // Suppress tiny isolated motion (head nod, strap swing, background person) once the bar &
    // plates have stopped moving at lockout.
    const wAct = Math.min(1, Math.max(0, (res.active - refActive * 0.35) / Math.max(1, refActive * 0.65)));
    const dyNorm = (-res.shift / Math.max(1, h)) * wAct;
    yIntegrated[f] = yIntegrated[f - 1] + dyNorm;
  }

  // Motion-weighted drift removal when the clip returns near its starting level: distributes any
  // small integration residual only across moving frames (|dy|), never tilting motionless holds!
  const totalDrift = yIntegrated[n - 1] - yIntegrated[0];
  let minRaw = Infinity, maxRaw = -Infinity, pathLen = 0;
  for (let i = 0; i < n; i++) {
    if (yIntegrated[i] < minRaw) minRaw = yIntegrated[i];
    if (yIntegrated[i] > maxRaw) maxRaw = yIntegrated[i];
    if (i > 0) pathLen += Math.abs(yIntegrated[i] - yIntegrated[i - 1]);
  }
  const rawSpan = Math.max(1e-4, maxRaw - minRaw);
  const detrended = new Float64Array(n);
  const applyDetrend = Math.abs(totalDrift) < rawSpan * 0.40 && pathLen > 1e-5;
  let cumMove = 0;
  detrended[0] = yIntegrated[0];
  for (let i = 1; i < n; i++) {
    cumMove += Math.abs(yIntegrated[i] - yIntegrated[i - 1]);
    detrended[i] = yIntegrated[i] - (applyDetrend ? totalDrift * (cumMove / pathLen) : 0);
  }

  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    if (detrended[i] < minY) minY = detrended[i];
    if (detrended[i] > maxY) maxY = detrended[i];
  }
  const span = Math.max(1e-4, maxY - minY);
  const scale = Math.min(1.0, 0.55 / span);

  return times.map((t, i) => {
    const yVal = 0.22 + (detrended[i] - minY) * scale;
    return {
      time: t,
      x: 0.5,
      y: yVal,
      smoothY: yVal,
      velocityNormY: 0,
      confidence: 0.8,
    };
  });
}

// MARK: - Automatic 450 mm Plate Calibration (Zero User Input)

/**
 * Decodes one frame at (w × h) and returns RGB + luma planes.
 */
async function grabFrameRGB(video, t, w, h, ctx, rotation = 0) {
  await seekVideoOnce(video, t);
  drawVideoOriented(ctx, video, rotation, w, h);
  const img = ctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const gray = new Float32Array(n);
  for (let p = 0, q = 0; q < n; p += 4, q++) {
    r[q] = img[p];
    g[q] = img[p + 1];
    b[q] = img[p + 2];
    gray[q] = img[p] * 0.299 + img[p + 1] * 0.587 + img[p + 2] * 0.114;
  }
  return { r, g, b, gray, w, h };
}

/**
 * Edge map of ONLY the layer that changed between two frames of the same rep.
 * Static gym background (rack uprights, walls, bench) has zero temporal change -> removed,
 * so plate rims and the bar dominate.
 */
export function buildMovingEdgeMap(F, G) {
  const { w, h } = F;
  const n = w * h;
  const diff = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    diff[k] = (Math.abs(F.r[k] - G.r[k]) + Math.abs(F.g[k] - G.g[k]) + Math.abs(F.b[k] - G.b[k])) / 3;
  }
  const mag = new Float32Array(n);
  const gxA = new Float32Array(n);
  const gyA = new Float32Array(n);
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const k = y * w + x;
      // 3×3 mean temporal change around the pixel
      let ch = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const row = k + dy * w;
        ch += diff[row - 1] + diff[row] + diff[row + 1];
      }
      ch /= 9;
      if (ch < 12) continue;
      // Sobel gradient on luma
      const gr = F.gray;
      const gx = (gr[k - w + 1] + 2 * gr[k + 1] + gr[k + w + 1]) - (gr[k - w - 1] + 2 * gr[k - 1] + gr[k + w - 1]);
      const gy = (gr[k + w - 1] + 2 * gr[k + w] + gr[k + w + 1]) - (gr[k - w - 1] + 2 * gr[k - w] + gr[k - w + 1]);
      const m = Math.hypot(gx, gy) / 4;
      if (m < 9) continue;
      mag[k] = m;
      gxA[k] = gx;
      gyA[k] = gy;
    }
  }
  return { mag, gx: gxA, gy: gyA, w, h };
}

const ELLIPSE_SAMPLES = 64;
const ELLIPSE_COS = Array.from({ length: ELLIPSE_SAMPLES }, (_, i) => Math.cos((i / ELLIPSE_SAMPLES) * Math.PI * 2));
const ELLIPSE_SIN = Array.from({ length: ELLIPSE_SAMPLES }, (_, i) => Math.sin((i / ELLIPSE_SAMPLES) * Math.PI * 2));

/**
 * Scores an axis-aligned ellipse (centre cx,cy; semi-axes a horizontal, b vertical) against an
 * oriented moving-edge map: a sample counts as a hit only if a moving edge sits on the contour
 * (±1 px along the normal) with its gradient aligned to the ellipse normal.
 */
function scoreEllipse(E, cx, cy, a, b, minInFrame = 0.55) {
  const { mag, gx, gy, w, h } = E;
  let valid = 0, hits = 0, topValid = 0, topHits = 0, botValid = 0, botHits = 0;
  for (let i = 0; i < ELLIPSE_SAMPLES; i++) {
    const c = ELLIPSE_COS[i];
    const s = ELLIPSE_SIN[i];
    const px = cx + a * c;
    const py = cy + b * s;
    if (px < 2 || py < 2 || px > w - 3 || py > h - 3) continue;
    valid++;
    let nx = c / Math.max(1e-3, a);
    let ny = s / Math.max(1e-3, b);
    const nl = Math.hypot(nx, ny) || 1;
    nx /= nl;
    ny /= nl;
    const isTop = s < -0.64;
    const isBot = s > 0.64;
    if (isTop) topValid++;
    if (isBot) botValid++;
    let hit = false;
    for (let d = -1; d <= 1 && !hit; d++) {
      const qx = Math.round(px + nx * d);
      const qy = Math.round(py + ny * d);
      const k = qy * w + qx;
      const m = mag[k];
      if (m <= 0) continue;
      const align = Math.abs(gx[k] * nx + gy[k] * ny) / (m * 4);
      if (align >= 0.78) hit = true;
    }
    if (hit) {
      hits++;
      if (isTop) topHits++;
      if (isBot) botHits++;
    }
  }
  if (valid < ELLIPSE_SAMPLES * minInFrame || topValid < 4) return null;
  return {
    coverage: hits / valid,
    topCov: topHits / topValid,
    botCov: botValid ? botHits / botValid : 0,
    inFrame: valid / ELLIPSE_SAMPLES,
  };
}

/**
 * Finds the best plate-like ellipse in a moving-edge map. Candidates are seeded from vertical
 * pairs of horizontal moving edges (the plate's top & bottom rims), which keeps the search fast,
 * then refined locally. Returns vertical semi-axis `b` = true plate radius in pixels even when the
 * camera sees the plate obliquely (yaw foreshortens only the horizontal axis).
 */
export function findPlateEllipse(E, opts = {}) {
  const { w, h, mag, gx, gy } = E;
  const bMin = Math.max(8, Math.round((opts.minNormDiam ?? 0.05) * h * 0.5));
  const bMax = Math.round((opts.maxNormDiam ?? 0.30) * h * 0.5);
  const yBand = opts.yBand || [0, h - 1];
  const kValues = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

  // Column-wise horizontal moving edges (|gy| dominant)
  const colEdges = Array.from({ length: w }, () => []);
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const k = y * w + x;
      if (mag[k] <= 0) continue;
      if (Math.abs(gy[k]) < Math.abs(gx[k]) * 1.6) continue;
      colEdges[x].push(y);
    }
  }

  const seeds = [];
  for (let x = 2; x < w - 2; x += 1) {
    const ys = colEdges[x];
    if (ys.length < 2) continue;
    // collapse runs of adjacent pixels into single edge positions
    const edges = [];
    for (const y of ys) {
      if (edges.length && y - edges[edges.length - 1].y1 <= 1) edges[edges.length - 1].y1 = y;
      else edges.push({ y0: y, y1: y });
    }
    const pos = edges.map((e) => 0.5 * (e.y0 + e.y1));
    for (let i = 0; i < pos.length; i++) {
      for (let j = i + 1; j < pos.length; j++) {
        const b = 0.5 * (pos[j] - pos[i]);
        if (b < bMin) continue;
        if (b > bMax) break;
        const cy = 0.5 * (pos[i] + pos[j]);
        if (cy < yBand[0] || cy > yBand[1]) continue;
        seeds.push({ cx: x, cy, b });
      }
    }
  }
  if (seeds.length === 0) return null;

  // Subsample seeds if there are a lot of them (keeps phones fast)
  const stride = Math.max(1, Math.ceil(seeds.length / 9000));
  let scored = [];
  for (let s = 0; s < seeds.length; s += stride) {
    const sd = seeds[s];
    for (const kk of kValues) {
      const a = sd.b * kk;
      const sc = scoreEllipse(E, sd.cx, sd.cy, a, sd.b);
      if (!sc || sc.topCov < 0.3 || sc.botCov < 0.3) continue;
      scored.push({ cx: sd.cx, cy: sd.cy, a, b: sd.b, ...sc });
    }
  }
  if (scored.length === 0) return null;
  scored.sort((p, q) => q.coverage - p.coverage);
  scored = scored.slice(0, 12);

  // Local refinement of the best candidates
  let best = null;
  for (const c of scored) {
    let cur = c;
    for (let iter = 0; iter < 3; iter++) {
      let improved = false;
      for (const dcx of [-1, 0, 1]) {
        for (const dcy of [-1, 0, 1]) {
          for (const db of [-1, 0, 1]) {
            for (const dk of [-0.05, 0, 0.05]) {
              const b = cur.b + db;
              const k = Math.max(0.45, Math.min(1.08, cur.a / cur.b + dk));
              if (b < bMin || b > bMax) continue;
              const sc = scoreEllipse(E, cur.cx + dcx, cur.cy + dcy, k * b, b);
              if (sc && sc.coverage > cur.coverage + 1e-6 && sc.topCov >= 0.3 && sc.botCov >= 0.3) {
                cur = { cx: cur.cx + dcx, cy: cur.cy + dcy, a: k * b, b, ...sc };
                improved = true;
              }
            }
          }
        }
      }
      if (!improved) break;
    }
    // Mild preference for larger rims (outer plate edge beats inner hub rings)
    const rank = cur.coverage * (1 + 0.12 * (cur.b / Math.max(1, bMax)));
    if (!best || rank > best.rank) best = { ...cur, rank };
  }
  return best;
}

/**
 * Centre-only search for an ellipse of KNOWN shape (a, b) — used to re-find the same plate at
 * the bottom of the rep, where it is often partly cut off by the frame edge or the lifter.
 */
function findShapedEllipse(E, a, b, xRange, yRange) {
  let best = null;
  for (let cy = Math.round(yRange[0]); cy <= Math.round(yRange[1]); cy++) {
    for (let cx = Math.round(xRange[0]); cx <= Math.round(xRange[1]); cx++) {
      const sc = scoreEllipse(E, cx, cy, a, b, 0.35);
      if (!sc || sc.topCov < 0.35) continue;
      if (!best || sc.coverage > best.coverage) best = { cx, cy, a, b, ...sc };
    }
  }
  return best;
}

/**
 * Automatically measures a standard 450 mm plate — no user input:
 *  1. Moving-edge map at lockout vs bottom (static gym background cancels out).
 *  2. Full ellipse search at lockout (plate is clearest at the top of the rep).
 *  3. Same-shape centre search at the bottom frame -> true plate travel in pixels.
 *  4. Metric scale transfers to the bar track through bar rigidity.
 * Vertical semi-axis = true radius even when the camera sees the plate obliquely.
 * Returns `{ failed: true }` whenever the measurement isn't trustworthy (app then hides m/s).
 */
export async function autoCalibratePlate(video, { bottomTime, topTime, trackPoints, rotation = 0 }) {
  if (!trackPoints?.length || !(topTime > bottomTime)) return { failed: true, reason: 'no-track' };
  const [vw, vh] = orientedSize(video.videoWidth || 1080, video.videoHeight || 1920, rotation);
  const longSide = 480;
  const w = vw >= vh ? longSide : Math.max(160, Math.round(longSide * vw / vh));
  const h = vw >= vh ? Math.max(160, Math.round(longSide * vh / vw)) : longSide;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  const con = topTime - bottomTime;
  const Ft = await grabFrameRGB(video, topTime, w, h, ctx, rotation);
  const Fb = await grabFrameRGB(video, bottomTime, w, h, ctx, rotation);
  const et = findPlateEllipse(buildMovingEdgeMap(Ft, Fb), {});
  if (!et || et.coverage < 0.55) return { failed: true, reason: 'no-plate-top', debug: { et, w, h } };

  const trackTop = interpolatePoint(trackPoints, topTime).smoothY;
  const measurements = [];
  let debugBottom = null;
  for (const frac of [0, 0.2, 0.4, 0.6]) {
    const tf = bottomTime + frac * con;
    const F = frac === 0 ? Fb : await grabFrameRGB(video, tf, w, h, ctx, rotation);
    const dTrack = trackTop - interpolatePoint(trackPoints, tf).smoothY; // normalized, >0
    if (!(dTrack > 0.008)) continue;
    const dTrackPx = dTrack * h;
    // Plate is at a different depth than the tracked point: allow 0.5×–2× of the track's travel.
    const ef = findShapedEllipse(
      buildMovingEdgeMap(F, Ft),
      et.a,
      et.b,
      [et.cx - 0.10 * w, et.cx + 0.10 * w],
      [et.cy + 0.5 * dTrackPx - 3, et.cy + 2.0 * dTrackPx + 3]
    );
    if (frac === 0) debugBottom = ef;
    if (!ef || ef.coverage < 0.5) continue;
    const dPlateNorm = (ef.cy - et.cy) / h;
    if (dPlateNorm < 0.01) continue;
    measurements.push({ frac, tf, ef, ratio: dPlateNorm / dTrack, dPlateNorm, coverage: ef.coverage });
  }
  if (measurements.length === 0) return { failed: true, reason: 'plate-hidden', debug: { eb: debugBottom, et, w, h } };

  // Prefer the measurement with the largest travel (most precise); require agreement if several.
  measurements.sort((p, q) => q.dPlateNorm - p.dPlateNorm);
  const ratios = measurements.map((m) => m.ratio).sort((a, b) => a - b);
  const medRatio = ratios[Math.floor(ratios.length / 2)];
  const consistent = measurements.filter((m) => Math.abs(m.ratio - medRatio) / medRatio <= 0.22);
  if (measurements.length >= 2 && consistent.length < 2) {
    return { failed: true, reason: 'inconsistent', debug: { eb: measurements[0].ef, et, w, h, measurements } };
  }
  const chosen = consistent[0] || measurements[0];
  const result = evaluatePlateScale(et, chosen, w, h, trackPoints, bottomTime, topTime);
  if (!result) return { failed: true, reason: 'sanity', debug: { eb: chosen.ef, et, w, h, measurements } };
  return { ...result, debug: { eb: chosen.ef, et, w, h, measurements } };
}

function evaluatePlateScale(et, m, w, h, trackPoints, bottomTime, topTime) {
  const plateNormDiam = (2 * et.b) / h;
  if (plateNormDiam < 0.04 || plateNormDiam > 0.40) return null;
  const plateDiameterMeters = 0.45;
  const metersPerNormYAtPlate = plateDiameterMeters / plateNormDiam;
  const metersPerNormY = metersPerNormYAtPlate * m.ratio; // scale for the TRACK's units
  const dTrackTotal = interpolatePoint(trackPoints, topTime).smoothY - interpolatePoint(trackPoints, bottomTime).smoothY;
  const romMeters = dTrackTotal * metersPerNormY;
  if (!(romMeters >= 0.12 && romMeters <= 0.95)) return null;
  const mcv = romMeters / Math.max(0.05, topTime - bottomTime);
  if (!(mcv >= 0.06 && mcv <= 2.2)) return null;
  return {
    source: 'auto',
    frameTime: topTime,
    centerX: et.cx / (w - 1),
    centerY: 1 - et.cy / (h - 1),
    normWidth: (2 * et.a) / w,
    normHeight: plateNormDiam,
    plateDiameterMeters,
    metersPerNormY,
    romMeters,
    confidence: Math.min(et.coverage, m.coverage),
    ellipses: {
      measured: { cx: m.ef.cx / w, cy: m.ef.cy / h, a: m.ef.a / w, b: m.ef.b / h, time: m.tf },
      top: { cx: et.cx / w, cy: et.cy / h, a: et.a / w, b: et.b / h, time: topTime },
    },
  };
}

function extractTemplate(gray, w, h, cx, cy, r) {
  const side = 2 * r + 1;
  const vals = new Float32Array(side * side);
  let mean = 0;
  let idx = 0;
  for (let dy = -r; dy <= r; dy++) {
    const y = Math.max(0, Math.min(h - 1, cy + dy));
    for (let dx = -r; dx <= r; dx++) {
      const x = Math.max(0, Math.min(w - 1, cx + dx));
      const v = gray[y * w + x];
      vals[idx++] = v;
      mean += v;
    }
  }
  mean /= vals.length;
  let normSq = 0;
  for (let i = 0; i < vals.length; i++) {
    vals[i] -= mean;
    normSq += vals[i] * vals[i];
  }
  return { vals, norm: Math.sqrt(normSq) + 1e-6, side };
}

function findBestZNCC(gray, w, h, tpl, r, prevX, prevY, searchR, distPenalty = 0) {
  const xMin = Math.max(r, prevX - searchR);
  const xMax = Math.min(w - 1 - r, prevX + searchR);
  const yMin = Math.max(r, prevY - searchR);
  const yMax = Math.min(h - 1 - r, prevY + searchR);

  let bestObj = -2;
  let bestScore = -2;
  let bestX = prevX;
  let bestY = prevY;
  const tVals = tpl.vals;
  const tNorm = tpl.norm;
  const count = tVals.length;
  const invR = 1 / Math.max(1, searchR);

  for (let cy = yMin; cy <= yMax; cy += 2) {
    for (let cx = xMin; cx <= xMax; cx += 2) {
      const raw = scoreZNCC(gray, w, cx, cy, r, tVals, tNorm, count);
      const obj = raw - distPenalty * Math.hypot(cx - prevX, cy - prevY) * invR;
      if (obj > bestObj) {
        bestObj = obj;
        bestScore = raw;
        bestX = cx;
        bestY = cy;
      }
    }
  }

  const rxMin = Math.max(xMin, bestX - 2);
  const rxMax = Math.min(xMax, bestX + 2);
  const ryMin = Math.max(yMin, bestY - 2);
  const ryMax = Math.min(yMax, bestY + 2);
  for (let cy = ryMin; cy <= ryMax; cy++) {
    for (let cx = rxMin; cx <= rxMax; cx++) {
      const raw = scoreZNCC(gray, w, cx, cy, r, tVals, tNorm, count);
      const obj = raw - distPenalty * Math.hypot(cx - prevX, cy - prevY) * invR;
      if (obj > bestObj) {
        bestObj = obj;
        bestScore = raw;
        bestX = cx;
        bestY = cy;
      }
    }
  }

  return { x: bestX, y: bestY, score: bestScore };
}

function scoreZNCC(gray, w, cx, cy, r, tVals, tNorm, count) {
  let sum = 0;
  let sumSq = 0;
  let dot = 0;
  let idx = 0;
  for (let dy = -r; dy <= r; dy++) {
    const row = (cy + dy) * w;
    for (let dx = -r; dx <= r; dx++) {
      const v = gray[row + cx + dx];
      sum += v;
      sumSq += v * v;
      dot += v * tVals[idx++];
    }
  }
  const mean = sum / count;
  const varSum = Math.max(0, sumSq - count * mean * mean);
  const denom = Math.sqrt(varSum) * tNorm;
  return denom > 1e-5 ? dot / denom : 0;
}
