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

  // Structural Valley (squat/bench: top → bottom → top) vs Arch/Step (deadlift: floor → top [→ floor],
  // even when whole-frame optical flow dips during pre-lift walk-in / bending over to grip the bar!).
  let iMin = 0;
  for (let i = 1; i < n; i++) if (ys[i] < ys[iMin]) iMin = i;
  let preTop = ys[0];
  for (let i = 0; i <= iMin; i++) if (ys[i] > preTop) preTop = ys[i];
  let iPostTop = iMin;
  for (let i = iMin; i < n; i++) if (ys[i] > ys[iPostTop]) iPostTop = i;
  const postTop = ys[iPostTop];

  const downBeforeMin = preTop - ys[iMin];
  const upAfterMin = postTop - ys[iMin];

  // Also check the primary upward climb into the global peak:
  let iPeak = 0;
  for (let i = 1; i < n; i++) if (ys[i] > ys[iPeak]) iPeak = i;
  let iFloorBeforePeak = 0;
  for (let i = 1; i <= iPeak; i++) if (ys[i] < ys[iFloorBeforePeak]) iFloorBeforePeak = i;
  let preFloorMax = ys[0];
  for (let i = 0; i <= iFloorBeforePeak; i++) if (ys[i] > preFloorMax) preFloorMax = ys[i];
  const preDip = preFloorMax - ys[iFloorBeforePeak];
  const mainRise = ys[iPeak] - ys[iFloorBeforePeak];

  // What happens after the global peak? A single deadlift with lowering drops back to the floor and stays low.
  let iMinAfterPeak = iPeak;
  for (let i = iPeak; i < n; i++) if (ys[i] < ys[iMinAfterPeak]) iMinAfterPeak = i;
  let maxAfterDrop = ys[iMinAfterPeak];
  for (let i = iMinAfterPeak; i < n; i++) if (ys[i] > maxAfterDrop) maxAfterDrop = ys[i];
  const postDrop = ys[iPeak] - ys[iMinAfterPeak];
  const postRecovery = maxAfterDrop - ys[iMinAfterPeak];

  // Deadlift preceded by a setup bend-down: peak lockout is substantially higher than pre-setup height
  // AND either preDip is < 62% of the pull rise, OR the bar drops back to the floor after lockout without rebounding.
  if (mainRise >= span * 0.55) {
    if (preDip < mainRise * 0.58) return 'concentricFirst';
    if (ys[iPeak] - preFloorMax > mainRise * 0.16 && postDrop >= mainRise * 0.65 && postRecovery < mainRise * 0.30) {
      return 'concentricFirst';
    }
  }
  if (downBeforeMin >= span * 0.58 && upAfterMin >= span * 0.45 && downBeforeMin >= upAfterMin * 0.62) {
    return 'eccentricFirst';
  }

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
/**
 * Builds an edge-preserving position & one-sided instantaneous velocity trace from `points`.
 * Median-3 filtering removes 1-frame spikes while preserving sharp lift-offs, chest pauses,
 * lockout arrests, and touch-and-go reversals with zero wide-window temporal smearing.
 */
function buildKinematicTrace(points) {
  const n = points ? points.length : 0;
  const times = points.map((pt) => pt.time);
  const rawYs = points.map((pt) => (Number.isFinite(pt.y) ? pt.y : pt.smoothY));
  const smoothYs = points.map((pt) => (Number.isFinite(pt.smoothY) ? pt.smoothY : pt.y));
  const macroVs = points.map((pt) => pt.velocityNormY ?? 0);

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

  const vStep = new Float64Array(Math.max(0, n - 1));
  const tMid = new Float64Array(Math.max(0, n - 1));
  for (let i = 0; i < n - 1; i++) {
    const dt = Math.max(1e-4, times[i + 1] - times[i]);
    vStep[i] = (yTight[i + 1] - yTight[i]) / dt;
    tMid[i] = 0.5 * (times[i] + times[i + 1]);
  }

  const diffs = [];
  for (let i = 1; i < vStep.length; i++) diffs.push(Math.abs(vStep[i] - vStep[i - 1]) * 0.7071);
  diffs.sort((a, b) => a - b);
  const baseNoiseV = diffs.length ? Math.max(0.003, diffs[Math.floor(diffs.length * 0.30)]) : 0.005;

  const kShort = Math.max(1, Math.round(0.085 / dtMed));
  const kMed = Math.max(kShort + 1, Math.round(0.17 / dtMed));
  const forwardVel = (i, span = kShort) => {
    const j = Math.min(n - 1, i + span);
    return j > i ? (yTight[j] - yTight[i]) / Math.max(1e-4, times[j] - times[i]) : 0;
  };
  const backwardVel = (i, span = kShort) => {
    const j = Math.max(0, i - span);
    return i > j ? (yTight[i] - yTight[j]) / Math.max(1e-4, times[i] - times[j]) : 0;
  };

  return { n, times, rawYs, smoothYs, macroVs, dtMed, yTight, vStep, tMid, kShort, kMed, baseNoiseV, forwardVel, backwardVel };
}

/**
 * Detects floor-start lift-off (exact moment the plates break the floor) by tracing BACKWARD on
 * instantaneous bar velocity from the core concentric pull to the first floor-rest arrest.
 * Never references a global `min(y)` from setup bend-downs, and never crosses a stationary rest
 * on the floor into earlier slack-pull blips, hip pumps, or bar rolling.
 */
export function findFloorStartOnset(points, lowerBound, upperBound, roughOnset = null, roughLockout = null) {
  const n = points ? points.length : 0;
  if (n < 4) return Math.max(0, roughOnset ?? lowerBound);
  const K = buildKinematicTrace(points);
  const { times, yTight, smoothYs, macroVs, vStep, tMid, kShort, kMed, dtMed, baseNoiseV, forwardVel, backwardVel } = K;

  const i0 = firstIndexAtOrAfter(times, lowerBound);
  const i1 = Math.max(i0 + 2, lastIndexAtOrBefore(times, upperBound));
  if (i1 - i0 < 3) return times[i0] ?? lowerBound;

  // First locate the concentric top `iTop` inside the window, then pick peak velocity `P` strictly
  // inside the main climb (>= 30 % up toward `topY`) so a fast, short slack jerk or hip snap near
  // the floor can NEVER out-vote a heavy, slower deadlift pull!
  const pLo = roughOnset != null ? firstIndexAtOrAfter(times, Math.max(lowerBound, roughOnset - 1.2)) : i0;
  const pHi = roughLockout != null ? Math.max(pLo + 1, lastIndexAtOrBefore(times, Math.min(upperBound, roughLockout + 0.35))) : i1;
  let iTop = pLo;
  for (let i = pLo; i <= i1; i++) {
    if (yTight[i] >= yTight[iTop]) iTop = i;
    else if (i > pHi && yTight[iTop] - yTight[i] > 0.04) break;
  }
  const topY = yTight[iTop];
  let winMinY = topY;
  for (let i = i0; i <= iTop; i++) if (yTight[i] < winMinY) winMinY = yTight[i];
  const winSpan = Math.max(1e-4, topY - winMinY);
  const climbBandFloor = winMinY + winSpan * 0.30;

  let P = iTop;
  let peakV = -Infinity;
  for (let i = i0; i <= iTop; i++) {
    if (yTight[i] < climbBandFloor) continue;
    const v = Math.max(macroVs[i], backwardVel(i, kShort), forwardVel(i, kShort));
    if (v > peakV) { peakV = v; P = i; }
  }
  if (!(peakV > 1e-4)) return roughOnset ?? times[i0];

  const noiseV = Math.min(peakV * 0.07, baseNoiseV);
  const stopVel = Math.max(peakV * 0.05, noiseV * 1.6, 0.006);

  // Walk BACKWARD from peak speed P to the first true floor-rest velocity arrest.
  // Skip mid-pull knee stalls (where an active >= 22 % climb at >= 25 % peak speed happened right
  // before the stall without dropping back down), while stopping dead at pre-pull floor pauses!
  let jRest = i0;
  for (let j = P; j >= i0; j--) {
    const vB = backwardVel(j, kShort);
    const prevStep = j > 0 ? vStep[j - 1] : 0;
    const atRest = j === i0 || (vB <= stopVel && prevStep <= stopVel * 1.35);
    if (!atRest) continue;

    // Check if an active first-stage pull occurred within 1.5 s right before `j` (mid-pull knee stall).
    const lookBackIdx = firstIndexAtOrAfter(times, Math.max(times[i0], times[j] - 1.5));
    let minPreY = yTight[j];
    let minPreIdx = j;
    for (let m = j; m >= lookBackIdx; m--) {
      // Stop looking back if we hit an earlier peak higher than `j` (that would be a prior rep's descent!).
      if (yTight[m] > yTight[j] + Math.max(0.025, (topY - yTight[j]) * 0.25)) break;
      if (yTight[m] < minPreY) { minPreY = yTight[m]; minPreIdx = m; }
    }
    let maxPreVel = 0;
    for (let m = minPreIdx; m < j; m++) {
      const vM = Math.max(forwardVel(m, kShort), macroVs[m]);
      if (vM > maxPreVel) maxPreVel = vM;
    }
    const estTotalRise = Math.max(1e-4, topY - minPreY);
    const preClimb = yTight[j] - minPreY;
    const isMidPullStall = j > i0 && preClimb >= estTotalRise * 0.22 && maxPreVel >= peakV * 0.25;
    if (!isMidPullStall) {
      jRest = j;
      break;
    }
  }

  // Local resting bar height right before lift-off (never 2 s earlier during setup bend-downs).
  const restSamples = [];
  for (let k = jRest; k >= i0 && times[jRest] - times[k] <= 0.22; k--) {
    if (Math.abs(backwardVel(k, kShort)) <= stopVel * 2.5) restSamples.push(yTight[k]);
  }
  restSamples.sort((a, b) => a - b);
  let restY = restSamples.length ? restSamples[Math.floor(restSamples.length / 2)] : yTight[jRest];
  let trueRise = Math.max(1e-4, topY - restY);

  // Post-rest floor-pause guard: if a small bar-bend / slack twitch (< 8 % of rise) is followed by
  // another stationary pause on the floor before `P`, lift-off is AFTER that pause (fixes IMG_0404).
  for (let k = jRest + 1; k < P; k++) {
    if (yTight[k] - restY > trueRise * 0.09) break;
    if (forwardVel(k, kShort) <= stopVel && (k >= n - 1 || vStep[k] <= stopVel * 1.2)) {
      jRest = k;
      restY = yTight[k];
      trueRise = Math.max(1e-4, topY - restY);
    }
  }

  // Sub-frame crossing where the plates break >= 2 % of pull height off `restY` with active speed.
  const breakY = restY + trueRise * 0.02;
  let onset = times[jRest];
  for (let k = Math.max(i0, jRest - 1); k < P; k++) {
    if (yTight[k] < breakY && yTight[k + 1] >= breakY) {
      const tPos = interpolatedCrossingTime(times, yTight, k, k + 1, breakY);
      // Refine with velocity crossing right before `k + 1` when crisp.
      let tVel = tPos;
      const liftVel = Math.max(stopVel, peakV * 0.065);
      for (let m = Math.min(vStep.length - 1, k); m > Math.max(0, jRest - 2); m--) {
        if (vStep[m - 1] < liftVel && vStep[m] >= liftVel) {
          const frac = (liftVel - vStep[m - 1]) / Math.max(1e-9, vStep[m] - vStep[m - 1]);
          tVel = tMid[m - 1] + (tMid[m] - tMid[m - 1]) * Math.max(0, Math.min(1, frac));
          break;
        }
      }
      onset = Math.max(times[jRest] - dtMed * 0.35, Math.min(tPos, Math.max(tVel, tPos - 0.05)));
      break;
    }
  }
  return Math.max(lowerBound, Math.min(times[P], onset));
}

/**
 * Detects eccentric repStart (settled top right before squat/bench descent) by tracing BACKWARD on
 * instantaneous downward bar velocity from the core descent to the first top velocity arrest.
 * Uses the rep's own post-bottom lockout height for its height gate so high J-hooks before a squat
 * walkout or bench bring-out never pull repStart 1–2 seconds early into the unrack.
 */
export function findEccentricRepStart(points, lowerBound, bottomTime, postLockoutY) {
  const n = points ? points.length : 0;
  if (n < 4) return lowerBound;
  const K = buildKinematicTrace(points);
  const { times, yTight, macroVs, vStep, tMid, kShort, dtMed, baseNoiseV, forwardVel, backwardVel } = K;

  const iBottom = lastIndexAtOrBefore(times, bottomTime);
  const i0 = Math.min(iBottom, firstIndexAtOrAfter(times, Math.max(lowerBound, bottomTime - 4.5)));
  if (iBottom - i0 < 2) return Math.min(times[i0] ?? lowerBound, bottomTime - 0.10);

  const bottomY = yTight[iBottom];
  let preMaxY = bottomY;
  for (let i = i0; i <= iBottom; i++) if (yTight[i] > preMaxY) preMaxY = yTight[i];
  const refSpan = Math.max(0.015, postLockoutY != null ? Math.min(preMaxY - bottomY, postLockoutY - bottomY) : (preMaxY - bottomY));

  // Peak downward speed inside the core 15 %..80 % descent band (ignores unrack jolt at the very top).
  let iPeakDown = i0;
  let peakDown = 0;
  for (let i = i0; i <= iBottom; i++) {
    const hFrac = (yTight[i] - bottomY) / refSpan;
    if (hFrac < 0.12 || hFrac > 0.82) continue;
    const vd = Math.max(-macroVs[i], -backwardVel(i, kShort), -forwardVel(i, kShort));
    if (vd > peakDown) { peakDown = vd; iPeakDown = i; }
  }
  if (!(peakDown > 1e-4)) {
    for (let i = i0; i <= iBottom; i++) {
      const vd = Math.max(-macroVs[i], -backwardVel(i, kShort));
      if (vd > peakDown) { peakDown = vd; iPeakDown = i; }
    }
  }
  if (!(peakDown > 1e-4)) return Math.min(times[i0], bottomTime - 0.10);

  const noiseV = Math.min(peakDown * 0.08, baseNoiseV);
  const stopDown = Math.max(peakDown * 0.08, noiseV * 1.6, 0.006);

  // Walk BACKWARD from iPeakDown to the first settled top arrest (>= 58 % of refSpan above bottom).
  let jStart = i0;
  for (let j = iPeakDown; j >= i0; j--) {
    const nearTop = yTight[j] >= bottomY + refSpan * 0.58;
    const vDownBack = -backwardVel(j, kShort);
    if (nearTop && vDownBack <= stopDown) {
      jStart = j;
      break;
    }
  }
  if (yTight[jStart] < bottomY + refSpan * 0.55) {
    let best = i0;
    for (let j = i0; j <= iPeakDown; j++) if (yTight[j] > yTight[best]) best = j;
    jStart = best;
  }

  // If the lifter settled/braced near `yTight[jStart]` before breaking knees/elbows, advance past the brace.
  const startTopY = yTight[jStart];
  for (let k = jStart + 1; k < iPeakDown; k++) {
    if (startTopY - yTight[k] > refSpan * 0.07) break;
    if (-forwardVel(k, kShort) <= stopDown) jStart = k;
  }

  let repStart = times[jStart];
  const dropY = yTight[jStart] - refSpan * 0.025;
  for (let k = jStart; k < iPeakDown; k++) {
    if (yTight[k] > dropY && yTight[k + 1] <= dropY) {
      const tPos = interpolatedCrossingTime(times, yTight, k, k + 1, dropY);
      let tVel = tPos;
      const startVel = Math.max(stopDown, peakDown * 0.10);
      for (let m = Math.min(vStep.length - 1, k); m >= Math.max(1, jStart); m--) {
        if (-vStep[m - 1] < startVel && -vStep[m] >= startVel) {
          const frac = (startVel - (-vStep[m - 1])) / Math.max(1e-9, (-vStep[m]) - (-vStep[m - 1]));
          tVel = tMid[m - 1] + (tMid[m] - tMid[m - 1]) * Math.max(0, Math.min(1, frac));
          break;
        }
      }
      repStart = Math.max(times[jStart] - dtMed * 0.35, Math.min(tPos, Math.max(tVel, tPos - 0.06)));
      break;
    }
  }
  return Math.max(lowerBound, Math.min(repStart, bottomTime - 0.10));
}

export function findConcentricLockout(points, onsetTime, boundTime, { minTopY = null, poseAngles = null } = {}) {
  const n = points ? points.length : 0;
  if (n < 4) return Math.max(onsetTime + 0.12, boundTime);
  const K = buildKinematicTrace(points);
  const { times, smoothYs, macroVs, yTight, vStep, tMid, kShort, kMed, baseNoiseV, forwardVel, backwardVel } = K;
  const xsTight = median3Filter(points.map((p) => (Number.isFinite(p.x) ? p.x : 0.5)));

  const iOnset = firstIndexAtOrAfter(times, onsetTime);
  const iBound = Math.max(iOnset + 1, lastIndexAtOrBefore(times, boundTime));
  if (iBound - iOnset < 2) return Math.max(onsetTime + 0.12, times[iBound] ?? boundTime);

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

  // Core transit velocity across interior lift frames [15% -> 80% of rise]: immune to start/end tails.
  const y15 = baseY + conRise * 0.15;
  const y80 = baseY + conRise * 0.80;
  let t15 = times[iOnset];
  let t80 = times[iConEnd];
  for (let i = iOnset + 1; i <= iConEnd; i++) {
    if (yTight[i - 1] < y15 && yTight[i] >= y15) {
      const f = (y15 - yTight[i - 1]) / Math.max(1e-6, yTight[i] - yTight[i - 1]);
      t15 = times[i - 1] + f * (times[i] - times[i - 1]);
      break;
    }
  }
  for (let i = iOnset + 1; i <= iConEnd; i++) {
    if (yTight[i - 1] < y80 && yTight[i] >= y80) {
      const f = (y80 - yTight[i - 1]) / Math.max(1e-6, yTight[i] - yTight[i - 1]);
      t80 = times[i - 1] + f * (times[i] - times[i - 1]);
      break;
    }
  }
  const vCore = t80 > t15 + 0.04 ? (0.65 * conRise) / (t80 - t15) : peakV * 0.60;

  const noiseV = Math.min(peakV * 0.07, baseNoiseV);
  const stopVel = Math.max(peakV * 0.05, noiseV * 1.6, 0.006);

  const floorGateY = minTopY != null
    ? Math.min(minTopY, baseY + conRise * 0.72)
    : baseY + conRise * 0.68;

  let iTopReach = iConEnd;
  const topReachY = baseY + conRise * 0.985;
  for (let i = iOnset + 1; i <= iConEnd; i++) {
    if (yTight[i] >= topReachY) {
      iTopReach = i;
      break;
    }
  }

  // Optional 3D Pose joint-extension readiness check (standing hip & knee extension or press elbow lockout)
  const hasHipKneeAngles = Boolean(
    poseAngles?.times?.length === n
    && Array.isArray(poseAngles.hipDeg)
    && Array.isArray(poseAngles.kneeDeg)
  );
  let hipExcursion = 0;
  if (hasHipKneeAngles) {
    const h0 = poseAngles.hipDeg[iOnset];
    const h1 = poseAngles.hipDeg[iTopReach];
    if (h0 != null && h1 != null) hipExcursion = h1 - h0;
  }

  let lockIdx = iConEnd;
  for (let k = iOnset + 1; k <= iConEnd; k++) {
    if (yTight[k] < floorGateY) continue;
    const vSh = forwardVel(k, kShort);
    const vMd = forwardVel(k, kMed);
    const stepHere = k < n - 1 ? vStep[k] : 0;
    const fracRise = (yTight[k] - baseY) / conRise;

    const strictArrest = vSh <= stopVel && (vMd <= stopVel * 1.15 || stepHere <= 0);

    // Cue 1 (3D Pose Joint Extension Arrest): hips & knees have reached full upright extension (>= 166°)
    // after >= 35° of hip extension and >= 92% bar rise, and joint extension speed has arrested.
    let poseJointArrest = false;
    if (!strictArrest && hasHipKneeAngles && hipExcursion >= 35 && fracRise >= 0.92) {
      const hipNow = poseAngles.hipDeg[k];
      const kneeNow = poseAngles.kneeDeg[k];
      const kAhead = Math.min(iConEnd, k + kMed);
      const dtA = Math.max(0.05, times[kAhead] - times[k]);
      const hipRate = hipNow != null && poseAngles.hipDeg[kAhead] != null
        ? (poseAngles.hipDeg[kAhead] - hipNow) / dtA
        : 99;
      if (
        hipNow != null && kneeNow != null
        && hipNow >= 166 && kneeNow >= 164
        && hipRate <= 8
        && vSh <= Math.min(peakV * 0.13, vCore * 0.18)
      ) {
        poseJointArrest = true;
      }
    }

    // Cue 2 (Top-Plateau Micro-Tremor Arrest at >= 93.5% height): on maximal pulls (e.g. 210 kg deadlift),
    // standing tremor or asymmetric sleeve leveling can keep micro-drifting <= 6.5% over >= 0.34s after true lockout.
    let plateauTremorArrest = false;
    if (!strictArrest && !poseJointArrest && fracRise >= 0.935 && k < iTopReach) {
      const remRise = Math.max(0, yTight[iTopReach] - yTight[k]);
      const remTime = Math.max(1e-3, times[iTopReach] - times[k]);
      let maxRemV = 0;
      for (let m = k; m < iTopReach; m++) maxRemV = Math.max(maxRemV, forwardVel(m, kShort));
      if (
        remTime >= 0.34
        && vSh <= Math.min(peakV * 0.13, vCore * 0.18)
        && maxRemV <= Math.min(peakV * 0.16, vCore * 0.22)
        && (remRise / remTime) <= vCore * 0.13
      ) {
        plateauTremorArrest = true;
      }
    }

    // Cue 3 (Smooth post-extension lean-back check at >= 89% height): vertical drive has collapsed into a slow
    // backward torso lean without necessarily hitting v = 0 first. Measure to `iTopReach` (not `iConEnd`)
    // so a static standing hold at the top never looks like a long creep tail!
    let leanBackArrest = false;
    if (!strictArrest && !poseJointArrest && !plateauTremorArrest && fracRise >= 0.89 && k < iTopReach) {
      const remRise = Math.max(0, yTight[iTopReach] - yTight[k]);
      const remHoriz = Math.abs(xsTight[iTopReach] - xsTight[k]);
      const remTime = Math.max(1e-3, times[iTopReach] - times[k]);
      const elapsedPull = Math.max(0.12, times[k] - times[iOnset]);
      let maxRemV = 0;
      for (let m = k; m < iTopReach; m++) maxRemV = Math.max(maxRemV, forwardVel(m, kShort));

      // Cue A (2D): horizontal backward lean dominates remaining tiny vertical drift at low vertical speed.
      const horizLeanDominated = remHoriz >= Math.max(0.014, remRise * 0.95)
        && vSh <= Math.min(peakV * 0.18, vCore * 0.25)
        && maxRemV <= Math.min(peakV * 0.20, vCore * 0.28);

      // Cue B (1D): >= 90% of vertical pull is done, speed has collapsed < 12.5% peakV & < 17.5% vCore,
      // and the tiny <= 10% tail drags out >= 38% of the entire main pull duration without re-accelerating.
      const tailCreepCollapse = fracRise >= 0.90
        && vSh <= Math.min(peakV * 0.125, vCore * 0.175)
        && maxRemV <= Math.min(peakV * 0.145, vCore * 0.205)
        && (remRise / remTime) <= vCore * 0.16
        && remTime >= elapsedPull * 0.38;

      leanBackArrest = horizLeanDominated || tailCreepCollapse;
    }

    if (!strictArrest && !poseJointArrest && !plateauTremorArrest && !leanBackArrest) continue;

    const riseSoFar = Math.max(1e-4, yTight[k] - baseY);
    const nearFullExtension = fracRise >= 0.86;
    let resumedDrive = false;
    let holdStart = times[k];
    for (let m = k + 1; m <= iConEnd; m++) {
      const gain = yTight[m] - yTight[k];
      const horizShift = Math.abs(xsTight[m] - xsTight[k]);
      const vM = forwardVel(m, kShort);
      if (gain <= riseSoFar * 0.045 && Math.abs(vStep[m - 1]) <= Math.max(stopVel * 2.0, peakV * 0.12)) {
        if (times[m] - holdStart >= 0.45) break;
      } else {
        holdStart = times[m];
      }

      if (nearFullExtension) {
        // Once >= 86% of vertical rise is complete and speed arrested, an immediate <= 12.5% creep from
        // backward torso lean / lumbar hyperextension / subtle shrug / top tremor is NOT a resumed concentric
        // drive unless vertical speed strongly re-accelerates without horizontal lean dominating.
        const strongVerticalReaccel = vM > Math.max(peakV * 0.24, vCore * 0.34, stopVel * 3.0)
          && gain > conRise * 0.05
          && horizShift < Math.max(0.015, gain * 1.10);
        if (gain > conRise * 0.125 || strongVerticalReaccel) {
          resumedDrive = true;
          break;
        }
      } else if (gain > riseSoFar * 0.055 || (vM > Math.max(peakV * 0.15, stopVel * 2.5) && gain > riseSoFar * 0.025)) {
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
  const crossThr = Math.max(stopVel, Math.min(peakV * 0.12, vCore * 0.17));
  const useThr = forwardVel(lockIdx, kShort) <= stopVel ? stopVel : crossThr;
  const jHi = Math.min(n - 2, lockIdx);
  const jLo = Math.max(iOnset, lockIdx - 2);
  for (let j = jHi; j > jLo; j--) {
    const v0 = vStep[j - 1];
    const v1 = vStep[j];
    if (v0 > useThr && v1 <= useThr) {
      const target = v1 < -useThr ? 0 : Math.min(useThr, v0 * 0.35);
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

    // 4. Concentric onset: exact end of bottom turnaround / chest pause on un-smeared trace.
    const K = buildKinematicTrace(points);
    let bTightIdx = bIdx;
    const bLo = Math.max(prevBound, bIdx - 3), bHi = Math.min(nextBound, bIdx + 3);
    for (let j = bLo; j <= bHi; j++) if (K.yTight[j] < K.yTight[bTightIdx]) bTightIdx = j;
    const tightBottomY = K.yTight[bTightIdx];
    const onsetVelThresh = Math.max(peakUpVel * 0.06, K.baseNoiseV * 1.5, 0.007);
    let onsetIdx = bTightIdx;
    for (let j = bTightIdx; j <= Math.max(bTightIdx, peakUpIdx); j++) {
      if (K.yTight[j] - tightBottomY <= conSpan * 0.03 && K.forwardVel(j, K.kShort) <= onsetVelThresh) {
        onsetIdx = j;
      } else if (K.yTight[j] - tightBottomY > conSpan * 0.07) {
        break;
      }
    }
    let concentricOnset = times[onsetIdx];
    if (onsetIdx < K.vStep.length && onsetIdx > 0 && K.vStep[onsetIdx - 1] <= 0 && K.vStep[onsetIdx] > 0) {
      const v0 = K.vStep[onsetIdx - 1], v1 = K.vStep[onsetIdx];
      concentricOnset = K.tMid[onsetIdx - 1] + (K.tMid[onsetIdx] - K.tMid[onsetIdx - 1]) * (-v0 / Math.max(1e-9, v1 - v0));
    } else if (onsetIdx + 1 < n && K.yTight[onsetIdx + 1] > K.yTight[onsetIdx]) {
      const liftY = tightBottomY + conSpan * 0.015;
      if (K.yTight[onsetIdx] < liftY && K.yTight[onsetIdx + 1] >= liftY) {
        concentricOnset = interpolatedCrossingTime(times, K.yTight, onsetIdx, onsetIdx + 1, liftY);
      }
    }

    // 5. Lockout: bar-speed arrest at the top of the drive (immune to later J-hook racking or walk-in).
    const minRecoveryTop = bottomY + Math.min(eccSpan * 0.78, fullPostSpan * 0.78);
    const lockout = findConcentricLockout(points, concentricOnset, times[nextBound], { minTopY: minRecoveryTop });
    const postLockoutY = interpolatePoint(points, lockout)?.smoothY ?? postPeakY;

    // 6. Rep Start: settled top right before eccentric descent (immune to squat walkout & bench unrack!).
    const repStart = findEccentricRepStart(points, times[prevBound], concentricOnset, postLockoutY);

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

    // Floor-start lifts begin at the exact instant upward plate speed departs floor rest (no setup
    // dip, bar roll, or slack-pull lead-in) and end when upward bar speed arrests at lockout.
    const concentricOnset = findFloorStartOnset(points, times[prevBound], times[nextBound], null, times[peakIdx]);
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
  const w0 = Math.max(lowerLimit, markers.concentricOnset - 2.0);
  const w1 = Math.min(upperLimit, markers.lockout + 2.0);
  const onset = findFloorStartOnset(points, w0, w1, markers.concentricOnset, markers.lockout);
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
function extractPlateUnitsScale(cal) {
  if (!cal || cal.failed) return null;
  if (Number.isFinite(cal.plateUnitsPerNormY) && cal.plateUnitsPerNormY > 0) return cal.plateUnitsPerNormY;
  if (Number.isFinite(cal.metersPerNormY) && cal.metersPerNormY > 0) {
    return cal.metersPerNormY / (cal.plateDiameterMeters || 0.45);
  }
  return null;
}

/**
 * Extracts multi-frame concentric velocity cues across the ENTIRE upward lift trajectory rather than
 * relying solely on endpoint division `(y_lockout - y_onset) / (t_lockout - t_onset)`:
 *   1. Core 10% -> 85% ROM transit velocity (`mcvFromCore`, normalized by the exact 1.3431 bell-curve
 *      factor so clean reps match traditional MCV 1:1 while post-85% lean-back / soft top tails are ignored).
 *   2. Distance-weighted spatial mean velocity `(∫ v² dt / ∫ v dt) / 1.20` (`mcvFromSpace`, weighting
 *      every frame by distance covered `dy = v dt` so lingering near-zero-velocity frames carry ~0 weight).
 *   3. Smoothly fuses the interior cues whenever top-15% tail creep drags out anomalously (`tailTimeFrac > 0.30`
 *      and `vTop15 < 0.34 * vCoreRaw`, e.g. exaggerated deadlift lean-back or soft top balance check).
 */
export function analyzeConcentricCurve(points, bottomTime, lockoutTime) {
  const T = Math.max(0.05, lockoutTime - bottomTime);
  const startY = interpolatePoint(points, bottomTime)?.smoothY ?? 0;
  const endY = interpolatePoint(points, lockoutTime)?.smoothY ?? startY;
  const dispNorm = Math.max(0, endY - startY);
  if (!(dispNorm > 1e-4) || !points?.length) {
    return {
      dispNorm,
      rawVelNorm: 0,
      effectiveVelNorm: 0,
      speedMultiplier: 1,
      coreVelocityNorm: 0,
      spaceVelocityNorm: 0,
      tailCreepWeight: 0,
      t10: bottomTime,
      t85: lockoutTime,
    };
  }

  const steps = Math.max(32, Math.round(T * 60));
  const y10 = startY + dispNorm * 0.10;
  const y85 = startY + dispNorm * 0.85;
  let t10 = null;
  let t85 = null;
  let prevT = bottomTime;
  let prevY = startY;
  let sumV = 0;
  let sumV2 = 0;

  for (let i = 0; i <= steps; i++) {
    const t = bottomTime + (i / steps) * T;
    const pt = interpolatePoint(points, t);
    const y = pt?.smoothY ?? prevY;
    const v = Math.max(0, pt?.velocityNormY ?? 0);
    sumV += v;
    sumV2 += v * v;
    if (i > 0) {
      if (t10 == null && y >= y10) {
        const f = (y10 - prevY) / Math.max(1e-6, y - prevY);
        t10 = prevT + Math.max(0, Math.min(1, f)) * (t - prevT);
      }
      if (t85 == null && y >= y85) {
        const f = (y85 - prevY) / Math.max(1e-6, y - prevY);
        t85 = prevT + Math.max(0, Math.min(1, f)) * (t - prevT);
      }
    }
    prevT = t;
    prevY = y;
  }

  const resolvedT10 = t10 ?? (bottomTime + 0.18 * T);
  const resolvedT85 = Math.max(resolvedT10 + 0.03, t85 ?? (bottomTime + 0.78 * T));
  const rawVelNorm = dispNorm / T;

  const coreDur = Math.max(0.03, resolvedT85 - resolvedT10);
  const vCoreRaw = (0.75 * dispNorm) / coreDur;
  const mcvFromCore = vCoreRaw / 1.3431;

  const vSpaceRaw = sumV > 1e-6 ? sumV2 / sumV : rawVelNorm;
  const mcvFromSpace = vSpaceRaw / 1.20;

  const tailDur = Math.max(0, lockoutTime - resolvedT85);
  const tailTimeFrac = tailDur / T;
  const vTop15 = tailDur > 0.02 ? (0.15 * dispNorm) / tailDur : vCoreRaw;
  const tailRatio = vCoreRaw > 1e-6 ? vTop15 / vCoreRaw : 1;

  // On a normal bell-shaped rep, tailTimeFrac ≈ 0.246 and tailRatio ≈ 0.454 -> tailCreepWeight = 0.
  // On an exaggerated lean-back or soft top settle, tailTimeFrac > 0.30 and tailRatio < 0.34 -> rescues true lift speed!
  const wTime = Math.min(1, Math.max(0, (tailTimeFrac - 0.30) / 0.16));
  const wSlow = Math.min(1, Math.max(0, (0.34 - tailRatio) / 0.18));
  const tailCreepWeight = wTime * wSlow;

  const interiorEst = 0.55 * mcvFromCore + 0.45 * mcvFromSpace;
  const rescueGain = Math.max(0, Math.min(rawVelNorm * 0.65, interiorEst - rawVelNorm));
  const effectiveVelNorm = rawVelNorm + tailCreepWeight * rescueGain;
  const speedMultiplier = effectiveVelNorm / Math.max(1e-7, rawVelNorm);

  return {
    dispNorm,
    rawVelNorm,
    effectiveVelNorm,
    speedMultiplier,
    coreVelocityNorm: mcvFromCore,
    spaceVelocityNorm: mcvFromSpace,
    tailCreepWeight,
    t10: resolvedT10,
    t85: resolvedT85,
  };
}

function romVelocityScaleFactor(romMeters, typicalROM) {
  if (!(romMeters > 0.05) || !(typicalROM > 0.05)) return 1.0;
  // Dead-stop RFD + constant-acceleration kinematics (v ∝ (D / D_ref)^0.65): shorter-ROM stances/grips
  // (e.g. sumo deadlift ~0.40 m vs conventional ~0.55 m) naturally achieve ~16–22% lower raw m/s at identical RPE.
  return Math.pow(Math.max(0.58, Math.min(1.32, romMeters / typicalROM)), 0.65);
}

/**
 * Sensor-fuses 3D Pose Biomechanical Scale (`clip.pose.poseScale`, measured directly at the lifter /
 * barbell-center depth plane Z_lifter) with Projective Plate Calibration (`clip.plateCalibration`),
 * rejecting physically impossible single-sleeve perspective or inner-change-plate outliers.
 */
export function resolveClipMetricCalibration(clip, dispNorm, {
  plateUnitsOverride = null,
  plateDiameterMetersOverride = null,
  metersPerNormYOverride = null,
} = {}) {
  if (Number.isFinite(metersPerNormYOverride) && metersPerNormYOverride > 0) {
    const dM = plateDiameterMetersOverride || 0.45;
    return {
      metersPerNormY: metersPerNormYOverride,
      plateUnitsPerNormY: metersPerNormYOverride / dM,
      plateDiameterMeters: dM,
      calibrationMethod: 'pose3D',
    };
  }

  const cal = clip?.plateCalibration && !clip.plateCalibration.failed ? clip.plateCalibration : null;
  const pose = clip?.pose || null;
  const poseScale = pose?.poseScale?.metersPerNormY > 0 ? pose.poseScale : null;

  const rawPlateUnits = plateUnitsOverride ?? extractPlateUnitsScale(cal);
  let plateScaleM = null;
  let diamMeters = plateDiameterMetersOverride ?? cal?.plateDiameterMeters ?? 0.45;
  if (rawPlateUnits != null && rawPlateUnits > 0) {
    const dispP = dispNorm * rawPlateUnits;
    if (!plateDiameterMetersOverride && !cal?.plateDiameterMeters && dispP > 2.15) diamMeters = 0.35;
    plateScaleM = rawPlateUnits * diamMeters;
  }

  if (poseScale && dispNorm > 0.015) {
    const romPose = dispNorm * poseScale.metersPerNormY;
    // Joint-angle biomechanical ROM bounds prevent floor-rack half-steps (e.g. 21 cm deadlift) and
    // small inner change-plate rings (e.g. 60 cm wide-stance sumo deadlift) from corrupting m/s.
    let minRom = 0.16;
    let maxRom = 0.85;
    const ang = pose?.angles;
    if (ang?.times?.length && clip?.markers) {
      const i0 = firstIndexAtOrAfter(ang.times, clip.markers.concentricOnset);
      const i1 = lastIndexAtOrBefore(ang.times, clip.markers.lockout);
      const dHip = (ang.hipDeg?.[i1] ?? 0) - (ang.hipDeg?.[i0] ?? 0);
      const dKnee = (ang.kneeDeg?.[i1] ?? 0) - (ang.kneeDeg?.[i0] ?? 0);
      if (clip.motionPattern === 'concentricFirst' && (dHip >= 35 || dKnee >= 30)) {
        const isWideSumo = (pose.stanceWidthRatio ?? 1.2) >= 1.80;
        minRom = isWideSumo ? 0.28 : 0.34;
        maxRom = isWideSumo ? 0.52 : 0.66;
      } else if (clip.motionPattern === 'eccentricFirst' && dKnee >= 48 && dHip >= 38) {
        minRom = 0.34;
        maxRom = 0.78;
      }
    }

    if (plateScaleM != null && plateScaleM > 0) {
      const romPlate = dispNorm * plateScaleM;
      const inBounds = romPlate >= minRom && romPlate <= maxRom;
      const relDiff = Math.abs(romPlate - romPose) / Math.max(0.12, romPose);
      let fusedM;
      let method;
      if (cal?.dualSleeve && inBounds && relDiff <= 0.32) {
        const wPose = 0.38 * Math.min(1, poseScale.confidence || 0.7);
        fusedM = Math.exp(wPose * Math.log(poseScale.metersPerNormY) + (1 - wPose) * Math.log(plateScaleM));
        method = 'pose3D+dualSleeve3D';
      } else if (inBounds && relDiff <= 0.26) {
        const wPose = 0.52 * Math.min(1, (poseScale.confidence || 0.7) + 0.15);
        fusedM = Math.exp(wPose * Math.log(poseScale.metersPerNormY) + (1 - wPose) * Math.log(plateScaleM));
        method = 'pose3D+plate';
      } else {
        // Single-sleeve plate scale violated 3D body-plane geometry -> anchor to 3D Pose at Z_lifter!
        const clampedPlateM = Math.max(minRom, Math.min(maxRom, romPlate)) / dispNorm;
        fusedM = 0.85 * poseScale.metersPerNormY + 0.15 * clampedPlateM;
        method = 'pose3D';
      }
      return {
        metersPerNormY: fusedM,
        plateUnitsPerNormY: fusedM / diamMeters,
        plateDiameterMeters: diamMeters,
        calibrationMethod: method,
      };
    }

    if (poseScale.confidence >= 0.38) {
      return {
        metersPerNormY: poseScale.metersPerNormY,
        plateUnitsPerNormY: poseScale.metersPerNormY / 0.45,
        plateDiameterMeters: 0.45,
        calibrationMethod: 'pose3D',
      };
    }
  }

  if (plateScaleM != null && plateScaleM > 0) {
    return {
      metersPerNormY: plateScaleM,
      plateUnitsPerNormY: rawPlateUnits,
      plateDiameterMeters: diamMeters,
      calibrationMethod: cal?.dualSleeve ? 'dualSleeve3D' : (cal?.source || 'samePlate'),
    };
  }

  return null;
}

export function computeClipMetrics(clip, {
  plateDiameterMetersOverride = null,
  plateUnitsOverride = null,
  metersPerNormYOverride = null,
} = {}) {
  const anc = getRepAnchors(clip);
  const ecc = anc.eccDuration;
  const con = anc.conDuration;
  const total = anc.totalDuration;

  const curve = analyzeConcentricCurve(clip.points, anc.bottom, anc.lockout);
  const dispNorm = curve.dispNorm;

  const resolvedCal = resolveClipMetricCalibration(clip, dispNorm, {
    plateUnitsOverride,
    plateDiameterMetersOverride,
    metersPerNormYOverride,
  });

  const plateUnitsPerNormY = resolvedCal?.plateUnitsPerNormY ?? null;
  let mcv = null;
  let peak = null;
  let minSticky = null;
  let disp = null;
  let dispPlates = null;
  let meanVelocityPlates = null;
  let effectiveScaleMeters = null;

  if (resolvedCal && resolvedCal.metersPerNormY > 0) {
    const scale = resolvedCal.metersPerNormY;
    effectiveScaleMeters = scale;
    dispPlates = dispNorm * plateUnitsPerNormY;

    const steps = Math.max(20, Math.round(con * 50));
    const vels = [];
    const velPlatesArr = [];
    for (let i = 0; i <= steps; i++) {
      const pt = interpolatePoint(clip.points, anc.bottom + (i / steps) * con);
      if (pt) {
        vels.push(pt.velocityNormY * scale);
        velPlatesArr.push(pt.velocityNormY * plateUnitsPerNormY);
      }
    }
    disp = dispNorm * scale;
    const posV = vels.map((v) => Math.max(0, v));
    const posVP = velPlatesArr.map((v) => Math.max(0, v));
    const intMean = posV.length ? posV.reduce((s2, v) => s2 + v, 0) / posV.length : 0;
    const intMeanP = posVP.length ? posVP.reduce((s2, v) => s2 + v, 0) / posVP.length : 0;
    const rawMcv = disp > 0.04 ? disp / con : intMean;
    const rawVelPlates = dispPlates > 0.08 ? dispPlates / con : intMeanP;
    mcv = rawMcv * curve.speedMultiplier;
    meanVelocityPlates = rawVelPlates * curve.speedMultiplier;
    peak = posV.length ? Math.max(...posV) : mcv;
    const s0 = Math.floor(vels.length * 0.18);
    const s1 = Math.max(s0, Math.floor(vels.length * 0.82));
    if (s1 > s0) minSticky = Math.max(0, Math.min(...vels.slice(s0, s1 + 1)));
  }

  const profile = chooseRPEProfile(clip.motionPattern, disp);
  const romScale = romVelocityScaleFactor(disp, profile.typicalROM);
  const speedForRPE = mcv != null ? mcv / romScale : (profile.typicalROM / con) * curve.speedMultiplier;
  const estimatedRPE = clampRPE(10.0 - (speedForRPE - profile.mvt) / profile.perRPE);

  return {
    eccentricDuration: ecc,
    concentricDuration: con,
    coreConcentricDuration: Math.max(0.03, curve.t85 - curve.t10),
    tailCreepWeight: curve.tailCreepWeight,
    speedMultiplier: curve.speedMultiplier,
    totalDuration: total,
    displacementNorm: dispNorm,
    displacementPlates: dispPlates,
    meanVelocityPlates,
    plateUnitsPerNormY,
    metersPerNormY: effectiveScaleMeters,
    calibrationMethod: resolvedCal?.calibrationMethod || 'timing',
    meanConcentricVelocity: mcv,
    romNormalizedVelocity: speedForRPE,
    peakConcentricVelocity: peak,
    minStickingVelocity: minSticky,
    displacementMeters: disp,
    estimatedRPE,
    isMetricCalibrated: Boolean(effectiveScaleMeters),
    isTimingEstimate: !effectiveScaleMeters,
    profile,
  };
}

/**
 * Compares both reps using 3D Pose + Projective Bar-Center Sensor Fusion (with dual-sleeve 3D harmonic
 * plate scale and same-plate fallback when pose is unavailable):
 *  - Compensates for oblique camera yaw, camera pitch, and camera distance differences between A & B
 *    by anchoring metric scale at the barbell's 3D center depth plane Z_lifter.
 *  - Normalizes RPE and cross-stance effort (`effortSpeedRatio`) for actual measured bar travel
 *    (`(D / D_ref)^0.65`) so shorter-ROM variants (e.g. Sumo vs Conventional) are compared fairly.
 */
export function compareMetrics(clipA, clipB, anchorClipARPE = null, personalOffset = 0) {
  const sameCamera = Boolean(
    (clipA?.objectUrl && clipA.objectUrl === clipB?.objectUrl)
    || (clipA?.sameVideoKey && clipA.sameVideoKey === clipB?.sameVideoKey)
  );
  let uA = extractPlateUnitsScale(clipA?.plateCalibration);
  let uB = extractPlateUnitsScale(clipB?.plateCalibration);
  if (sameCamera) {
    if (uA && !uB) uB = uA;
    else if (uB && !uA) uA = uB;
  }

  const poseScaleA = clipA?.pose?.poseScale;
  const poseScaleB = clipB?.pose?.poseScale;
  const bothPose3D = Boolean(
    poseScaleA?.metersPerNormY > 0 && poseScaleB?.metersPerNormY > 0
    && (poseScaleA.confidence ?? 0) >= 0.40 && (poseScaleB.confidence ?? 0) >= 0.40
  );

  // Enforce a single shared physical plate diameter D across A & B when plate-calibrated without pose.
  let sharedPlateDiameterMeters = 0.45;
  if (uA && uB && !bothPose3D) {
    const preA = computeClipMetrics(clipA, { plateUnitsOverride: uA, plateDiameterMetersOverride: 0.45 });
    const preB = computeClipMetrics(clipB, { plateUnitsOverride: uB, plateDiameterMetersOverride: 0.45 });
    const avgPlates = 0.5 * ((preA.displacementPlates || 1) + (preB.displacementPlates || 1));
    if (avgPlates > 2.15) sharedPlateDiameterMeters = 0.35;
  }

  // When 3D Pose skeleton ruler (`bodyRulerNormY`) is present on both clips, couple their relative
  // camera-depth ratio directly through the lifter's foreshortening-corrected 3D bone lengths so
  // camera angle / zoom changes between Video A and Video B cancel cleanly!
  let mOverrideA = null;
  let mOverrideB = null;
  if (bothPose3D && poseScaleA.bodyRulerNormY > 0 && poseScaleB.bodyRulerNormY > 0) {
    const initA = computeClipMetrics(clipA, { plateUnitsOverride: uA });
    const initB = computeClipMetrics(clipB, { plateUnitsOverride: uB });
    if (initA.metersPerNormY > 0 && initB.metersPerNormY > 0) {
      // Shared lifter effective 1-meter body unit (geometric mean across A & B) enforces exact
      // relative depth consistency Z_B / Z_A = bodyRuler_A / bodyRuler_B while preserving metric m/s!
      const kBodyA = initA.metersPerNormY * poseScaleA.bodyRulerNormY;
      const kBodyB = initB.metersPerNormY * poseScaleB.bodyRulerNormY;
      const kShared = Math.sqrt(kBodyA * kBodyB);
      mOverrideA = 0.65 * (kShared / poseScaleA.bodyRulerNormY) + 0.35 * initA.metersPerNormY;
      mOverrideB = 0.65 * (kShared / poseScaleB.bodyRulerNormY) + 0.35 * initB.metersPerNormY;
    }
  }

  const mA = computeClipMetrics(clipA, {
    plateUnitsOverride: uA,
    plateDiameterMetersOverride: uA && uB ? sharedPlateDiameterMeters : null,
    metersPerNormYOverride: mOverrideA,
  });
  const mB = computeClipMetrics(clipB, {
    plateUnitsOverride: uB,
    plateDiameterMetersOverride: uA && uB ? sharedPlateDiameterMeters : null,
    metersPerNormYOverride: mOverrideB,
  });

  const sharedProfile = mA.profile.id === mB.profile.id
    ? mA.profile
    : chooseRPEProfile(clipA.motionPattern, mA.displacementMeters ?? mB.displacementMeters);
  const bothMetric = mA.isMetricCalibrated && mB.isMetricCalibrated;

  let relativeSpeedRatio;
  let relativeSpeedBasis;
  if (bothMetric && mA.meanConcentricVelocity > 1e-4 && mB.meanConcentricVelocity > 1e-4) {
    relativeSpeedRatio = mB.meanConcentricVelocity / mA.meanConcentricVelocity;
    if (bothPose3D) {
      relativeSpeedBasis = 'pose3D';
    } else if (clipA?.plateCalibration?.dualSleeve && clipB?.plateCalibration?.dualSleeve) {
      relativeSpeedBasis = 'samePlate';
    } else {
      relativeSpeedBasis = 'samePlate';
    }
  } else if (
    sameCamera
    && clipA?.hasReliableBarTrack
    && clipB?.hasReliableBarTrack
    && mA.displacementNorm > 0.02
    && mB.displacementNorm > 0.02
  ) {
    const vNormA = (mA.displacementNorm / mA.concentricDuration) * (mA.speedMultiplier || 1);
    const vNormB = (mB.displacementNorm / mB.concentricDuration) * (mB.speedMultiplier || 1);
    relativeSpeedRatio = vNormB / Math.max(1e-5, vNormA);
    relativeSpeedBasis = 'sameCamera';
  } else {
    const effRateA = (mA.speedMultiplier || 1) / Math.max(0.05, mA.concentricDuration);
    const effRateB = (mB.speedMultiplier || 1) / Math.max(0.05, mB.concentricDuration);
    relativeSpeedRatio = effRateB / Math.max(1e-5, effRateA);
    relativeSpeedBasis = 'duration';
  }
  const relativeSpeedChangePct = (relativeSpeedRatio - 1.0) * 100.0;

  let speedA;
  let speedB;
  let romDiffPct = 0;
  if (bothMetric) {
    const dA = mA.displacementMeters;
    const dB = mB.displacementMeters;
    romDiffPct = Math.max(dA, dB) > 0.05 ? (Math.abs(dB - dA) / Math.max(dA, dB)) * 100 : 0;
    speedA = mA.meanConcentricVelocity / romVelocityScaleFactor(dA, sharedProfile.typicalROM);
    speedB = mB.meanConcentricVelocity / romVelocityScaleFactor(dB, sharedProfile.typicalROM);
  } else if (relativeSpeedBasis === 'sameCamera') {
    const meanNorm = 0.5 * (mA.displacementNorm + mB.displacementNorm);
    const impliedScale = sharedProfile.typicalROM / Math.max(1e-4, meanNorm);
    const dA = mA.displacementNorm * impliedScale;
    const dB = mB.displacementNorm * impliedScale;
    romDiffPct = Math.max(dA, dB) > 0.05 ? (Math.abs(dB - dA) / Math.max(dA, dB)) * 100 : 0;
    speedA = ((dA / mA.concentricDuration) * (mA.speedMultiplier || 1)) / romVelocityScaleFactor(dA, sharedProfile.typicalROM);
    speedB = ((dB / mB.concentricDuration) * (mB.speedMultiplier || 1)) / romVelocityScaleFactor(dB, sharedProfile.typicalROM);
  } else {
    speedA = (sharedProfile.typicalROM / mA.concentricDuration) * (mA.speedMultiplier || 1);
    speedB = (sharedProfile.typicalROM / mB.concentricDuration) * (mB.speedMultiplier || 1);
  }

  const effortSpeedRatio = speedB / Math.max(1e-5, speedA);
  const effortSpeedChangePct = (effortSpeedRatio - 1.0) * 100.0;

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
  const durationSpeedChangePct = ((mA.concentricDuration / Math.max(0.05, mB.concentricDuration)) - 1.0) * 100.0;
  const meanVelocityDelta = bothMetric ? mB.meanConcentricVelocity - mA.meanConcentricVelocity : null;

  return {
    metricsA: mA,
    metricsB: mB,
    bothMetric,
    bothPose3D,
    sharedPlateDiameterMeters,
    relativeSpeedRatio,
    relativeSpeedChangePct,
    effortSpeedRatio,
    effortSpeedChangePct,
    romDiffPct,
    relativeSpeedBasis,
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
export async function analyzeVideoAuto(video, onProgress, { rotation: forcedRotation = null, captureVision = false } = {}) {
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

  // Optional 20-tile storyboard + 1 high-res plate frame + ~28 upright pose canvases captured in the SAME single pass (zero extra seeks!).
  const VISION_TILES = 20;
  const POSE_SAMPLES = 14;
  const visionIdxSet = new Map();
  const poseIdxSet = new Set();
  let hiResIdx = -1;
  let visionRaw = null;
  const rawPoseSnapshots = [];
  if (captureVision && typeof document !== 'undefined') {
    for (let k = 0; k < VISION_TILES; k++) {
      const idx = Math.min(frameCount - 1, Math.round((k / (VISION_TILES - 1)) * (frameCount - 1)));
      if (!visionIdxSet.has(idx)) visionIdxSet.set(idx, k);
    }
    for (let k = 0; k < POSE_SAMPLES; k++) {
      poseIdxSet.add(Math.min(frameCount - 1, Math.round((k / (POSE_SAMPLES - 1)) * (frameCount - 1))));
    }
    hiResIdx = Math.min(frameCount - 1, Math.round(frameCount * 0.55));
    visionRaw = { tiles: [], hiResCanvas: null, hiResTime: gridTimes[hiResIdx] || 0 };
  }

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

    if (visionRaw) {
      if (visionIdxSet.has(i)) {
        const vw = v.videoWidth || 720, vh = v.videoHeight || 1280;
        const s = Math.min(1, 320 / Math.max(vw, vh));
        const tc = document.createElement('canvas');
        tc.width = Math.max(32, Math.round(vw * s));
        tc.height = Math.max(32, Math.round(vh * s));
        tc.getContext('2d').drawImage(v, 0, 0, tc.width, tc.height);
        visionRaw.tiles.push({ index: i, time: gridTimes[i], canvas: tc });
      }
      if (poseIdxSet.has(i)) {
        const vw = v.videoWidth || 720, vh = v.videoHeight || 1280;
        const s = Math.min(1, 256 / Math.max(vw, vh));
        const pc = document.createElement('canvas');
        pc.width = Math.max(32, Math.round(vw * s));
        pc.height = Math.max(32, Math.round(vh * s));
        pc.getContext('2d').drawImage(v, 0, 0, pc.width, pc.height);
        rawPoseSnapshots.push({ time: gridTimes[i], canvas: pc });
      }
      if (i === hiResIdx) {
        const vw = v.videoWidth || 720, vh = v.videoHeight || 1280;
        const s = Math.min(1, 1024 / Math.max(vw, vh));
        const hc = document.createElement('canvas');
        hc.width = Math.max(64, Math.round(vw * s));
        hc.height = Math.max(64, Math.round(vh * s));
        hc.getContext('2d').drawImage(v, 0, 0, hc.width, hc.height);
        visionRaw.hiResCanvas = hc;
        visionRaw.hiResTime = gridTimes[i];
      }
    }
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
  const perceptualHash = computeVideoPerceptualHash(frames, w, h);

  let poseFrames = null;
  if (rawPoseSnapshots.length >= 5) {
    rawPoseSnapshots.sort((a, b) => a.time - b.time);
    poseFrames = rawPoseSnapshots.map((snap) => {
      if (!rotation) return snap;
      const [pw, ph] = orientedSize(snap.canvas.width, snap.canvas.height, rotation);
      const rc = document.createElement('canvas');
      rc.width = pw;
      rc.height = ph;
      drawVideoOriented(rc.getContext('2d'), snap.canvas, rotation, pw, ph);
      return { time: snap.time, canvas: rc };
    });
  }

  // Stage 1: Compute horizontal-edge moving-pixel vertical optical flow (ignores vertical rack posts & static torso!)
  const flowRaw = extractVerticalOpticalFlowTrack(frames, times, w, h);
  const flowPoints = enrichTrackPoints(flowRaw, sampleFPS);
  if (onProgress) onProgress(0.74);

  // Stage 2: Search for genuine 2D-corner rigid barbell/plate patches (including dual-sleeve 3D projective center)
  // whose vertical trajectory stays tightly locked (r >= 0.88, low residual) to global barbell optical flow!
  const rigidResult = findBestRigidBarbellTrack(frames, times, w, h, sampleFPS, flowPoints);
  if (onProgress) onProgress(0.92);

  let chosenPoints;
  let hasReliableBarTrack = false;
  let trackingSource = 'autoFlow';

  if (rigidResult && rigidResult.isReliableBarLock) {
    chosenPoints = rigidResult.points;
    hasReliableBarTrack = true;
    trackingSource = rigidResult.isDualSleeveCenter ? 'dualSleeve3DBar' : 'autoBar';
  } else {
    chosenPoints = flowPoints;
    hasReliableBarTrack = false;
    trackingSource = 'autoFlow';
  }

  // When we have a verified rigid barbell/plate lock, classify lift pattern and detect reps
  // directly on the barbell track — whole-frame optical flow contains pre-rep body setup (walking
  // in, bending down to grip a deadlift, walking out a squat) that a locked plate patch ignores!
  const useRigidForReps = Boolean(rigidResult && rigidResult.isReliableBarLock && rigidResult.meanZNCC >= 0.78);
  const repSignal = useRigidForReps ? chosenPoints : flowPoints;
  const motionPattern = classifyMotionPattern(repSignal);
  let reps = detectReps(repSignal, motionPattern, duration);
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

  if (visionRaw) visionRaw.tiles.sort((a, b) => a.time - b.time);

  return {
    rotation,
    orientation,
    perceptualHash,
    sampleFPS,
    frameCount,
    motionPattern,
    flowPoints,
    rigidDiagnostics: rigidResult ? {
      flowCorr: rigidResult.flowCorr, maxResidualRatio: rigidResult.maxResidualRatio, meanZNCC: rigidResult.meanZNCC,
      vertROM: rigidResult.vertROM, vertRatio: rigidResult.vertRatio, maxStepY: rigidResult.maxStepY, jitterRMS: rigidResult.jitterRMS,
      isDualSleeveCenter: Boolean(rigidResult.isDualSleeveCenter),
    } : null,
    points: chosenPoints,
    repSignalSource: repSignal === flowPoints ? 'flow' : 'rigid',
    repSignal,
    detectedReps: reps,
    selectedRepIndex: idx,
    markers: reps[idx].markers,
    trackingSource,
    hasReliableBarTrack,
    visionRaw,
    _poseFrames: poseFrames,
    _internal: captureVision ? { frames, times, w, h, sampleFPS, duration } : null,
  };
}

/**
 * Fuses on-device 3D BlazePose biomechanics (`pose`) into `analysis`:
 *   1. Projects off-center single-sleeve rigid tracks onto the barbell's 3D center depth plane Z_lifter
 *      (cancelling oblique camera yaw magnification while preserving sub-pixel ZNCC smoothness), or
 *      upgrades flow-only tracks to 3D grip-center tracking when confident.
 *   2. Refines lockout timestamps using 3D hip & knee joint extension angles so standing top holds
 *      stop right at anatomical lockout.
 */
export function applyPoseToAnalysis(analysis, pose) {
  if (!analysis || !pose) return analysis;
  let { points, hasReliableBarTrack, trackingSource, detectedReps, selectedRepIndex } = analysis;
  const sampleFPS = analysis.sampleFPS || 20;
  const duration = analysis._internal?.duration || Math.max(0.5, ...(points || []).map((p) => p.time));

  // 1. Project single-sleeve rigid track amplitude onto Z_lifter (lifter's hands at bar center),
  //    or upgrade optical-flow fallback to pose grip tracking when confident.
  if (pose.gripPoints?.length === points?.length && (pose.meanGripConf ?? 0) >= 0.60) {
    const gripYs = pose.gripPoints.map((p) => p.smoothY);
    const barYs = points.map((p) => p.smoothY);
    const fit = pearsonAndResidual(gripYs, barYs);

    if (hasReliableBarTrack && !analysis.rigidDiagnostics?.isDualSleeveCenter && fit.r >= 0.88) {
      const meanX = points.reduce((s, p) => s + (p.x ?? 0.5), 0) / points.length;
      const gripX = pose.gripPoints.reduce((s, p) => s + (p.x ?? 0.5), 0) / pose.gripPoints.length;
      // If tracked patch sits out on one lateral sleeve away from the lifter's midline, rescale its
      // vertical excursion to the barbell center plane Z_lifter while keeping ZNCC sub-pixel precision!
      if (Math.abs(meanX - gripX) >= 0.14) {
        const m = analysis.markers;
        const barDisp = Math.abs((interpolatePoint(points, m.lockout)?.smoothY ?? 0) - (interpolatePoint(points, m.concentricOnset)?.smoothY ?? 0));
        const gripDisp = Math.abs((interpolatePoint(pose.gripPoints, m.lockout)?.smoothY ?? 0) - (interpolatePoint(pose.gripPoints, m.concentricOnset)?.smoothY ?? 0));
        if (barDisp > 0.03 && gripDisp > 0.03) {
          const depthRatio = Math.max(0.72, Math.min(1.38, gripDisp / barDisp));
          const anchorY = interpolatePoint(points, m.concentricOnset)?.smoothY ?? barYs[0];
          const gripAnchorY = interpolatePoint(pose.gripPoints, m.concentricOnset)?.smoothY ?? gripYs[0];
          const projectedRaw = points.map((pt, i) => {
            const yProj = gripAnchorY + (pt.y - anchorY) * depthRatio;
            return {
              time: pt.time,
              x: pt.x, // preserve visual bar-path dot anchor on the tracked sleeve/bar
              y: yProj,
              smoothY: yProj,
              velocityNormY: 0,
              confidence: pt.confidence,
              centerX: pose.gripPoints[i].x,
            };
          });
          points = enrichTrackPoints(projectedRaw, sampleFPS);
          trackingSource = 'pose3D+rigidBar';
        }
      }
    } else if (!hasReliableBarTrack && (pose.meanGripConf ?? 0) >= 0.66 && fit.r >= 0.82) {
      points = pose.gripPoints;
      hasReliableBarTrack = true;
      trackingSource = 'pose3DGrip';
    }
  }

  // 2. Refine lockout on every rep with 3D hip & knee joint extension angles!
  if (pose.angles?.times?.length === points?.length && Array.isArray(detectedReps) && detectedReps.length > 0) {
    detectedReps = detectedReps.map((rep, ord) => {
      const nextOnset = ord + 1 < detectedReps.length ? detectedReps[ord + 1].markers.repStart - 0.08 : duration;
      const bound = Math.min(duration, Math.max(rep.markers.lockout + 0.25, nextOnset));
      const newLock = findConcentricLockout(points, rep.markers.concentricOnset, bound, {
        poseAngles: pose.angles,
      });
      const m = clampMarkers({
        repStart: rep.markers.repStart,
        concentricOnset: rep.markers.concentricOnset,
        lockout: Math.max(rep.markers.concentricOnset + 0.18, newLock),
      }, duration);
      return { ...rep, markers: m };
    });
  }

  const idx = Math.min(selectedRepIndex ?? 0, detectedReps.length - 1);
  return {
    ...analysis,
    pose,
    points,
    hasReliableBarTrack,
    trackingSource,
    detectedReps,
    selectedRepIndex: idx,
    markers: detectedReps[idx]?.markers || analysis.markers,
  };
}

/**
 * Fuses Cloud Multimodal Vision (semantic lift type, upright check, plate coordinates, and coarse
 * rep timestamps from the 20-tile storyboard) with the local sub-pixel plate/barbell kinematic
 * trace for ~15 ms sub-frame start/turnaround/lockout accuracy.
 */
export function applyCloudVisionToAnalysis(analysis, vision) {
  if (!analysis || !vision) return analysis;
  const internal = analysis._internal;
  let { rotation, orientation, perceptualHash, flowPoints, points, hasReliableBarTrack, trackingSource, motionPattern } = analysis;
  const duration = internal?.duration || Math.max(0.5, ...(analysis.points || []).map((pt) => pt.time));

  // 1. If Gemini saw the already-oriented storyboard still sideways/upside-down, rotate in-memory frames!
  if (vision.rotationToUpright && internal && !orientation?.forced) {
    const extra = vision.rotationToUpright;
    const rotated = internal.frames.map((fr) => rotateGray(fr, internal.w, internal.h, extra));
    internal.frames = rotated.map((r) => r.data);
    internal.w = rotated[0].w;
    internal.h = rotated[0].h;
    rotation = (rotation + extra) % 360;
    orientation = { ...orientation, rotation, sideways: rotation % 180 !== 0, confidence: 1, aiAdjusted: extra };
    perceptualHash = computeVideoPerceptualHash(internal.frames, internal.w, internal.h);
    const flowRaw = extractVerticalOpticalFlowTrack(internal.frames, internal.times, internal.w, internal.h);
    flowPoints = enrichTrackPoints(flowRaw, internal.sampleFPS);
    const rigid = findBestRigidBarbellTrack(internal.frames, internal.times, internal.w, internal.h, internal.sampleFPS, flowPoints);
    if (rigid && rigid.isReliableBarLock) {
      points = rigid.points;
      hasReliableBarTrack = true;
      trackingSource = 'autoBar';
    } else {
      points = flowPoints;
      hasReliableBarTrack = false;
      trackingSource = 'autoFlow';
    }
  }

  // 2. If Gemini localized the outer barbell plate center (x, y) and we weren't rotated after the storyboard,
  //    try tracking a patch seeded directly on that verified plate!
  if (!vision.rotationToUpright && vision.plateTarget && internal) {
    const seeded = trackSeededPlatePatch(
      internal.frames,
      internal.times,
      internal.w,
      internal.h,
      internal.sampleFPS,
      vision.plateTarget
    );
    if (seeded && (!hasReliableBarTrack || seeded.meanZNCC > (analysis.rigidDiagnostics?.meanZNCC ?? 0) + 0.03)) {
      points = seeded.points;
      hasReliableBarTrack = true;
      trackingSource = 'aiPlateBar';
    }
  }

  // 3. Semantic lift pattern override when confident.
  if (vision.motionPattern === 'concentricFirst' || vision.motionPattern === 'eccentricFirst') {
    if ((vision.repConfidence ?? 0) >= 0.55) motionPattern = vision.motionPattern;
  }

  // 4. Fuse Gemini's semantic rep windows with sub-frame local bar kinematics.
  let reps = analysis.detectedReps;
  const tileStep = duration / 19;
  const tol = Math.max(0.40, Math.min(0.85, tileStep * 2.0));

  if (Array.isArray(vision.reps) && vision.reps.length > 0 && (vision.repConfidence ?? 0) >= 0.55) {
    const validG = vision.reps
      .filter((r) => Number.isFinite(r.concentricOnset) && Number.isFinite(r.lockout) && r.lockout > r.concentricOnset + 0.15)
      .sort((a, b) => a.concentricOnset - b.concentricOnset);

    if (validG.length > 0) {
      reps = validG.map((g, ord) => {
        const prevEnd = ord > 0 ? validG[ord - 1].lockout + 0.08 : 0;
        const nextStart = ord + 1 < validG.length
          ? (motionPattern === 'concentricFirst' ? validG[ord + 1].concentricOnset : (validG[ord + 1].repStart ?? validG[ord + 1].concentricOnset)) - 0.08
          : duration;

        if (motionPattern === 'concentricFirst') {
          const w0 = Math.max(prevEnd, g.concentricOnset - tol);
          const w1 = Math.min(nextStart, g.lockout + tol * 1.25);
          const localRise = measuredRise(points, w0, w1);
          let onset = g.concentricOnset;
          let lockout = g.lockout;
          if (localRise >= 0.02) {
            onset = findFloorStartOnset(points, w0, w1, g.concentricOnset, g.lockout);
            // Keep within Gemini's semantic corridor so pre-rep setup outside [g - tol, g + tol] can NEVER win.
            onset = Math.max(g.concentricOnset - tol, Math.min(g.concentricOnset + tol, onset));
            lockout = findConcentricLockout(points, onset, w1);
            lockout = Math.max(onset + 0.20, Math.max(g.lockout - tol * 1.25, Math.min(w1, lockout)));
          }
          const m = clampMarkers({ repStart: onset, concentricOnset: onset, lockout }, duration);
          return { index: ord, title: `Rep ${ord + 1}`, prominence: Math.max(0.1, localRise), markers: m, source: 'ai+kinematics' };
        } else {
          const gStart = Number.isFinite(g.repStart) ? Math.min(g.repStart, g.concentricOnset - 0.12) : Math.max(prevEnd, g.concentricOnset - 1.4);
          const bLo = firstIndexAtOrAfter(points.map((pt) => pt.time), Math.max(prevEnd, g.concentricOnset - tol));
          const bHi = lastIndexAtOrBefore(points.map((pt) => pt.time), Math.min(nextStart, g.concentricOnset + tol));
          const K = buildKinematicTrace(points);
          let bIdx = bLo;
          for (let j = bLo; j <= bHi; j++) if (K.yTight[j] < K.yTight[bIdx]) bIdx = j;
          let lockout = findConcentricLockout(points, Math.max(K.times[bIdx], g.concentricOnset - tol * 0.5), Math.min(nextStart, g.lockout + tol * 1.25));
          lockout = Math.max(K.times[bIdx] + 0.18, lockout);
          const postLockY = interpolatePoint(points, lockout)?.smoothY ?? K.yTight[bIdx] + 0.15;
          // Refine bottom turnaround (end of chest/hole pause) inside corridor:
          let bottomOnset = K.times[bIdx];
          let peakUp = 0;
          const iLock = lastIndexAtOrBefore(K.times, lockout);
          for (let j = bIdx; j <= iLock; j++) peakUp = Math.max(peakUp, K.forwardVel(j, K.kShort), K.macroVs[j]);
          const conSpan = Math.max(0.02, postLockY - K.yTight[bIdx]);
          const upThr = Math.max(peakUp * 0.06, K.baseNoiseV * 1.5, 0.007);
          let onIdx = bIdx;
          for (let j = bIdx; j < iLock; j++) {
            if (K.yTight[j] - K.yTight[bIdx] <= conSpan * 0.035 && K.forwardVel(j, K.kShort) <= upThr) onIdx = j;
            else if (K.yTight[j] - K.yTight[bIdx] > conSpan * 0.07) break;
          }
          bottomOnset = Math.max(g.concentricOnset - tol, Math.min(g.concentricOnset + tol, K.times[onIdx]));
          const startLo = Math.max(prevEnd, gStart - tol);
          let repStart = findEccentricRepStart(points, startLo, bottomOnset, postLockY);
          repStart = Math.max(startLo, Math.min(gStart + tol, Math.min(repStart, bottomOnset - 0.12)));
          const m = clampMarkers({ repStart, concentricOnset: bottomOnset, lockout }, duration);
          return { index: ord, title: `Rep ${ord + 1}`, prominence: conSpan, markers: m, source: 'ai+kinematics' };
        }
      });
    }
  } else if (motionPattern !== analysis.motionPattern) {
    // Pattern changed by AI even without explicit rep timestamps -> re-detect with corrected pattern.
    reps = detectReps(points, motionPattern, duration);
    if (motionPattern === 'concentricFirst') reps = refineFloorStartReps(reps, points, duration);
  }

  if (internal) {
    reps = reps.map((r) => ({
      ...r,
      roi: computeMotionROI(internal.frames, internal.times, internal.w, internal.h, r.markers.repStart - 0.4, r.markers.lockout + 0.3),
    }));
  }
  const idx = primaryRepIndex(reps);
  return {
    ...analysis,
    rotation,
    orientation,
    perceptualHash,
    motionPattern,
    flowPoints,
    points,
    repSignal: points,
    repSignalSource: hasReliableBarTrack ? 'rigid' : 'flow',
    detectedReps: reps,
    selectedRepIndex: idx,
    markers: reps[idx].markers,
    trackingSource,
    hasReliableBarTrack,
    liftType: vision.liftType || null,
    visionApplied: true,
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
export function findBestRigidBarbellTrack(frames, times, w, h, sampleFPS, flowPoints) {
  const n = frames.length;
  if (n < 10) return null;

  const flowY = flowPoints.map((p) => p.smoothY);
  const flowV = flowPoints.map((p) => Math.abs(p.velocityNormY));

  // Identify the active high-motion core window (and tight primary-drive burst window) so pre-pull
  // setup bend-downs AND post-lockout torso lean-backs never disqualify a genuine rigid plate patch!
  const maxFlowV = Math.max(1e-4, ...flowV);
  const activeIndices = [];
  const burstIndices = [];
  for (let i = 0; i < n; i++) {
    if (flowV[i] >= maxFlowV * 0.20) activeIndices.push(i);
    if (flowV[i] >= maxFlowV * 0.34) burstIndices.push(i);
  }
  const core0 = activeIndices.length >= 4 ? Math.max(0, activeIndices[0] - 2) : 0;
  const core1 = activeIndices.length >= 4 ? Math.min(n - 1, activeIndices[activeIndices.length - 1] + 2) : n - 1;
  const burst0 = burstIndices.length >= 4 ? Math.max(0, burstIndices[0] - 1) : core0;
  const burst1 = burstIndices.length >= 4 ? Math.min(n - 1, burstIndices[burstIndices.length - 1] + 1) : core1;

  // Pick up to 3 active peak-motion seed frames across early, mid, and late clip thirds.
  const pickPeakIn = (a, b) => {
    let bestI = Math.floor((a + b) / 2), bestV = -1;
    for (let i = a; i <= b; i++) if (flowV[i] > bestV) { bestV = flowV[i]; bestI = i; }
    return bestI;
  };
  const s1 = pickPeakIn(Math.floor(n * 0.08), Math.floor(n * 0.40));
  const s2 = pickPeakIn(Math.floor(n * 0.35), Math.floor(n * 0.68));
  const s3 = pickPeakIn(Math.floor(n * 0.60), Math.min(n - 2, Math.floor(n * 0.92)));
  const seedFrameIndices = [...new Set([s1, s2, s3])];

  const r = 7; // 15x15 rigid patch (better plate/collar uniqueness!)
  const margin = r + 5;
  const searchR = Math.max(7, Math.round(h * 0.062));
  const maxStepGate = Math.max(0.088, 1.45 / Math.max(10, sampleFPS));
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
    // Ensure spatial coverage across Left (< 0.45w), Center, and Right (> 0.55w) sleeves so oblique
    // camera angles can lock BOTH sleeves and reconstruct the 3D projective barbell center!
    const pickZone = (pred, limit) => {
      let count = 0;
      for (const c of scored) {
        if (count >= limit) break;
        if (!pred(c.x / Math.max(1, w - 1))) continue;
        if (!candidates.some((p) => p.sIdx === sIdx && Math.hypot(p.x - c.x, p.y - c.y) < 11)) {
          candidates.push(c);
          count++;
        }
      }
    };
    pickZone((nx) => nx < 0.45, 4);
    pickZone((nx) => nx > 0.55, 4);
    pickZone(() => true, 4);
  }

  if (candidates.length === 0) return null;

  let best = null;
  const trackedList = [];

  const matchWithMomentum = (gray, tpl, cx, cy, vx, vy) => {
    let m = findBestZNCC(gray, w, h, tpl, r, cx, cy, searchR, 0.016);
    if (m.score < 0.82 && (Math.abs(vy) >= 2.5 || Math.abs(vx) >= 2.5)) {
      const predX = Math.max(r + 1, Math.min(w - 2 - r, cx + vx * 0.8));
      const predY = Math.max(r + 1, Math.min(h - 2 - r, cy + vy * 0.85));
      const mPred = findBestZNCC(gray, w, h, tpl, r, predX, predY, searchR, 0.014);
      if (mPred.score > m.score + 0.02) m = mPred;
    }
    return m;
  };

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
    let cx = seed.x, cy = seed.y, vx = 0, vy = 0;
    for (let i = sIdx + 1; i < n; i++) {
      const match = matchWithMomentum(frames[i], tpl, cx, cy, vx, vy);
      const stepY = Math.abs(match.y - cy) / Math.max(1, h - 1);
      if (match.score > 0.58) {
        if (stepY > maxStepY) maxStepY = stepY;
        vx = match.x - cx;
        vy = match.y - cy;
        cx = match.x;
        cy = match.y;
      } else {
        vx *= 0.4;
        vy *= 0.4;
      }
      xsRaw[i] = cx / (w - 1);
      ysRaw[i] = 1 - cy / (h - 1);
      confs[i] = Math.max(0, match.score);
    }

    cx = seed.x; cy = seed.y; vx = 0; vy = 0;
    for (let i = sIdx - 1; i >= 0; i--) {
      const match = matchWithMomentum(frames[i], tpl, cx, cy, vx, vy);
      const stepY = Math.abs(match.y - cy) / Math.max(1, h - 1);
      if (match.score > 0.58) {
        if (stepY > maxStepY) maxStepY = stepY;
        vx = match.x - cx;
        vy = match.y - cy;
        cx = match.x;
        cy = match.y;
      } else {
        vx *= 0.4;
        vy *= 0.4;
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
    const meanX = xs.reduce((a, b) => a + b, 0) / n;
    const vertROM = Math.max(...ys) - Math.min(...ys);
    const horizROM = Math.max(...xs) - Math.min(...xs);
    const vertRatio = vertROM / Math.max(0.018, horizROM);
    const fullFit = pearsonAndResidual(ys, flowY);
    const coreFit = core1 - core0 >= 8
      ? pearsonAndResidual(ys.slice(core0, core1 + 1), flowY.slice(core0, core1 + 1))
      : fullFit;
    const burstFit = meanZNCC >= 0.80 && burst1 - burst0 >= 6
      ? pearsonAndResidual(ys.slice(burst0, burst1 + 1), flowY.slice(burst0, burst1 + 1))
      : coreFit;
    const flowCorr = Math.max(fullFit.r, coreFit.r, burstFit.r);
    const maxResidualRatio = Math.min(fullFit.maxResidualRatio, coreFit.maxResidualRatio, burstFit.maxResidualRatio);

    let jitterSq = 0;
    for (let i = 0; i < enriched.length; i++) {
      const d = enriched[i].y - enriched[i].smoothY;
      jitterSq += d * d;
    }
    const jitterRMS = Math.sqrt(jitterSq / enriched.length);
    const minVertRatio = meanZNCC >= 0.79 && flowCorr >= 0.90 ? 0.85 : 1.25;

    const isReliableBarLock =
      meanZNCC >= 0.76 &&
      vertROM >= 0.050 &&
      vertROM <= 0.65 &&
      vertRatio >= minVertRatio &&
      maxStepY <= maxStepGate &&
      jitterRMS <= 0.018 &&
      flowCorr >= 0.88 &&
      maxResidualRatio <= 0.28;

    const quality = (isReliableBarLock ? 5.0 : 1.0) * Math.max(0, flowCorr) * (1 - Math.min(0.8, maxResidualRatio)) * meanZNCC * Math.min(0.24, vertROM);
    const entry = {
      points: enriched,
      ysClean,
      meanX,
      meanZNCC,
      vertROM,
      vertRatio,
      flowCorr,
      maxResidualRatio,
      maxStepY,
      jitterRMS,
      isReliableBarLock,
      isDualSleeveCenter: false,
      quality,
    };
    trackedList.push(entry);
    if (!best || quality > best.quality) best = entry;
  }

  if (best && best.isReliableBarLock) {
    // 1. Dual-Sleeve 3D Projective Barbell Center Reconstruction:
    //    If both Left (meanX < 0.45) and Right (meanX > 0.55) ends of the rigid barbell locked in phase
    //    (r >= 0.91, separation >= 0.22), depth Z_s ∝ 1 / Δy_s, so weighting y_L and y_R by
    //    w_L = Δy_R / (Δy_L + Δy_R) and w_R = Δy_L / (Δy_L + Δy_R) yields the EXACT 3D barbell center
    //    trajectory at Z_0 = 0.5*(Z_L + Z_R) while cancelling asymmetric sleeve tilt!
    const reliable = trackedList.filter((e) => e.isReliableBarLock);
    const bestLeft = reliable
      .filter((e) => e.meanX <= 0.45)
      .sort((a, b) => b.quality - a.quality)[0] || null;
    const bestRight = reliable
      .filter((e) => e.meanX >= 0.55)
      .sort((a, b) => b.quality - a.quality)[0] || null;

    if (
      bestLeft && bestRight
      && (bestRight.meanX - bestLeft.meanX) >= 0.22
      && pearsonAndResidual(bestLeft.ysClean.slice(core0, core1 + 1), bestRight.ysClean.slice(core0, core1 + 1)).r >= 0.91
    ) {
      const spanL = Math.max(1e-3, bestLeft.vertROM);
      const spanR = Math.max(1e-3, bestRight.vertROM);
      const ratioLR = Math.max(spanL, spanR) / Math.min(spanL, spanR);
      if (ratioLR <= 2.35) {
        const wL = spanR / (spanL + spanR);
        const wR = spanL / (spanL + spanR);
        const centerRaw = times.map((t, i) => {
          const y = wL * bestLeft.ysClean[i] + wR * bestRight.ysClean[i];
          const x = best.points[i].x; // keep crisp visual bar-path dot on highest-ZNCC sleeve/hub
          const conf = 0.5 * (bestLeft.points[i].confidence + bestRight.points[i].confidence);
          return { time: t, x, y, smoothY: y, velocityNormY: 0, confidence: conf };
        });
        best.points = enrichTrackPoints(centerRaw, sampleFPS);
        best.vertROM = (2 * spanL * spanR) / (spanL + spanR);
        best.isDualSleeveCenter = true;
        return best;
      }
    }

    // 2. Single-zone multi-patch consensus: suppress sub-pixel noise across co-located patches
    const peers = reliable.filter((e) => e !== best && Math.abs(e.meanX - best.meanX) < 0.20 && pearsonAndResidual(e.ysClean, best.ysClean).r >= 0.97);
    if (peers.length >= 1) {
      const group = [best, ...peers.slice(0, 4)];
      const baseMin = Math.min(...best.ysClean);
      const baseSpan = Math.max(1e-4, Math.max(...best.ysClean) - baseMin);
      const fusedRaw = times.map((t, i) => {
        let sumY = 0, sumW = 0;
        for (const g of group) {
          const gMin = Math.min(...g.ysClean);
          const gSpan = Math.max(1e-4, Math.max(...g.ysClean) - gMin);
          const mappedY = baseMin + ((g.ysClean[i] - gMin) / gSpan) * baseSpan;
          const wt = g.meanZNCC * (g === best ? 1.5 : 1.0);
          sumY += mappedY * wt;
          sumW += wt;
        }
        const y = sumY / Math.max(1e-6, sumW);
        return { time: t, x: best.points[i].x, y, smoothY: y, velocityNormY: 0, confidence: best.points[i].confidence };
      });
      best.points = enrichTrackPoints(fusedRaw, sampleFPS);
    }
  }

  return best;
}

/**
 * Tracks a rigid plate/barbell patch seeded directly at Cloud Vision's `(x, y, frameTime)` plate coordinates.
 */
function trackSeededPlatePatch(frames, times, w, h, sampleFPS, plateTarget) {
  const n = frames.length;
  if (n < 8 || !plateTarget || !Number.isFinite(plateTarget.x) || !Number.isFinite(plateTarget.y)) return null;
  const r = 7;
  const margin = r + 3;
  const sIdx = lastIndexAtOrBefore(times, plateTarget.frameTime ?? times[Math.floor(n / 2)]);
  const cx0 = Math.max(margin, Math.min(w - 1 - margin, Math.round(plateTarget.x * (w - 1))));
  const cy0 = Math.max(margin, Math.min(h - 1 - margin, Math.round(plateTarget.y * (h - 1))));

  // Snap within a small ±7 % radius of Gemini's point to the strongest 2D plate-hub/rim corner.
  const radX = Math.max(4, Math.round(w * 0.07));
  const radY = Math.max(4, Math.round(h * 0.07));
  let bestCorner = -1, seedX = cx0, seedY = cy0;
  for (let y = Math.max(margin, cy0 - radY); y <= Math.min(h - 1 - margin, cy0 + radY); y += 2) {
    for (let x = Math.max(margin, cx0 - radX); x <= Math.min(w - 1 - margin, cx0 + radX); x += 2) {
      const c = shiTomasiCornerScore(frames[sIdx], w, h, x, y, 4) * (1 - 0.25 * Math.hypot(x - cx0, y - cy0) / Math.max(1, radX + radY));
      if (c > bestCorner) { bestCorner = c; seedX = x; seedY = y; }
    }
  }
  const tpl = extractTemplate(frames[sIdx], w, h, seedX, seedY, r);
  if (tpl.norm < 40) return null;

  const searchR = Math.max(7, Math.round(h * 0.065));
  const maxStepGate = Math.max(0.095, 1.50 / Math.max(10, sampleFPS));
  const xsRaw = new Array(n), ysRaw = new Array(n), confs = new Array(n);
  xsRaw[sIdx] = seedX / (w - 1); ysRaw[sIdx] = 1 - seedY / (h - 1); confs[sIdx] = 1;
  let cx = seedX, cy = seedY, vx = 0, vy = 0, maxStepY = 0;
  for (let i = sIdx + 1; i < n; i++) {
    let m = findBestZNCC(frames[i], w, h, tpl, r, cx, cy, searchR, 0.015);
    if (m.score < 0.80 && Math.abs(vy) >= 2.5) {
      const mP = findBestZNCC(frames[i], w, h, tpl, r, Math.max(r + 1, Math.min(w - 2 - r, cx + vx * 0.8)), Math.max(r + 1, Math.min(h - 2 - r, cy + vy * 0.85)), searchR, 0.014);
      if (mP.score > m.score + 0.02) m = mP;
    }
    if (m.score > 0.55) { maxStepY = Math.max(maxStepY, Math.abs(m.y - cy) / Math.max(1, h - 1)); vx = m.x - cx; vy = m.y - cy; cx = m.x; cy = m.y; }
    else { vx *= 0.4; vy *= 0.4; }
    xsRaw[i] = cx / (w - 1); ysRaw[i] = 1 - cy / (h - 1); confs[i] = Math.max(0, m.score);
  }
  cx = seedX; cy = seedY; vx = 0; vy = 0;
  for (let i = sIdx - 1; i >= 0; i--) {
    let m = findBestZNCC(frames[i], w, h, tpl, r, cx, cy, searchR, 0.015);
    if (m.score < 0.80 && Math.abs(vy) >= 2.5) {
      const mP = findBestZNCC(frames[i], w, h, tpl, r, Math.max(r + 1, Math.min(w - 2 - r, cx + vx * 0.8)), Math.max(r + 1, Math.min(h - 2 - r, cy + vy * 0.85)), searchR, 0.014);
      if (mP.score > m.score + 0.02) m = mP;
    }
    if (m.score > 0.55) { maxStepY = Math.max(maxStepY, Math.abs(m.y - cy) / Math.max(1, h - 1)); vx = m.x - cx; vy = m.y - cy; cx = m.x; cy = m.y; }
    else { vx *= 0.4; vy *= 0.4; }
    xsRaw[i] = cx / (w - 1); ysRaw[i] = 1 - cy / (h - 1); confs[i] = Math.max(0, m.score);
  }
  const meanZNCC = confs.reduce((a, b) => a + b, 0) / n;
  const xsClean = median3Filter(xsRaw), ysClean = median3Filter(ysRaw);
  const vertROM = Math.max(...ysClean) - Math.min(...ysClean);
  if (meanZNCC < 0.72 || vertROM < 0.035 || maxStepY > maxStepGate) return null;
  const points = enrichTrackPoints(
    times.map((t, i) => ({ time: t, x: xsClean[i], y: ysClean[i], smoothY: ysClean[i], velocityNormY: 0, confidence: confs[i] })),
    sampleFPS
  );
  return { points, meanZNCC, vertROM };
}

/**
 * Gradient-weighted joint 2D (dx, dy) shift of moving horizontal-dominant edges (barbell shaft &
 * plate rims). Searching (dx, dy) jointly eliminates the 1D tilted-barbell aperture illusion where
 * leaning horizontally backward at lockout on an obliquely filmed bar appears as fake upward motion!
 */
function frameBarVerticalShift2D(prev, cur, w, h, maxShiftY, maxShiftX) {
  const ptsX = [];
  const ptsY = [];
  const ptsW = [];
  const marginY = maxShiftY + 2;
  const marginX = maxShiftX + 2;
  for (let y = marginY; y < h - marginY; y += 2) {
    const row = y * w;
    for (let x = marginX; x < w - marginX; x += 2) {
      const k = row + x;
      if (Math.abs(cur[k] - prev[k]) <= 11) continue;
      const gy = Math.abs(prev[k + w] - prev[k - w]) + Math.abs(cur[k + w] - cur[k - w]);
      if (gy < 22) continue;
      ptsX.push(x);
      ptsY.push(y);
      ptsW.push(Math.min(4, gy / 24));
    }
  }
  const rawActive = ptsX.length;
  if (rawActive < 18) return null;

  let selX = ptsX;
  let selY = ptsY;
  let selW = ptsW;
  if (rawActive > 420) {
    const step = Math.ceil(rawActive / 420);
    selX = []; selY = []; selW = [];
    for (let i = 0; i < rawActive; i += step) {
      selX.push(ptsX[i]);
      selY.push(ptsY[i]);
      selW.push(ptsW[i]);
    }
  }
  const m = selX.length;

  const cost = (dx, dy) => {
    let err = 0;
    const off = dy * w + dx;
    for (let i = 0; i < m; i++) {
      const k = selY[i] * w + selX[i];
      err += selW[i] * Math.abs(cur[k + off] - prev[k]);
    }
    return err * (1 + 6e-4 * (dx * dx + dy * dy));
  };

  const e0 = cost(0, 0);
  let bestDx = 0;
  let bestDy = 0;
  let bestE = e0;

  for (let dy = -maxShiftY; dy <= maxShiftY; dy += 2) {
    for (let dx = -maxShiftX; dx <= maxShiftX; dx += 2) {
      const e = cost(dx, dy);
      if (e < bestE) { bestE = e; bestDx = dx; bestDy = dy; }
    }
  }
  const cx = bestDx;
  const cy = bestDy;
  for (let dy = Math.max(-maxShiftY, cy - 1); dy <= Math.min(maxShiftY, cy + 1); dy++) {
    for (let dx = Math.max(-maxShiftX, cx - 1); dx <= Math.min(maxShiftX, cx + 1); dx++) {
      const e = cost(dx, dy);
      if (e < bestE) { bestE = e; bestDx = dx; bestDy = dy; }
    }
  }

  const drop = e0 - bestE;
  if (drop <= e0 * 0.08) return { shift: 0, dx: 0, active: rawActive };

  // Aperture-illusion suppression: if pure horizontal translation (bestDx, 0) already explains almost
  // the entire error reduction, vertical displacement is 0 (horizontal lean-back on a tilted bar!).
  const eNoY = bestDy === 0 ? bestE : cost(bestDx, 0);
  const eNoX = bestDx === 0 ? bestE : cost(0, bestDy);
  const finalDx = (eNoX - bestE) < drop * 0.07 ? 0 : bestDx;
  if ((eNoY - bestE) < drop * 0.07) {
    return { shift: 0, dx: finalDx, active: rawActive };
  }

  let refinedDy = bestDy;
  if (bestDy > -maxShiftY && bestDy < maxShiftY) {
    const eL = cost(bestDx, bestDy - 1);
    const eC = bestE;
    const eR = cost(bestDx, bestDy + 1);
    const denom = 2 * (eL - 2 * eC + eR);
    if (denom > 1e-6) refinedDy = bestDy + Math.max(-0.5, Math.min(0.5, (eL - eR) / denom));
  }
  return { shift: refinedDy, dx: finalDx, active: rawActive };
}

/**
 * Extracts vertical bar/plate elevation via gradient-weighted 2D moving horizontal-edge shift
 * correlation between consecutive frames.
 * - Static torso / bench / walls have zero temporal diff -> ignored.
 * - Vertical rack posts have zero vertical gradient (|dy| ≈ 0) -> ignored!
 * - Horizontal lean-back on an angled bar shaft resolves cleanly into `dx` without fake `dy`!
 */
export function extractVerticalOpticalFlowTrack(frames, times, w, h) {
  const n = frames.length;
  const maxShiftY = Math.max(6, Math.round(h * 0.08));
  const maxShiftX = Math.max(4, Math.round(w * 0.055));
  const yIntegrated = new Float64Array(n);
  const xIntegrated = new Float64Array(n);
  yIntegrated[0] = 0;
  xIntegrated[0] = 0;

  const shifts = new Array(n).fill(null);
  const actives = [];
  for (let f = 1; f < n; f++) {
    const res = frameBarVerticalShift2D(frames[f - 1], frames[f], w, h, maxShiftY, maxShiftX);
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
      xIntegrated[f] = xIntegrated[f - 1];
      continue;
    }
    const wAct = Math.min(1, Math.max(0, (res.active - refActive * 0.35) / Math.max(1, refActive * 0.65)));
    const dyNorm = (-res.shift / Math.max(1, h)) * wAct;
    const dxNorm = ((res.dx || 0) / Math.max(1, w)) * wAct;
    yIntegrated[f] = yIntegrated[f - 1] + dyNorm;
    xIntegrated[f] = xIntegrated[f - 1] + dxNorm;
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
    const xVal = Math.max(0.05, Math.min(0.95, 0.5 + xIntegrated[i] * scale));
    return {
      time: t,
      x: xVal,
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
  const sobelAt = (plane, k) => {
    const gx = (plane[k - w + 1] + 2 * plane[k + 1] + plane[k + w + 1]) - (plane[k - w - 1] + 2 * plane[k - 1] + plane[k + w - 1]);
    const gy = (plane[k + w - 1] + 2 * plane[k + w] + plane[k + w + 1]) - (plane[k - w - 1] + 2 * plane[k - w] + plane[k - w + 1]);
    return [gx, gy, Math.hypot(gx, gy) / 4];
  };
  for (let y = 2; y < h - 2; y++) {
    for (let x = 2; x < w - 2; x++) {
      const k = y * w + x;
      let ch = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const row = k + dy * w;
        ch += diff[row - 1] + diff[row] + diff[row + 1];
      }
      ch /= 9;
      if (ch < 11) continue;
      // Multi-channel RGB + Luma Sobel: dark red 25 kg or blue 20 kg plates against iso-luminant dark
      // gym walls/floors vanish in grayscale luma but produce strong R/G/B channel edges!
      let [gx, gy, m] = sobelAt(F.gray, k);
      if (F.r && F.g && F.b) {
        const [rx, ry, rm] = sobelAt(F.r, k);
        const [ggx, ggy, gm] = sobelAt(F.g, k);
        const [bx, by, bm] = sobelAt(F.b, k);
        if (rm * 0.86 > m) { gx = rx * 0.86; gy = ry * 0.86; m = rm * 0.86; }
        if (gm * 0.86 > m) { gx = ggx * 0.86; gy = ggy * 0.86; m = gm * 0.86; }
        if (bm * 0.86 > m) { gx = bx * 0.86; gy = by * 0.86; m = bm * 0.86; }
      }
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
 * Finds the best outer plate ellipse in a moving-edge map (optionally restricted to `opts.xBand`).
 * Supports steep oblique camera yaw (`a / b` down to `0.24`, i.e. ~76° off face-on) and performs
 * spatial+radius non-maximum suppression BEFORE top-pool refinement so smaller outer change plates
 * (e.g. 305 mm green 10 kg disc in front of 450 mm red 25 kg plates) never crowd out the true 450 mm rim.
 */
export function findPlateEllipse(E, opts = {}) {
  const { w, h, mag, gx, gy } = E;
  const bMin = Math.max(8, Math.round((opts.minNormDiam ?? 0.05) * h * 0.5));
  const bMax = Math.round((opts.maxNormDiam ?? 0.30) * h * 0.5);
  const yBand = opts.yBand || [0, h - 1];
  const xLo = Math.max(2, Math.round(opts.xBand ? opts.xBand[0] : 2));
  const xHi = Math.min(w - 3, Math.round(opts.xBand ? opts.xBand[1] : w - 3));
  const kValues = [0.24, 0.34, 0.44, 0.54, 0.65, 0.76, 0.88, 1.0];

  // Column-wise horizontal moving edges (|gy| dominant)
  const colEdges = Array.from({ length: w }, () => []);
  for (let y = 2; y < h - 2; y++) {
    for (let x = xLo; x <= xHi; x++) {
      const k = y * w + x;
      if (mag[k] <= 0) continue;
      if (Math.abs(gy[k]) < Math.abs(gx[k]) * 1.55) continue;
      colEdges[x].push(y);
    }
  }

  const seeds = [];
  for (let x = xLo; x <= xHi; x += 1) {
    const ys = colEdges[x];
    if (ys.length < 2) continue;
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

  const stride = Math.max(1, Math.ceil(seeds.length / 8000));
  const rawScored = [];
  for (let s = 0; s < seeds.length; s += stride) {
    const sd = seeds[s];
    let bestForSeed = null;
    for (const kk of kValues) {
      const a = Math.max(4, sd.b * kk);
      const sc = scoreEllipse(E, sd.cx, sd.cy, a, sd.b);
      if (!sc || sc.topCov < 0.30 || sc.botCov < 0.30) continue;
      if (!bestForSeed || sc.coverage > bestForSeed.coverage) {
        bestForSeed = { cx: sd.cx, cy: sd.cy, a, b: sd.b, ...sc };
      }
    }
    if (bestForSeed) rawScored.push(bestForSeed);
  }
  if (rawScored.length === 0) return null;
  rawScored.sort((p, q) => q.coverage - p.coverage);

  // Spatial + radius NMS so distinct concentric radii (e.g. 305 mm inner change plate vs 450 mm outer
  // bumper rim) AND both left/right sleeves all survive into local refinement!
  const scored = [];
  for (const c of rawScored) {
    if (scored.length >= 22) break;
    const dup = scored.some((s) => Math.hypot(s.cx - c.cx, s.cy - c.cy) < 8 && Math.abs(s.b - c.b) < Math.max(3.5, 0.08 * s.b));
    if (!dup) scored.push(c);
  }

  // Local refinement of the diverse top candidates
  const refined = [];
  for (const c of scored) {
    let cur = c;
    for (let iter = 0; iter < 3; iter++) {
      let improved = false;
      for (const dcx of [-1, 0, 1]) {
        for (const dcy of [-1, 0, 1]) {
          for (const db of [-1, 0, 1]) {
            for (const dk of [-0.04, 0, 0.04]) {
              const b = cur.b + db;
              const k = Math.max(0.20, Math.min(1.08, cur.a / cur.b + dk));
              if (b < bMin || b > bMax) continue;
              const sc = scoreEllipse(E, cur.cx + dcx, cur.cy + dcy, Math.max(4, k * b), b);
              if (sc && sc.coverage > cur.coverage + 1e-6 && sc.topCov >= 0.3 && sc.botCov >= 0.3) {
                cur = { cx: cur.cx + dcx, cy: cur.cy + dcy, a: Math.max(4, k * b), b, ...sc };
                improved = true;
              }
            }
          }
        }
      }
      if (!improved) break;
    }
    const sizeBonus = Math.min(1.25, cur.b / Math.max(1, 0.15 * h));
    const rank = cur.coverage * (1 + 0.15 * sizeBonus);
    refined.push({ ...cur, rank });
  }

  // Concentric inner-hub & smaller outer-change-plate suppression: if a smaller ring (hub, color band,
  // or 10 kg / 15 kg small diameter change plate) sits inside a valid larger 450 mm outer plate rim at
  // the same sleeve hub, always prefer the true outer 450 mm rim!
  const outerFiltered = refined.filter((inner) => !refined.some((outer) =>
    outer !== inner
    && outer.b >= inner.b * 1.18
    && outer.b <= inner.b * 2.40
    && Math.hypot(outer.cx - inner.cx, outer.cy - inner.cy) <= outer.b * 0.38
    && outer.coverage >= Math.max(0.46, inner.coverage - 0.18)
  ));
  const pool = outerFiltered.length ? outerFiltered : refined;
  pool.sort((a, b) => b.rank - a.rank);
  return pool[0] || null;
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
 * Validates and measures vertical travel of a single reference sleeve ellipse `eRef` across probe frames.
 * Enforces strict co-located displacement consistency (`ratio ∈ [0.76, 1.26]`) when `eRef` lies on the
 * same sleeve as a localized rigid bar track, preventing floor-rack false matches (the `ratio = 0.5` bug).
 */
async function measureSingleSleeveEllipse(eRef, pass, tRef, con, bottomTime, trackPoints, getFrameAtFrac, Fref, w, h, hasReliableBarTrack) {
  const ptRef = interpolatePoint(trackPoints, tRef);
  const trackRefY = ptRef.smoothY;
  const trackRefX = ptRef.x ?? 0.5;
  const isCoLocatedWithTrack = Boolean(hasReliableBarTrack && Math.abs(eRef.cx / Math.max(1, w - 1) - trackRefX) <= 0.17);

  const measurements = [];
  let debugOpp = null;
  const probeFracs = pass.refFrac === 1.0 ? [0, 0.2, 0.4, 0.6] : [1.0, 0.8, 0.6, 0.4];

  for (const frac of probeFracs) {
    const tf = bottomTime + frac * con;
    const dTrackSigned = trackRefY - interpolatePoint(trackPoints, tf).smoothY; // >0 when tf is below tRef
    const dTrackAbs = Math.abs(dTrackSigned);
    if (!(dTrackAbs > 0.008)) continue;
    const F = await getFrameAtFrac(frac);
    const dPy = dTrackSigned * h;
    // Tighter search window when co-located with a verified rigid track so background floor racks
    // sitting halfway down the shin can NEVER hijack `findShapedEllipse`!
    const minScale = isCoLocatedWithTrack ? 0.74 : 0.52;
    const maxScale = isCoLocatedWithTrack ? 1.28 : 1.95;
    const yLo = dPy >= 0 ? eRef.cy + minScale * dPy - 3 : eRef.cy + maxScale * dPy - 3;
    const yHi = dPy >= 0 ? eRef.cy + maxScale * dPy + 3 : eRef.cy + minScale * dPy + 3;
    const ef = findShapedEllipse(
      buildMovingEdgeMap(F, Fref),
      eRef.a,
      eRef.b,
      [eRef.cx - 0.11 * w, eRef.cx + 0.11 * w],
      [yLo, yHi]
    );
    if (frac === probeFracs[0]) debugOpp = ef;
    if (!ef || ef.coverage < 0.50) continue;
    const dPlateSigned = (ef.cy - eRef.cy) / h;
    if (dPlateSigned * dTrackSigned <= 0 || Math.abs(dPlateSigned) < 0.01) continue;
    const ratio = Math.abs(dPlateSigned) / dTrackAbs;
    if (isCoLocatedWithTrack && (ratio < 0.76 || ratio > 1.26)) continue;
    measurements.push({
      frac,
      tf,
      ef,
      ratio,
      dPlateNorm: Math.abs(dPlateSigned),
      coverage: ef.coverage,
    });
  }

  if (measurements.length === 0) return { ok: false, reason: 'plate-hidden', debugOpp };
  measurements.sort((p, q) => q.dPlateNorm - p.dPlateNorm);
  const ratios = measurements.map((m) => m.ratio).sort((a, b) => a - b);
  const medRatio = ratios[Math.floor(ratios.length / 2)];
  const consistent = measurements.filter((m) => Math.abs(m.ratio - medRatio) / medRatio <= 0.22);
  if (measurements.length >= 2 && consistent.length < 2) {
    return { ok: false, reason: 'inconsistent', debugOpp: measurements[0].ef, measurements };
  }
  return { ok: true, chosen: consistent[0] || measurements[0], measurements };
}

/**
 * Automatically calibrates 3D barbell center metric scale from outer 450 mm plates:
 *  - Searches BOTH Left and Right barbell sleeves when visible and computes the exact 3D Projective
 *    Harmonic Center Scale (`d_center = 2*d_L*d_R / (d_L + d_R)`), cancelling oblique camera yaw
 *    foreshortening (`Z_near` vs `Z_far`) and asymmetric bar tilt to all orders!
 *  - Falls back cleanly to co-located single-sleeve calibration when only one sleeve is in frame.
 */
export async function autoCalibratePlate(video, { bottomTime, topTime, trackPoints, rotation = 0, hasReliableBarTrack = false }) {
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
  const frameCache = new Map([[0, Fb], [1, Ft]]);
  const getFrameAtFrac = async (frac) => {
    const key = Math.round(frac * 100) / 100;
    if (frameCache.has(key)) return frameCache.get(key);
    const fr = await grabFrameRGB(video, bottomTime + frac * con, w, h, ctx, rotation);
    frameCache.set(key, fr);
    return fr;
  };

  const passes = [
    { refFrac: 1.0, opts: { minNormDiam: 0.05, maxNormDiam: 0.30 } },
    { refFrac: 1.0, opts: { minNormDiam: 0.28, maxNormDiam: 0.54 } },
    { refFrac: 0.0, opts: { minNormDiam: 0.05, maxNormDiam: 0.50 } },
  ];

  let lastReason = 'no-plate-top';
  let lastDebug = { w, h };

  for (const pass of passes) {
    const Fref = pass.refFrac === 1.0 ? Ft : Fb;
    const Fopp = pass.refFrac === 1.0 ? Fb : Ft;
    const edgeRef = buildMovingEdgeMap(Fref, Fopp);
    const tRef = bottomTime + pass.refFrac * con;

    // 1. Try Dual-Sleeve 3D Projective Harmonic Calibration (Left sleeve + Right sleeve)!
    const eLeft = findPlateEllipse(edgeRef, { ...pass.opts, xBand: [2, Math.round(w * 0.47)] });
    const eRight = findPlateEllipse(edgeRef, { ...pass.opts, xBand: [Math.round(w * 0.53), w - 3] });
    if (
      eLeft && eRight
      && eLeft.coverage >= 0.53 && eRight.coverage >= 0.53
      && (eRight.cx - eLeft.cx) >= 0.22 * w
      && Math.abs(eLeft.cy - eRight.cy) <= 0.18 * h
      && Math.max(eLeft.b, eRight.b) / Math.max(1, Math.min(eLeft.b, eRight.b)) <= 2.30
    ) {
      const mL = await measureSingleSleeveEllipse(eLeft, pass, tRef, con, bottomTime, trackPoints, getFrameAtFrac, Fref, w, h, false);
      const mR = await measureSingleSleeveEllipse(eRight, pass, tRef, con, bottomTime, trackPoints, getFrameAtFrac, Fref, w, h, false);
      if (mL.ok && mR.ok) {
        const resL = evaluatePlateScale(eLeft, tRef, mL.chosen, w, h, trackPoints, bottomTime, topTime);
        const resR = evaluatePlateScale(eRight, tRef, mR.chosen, w, h, trackPoints, bottomTime, topTime);
        if (resL && resR) {
          // Exact 3D Projective Center Harmonic Combination:
          // Z_s ∝ 1 / d_s => d_center = 2*d_L*d_R / (d_L + d_R)
          // and true center travel in plate units = (d_R * Δy_L + d_L * Δy_R) / (2 * d_L * d_R) = 0.5*(romPlates_L + romPlates_R)!
          const dL = resL.normHeight;
          const dR = resR.normHeight;
          const dCenter = (2 * dL * dR) / (dL + dR);
          const romPlatesCenter = 0.5 * (resL.romPlates + resR.romPlates);
          const dTrackTotal = interpolatePoint(trackPoints, topTime).smoothY - interpolatePoint(trackPoints, bottomTime).smoothY;
          if (dTrackTotal > 0.012 && romPlatesCenter >= 0.18 && romPlatesCenter <= 3.20) {
            const plateUnitsPerNormY = romPlatesCenter / dTrackTotal;
            const plateDiameterMeters = romPlatesCenter > 2.15 ? 0.35 : 0.45;
            return {
              source: 'dualSleeve3D',
              dualSleeve: true,
              frameTime: tRef,
              centerX: 0.5 * (resL.centerX + resR.centerX),
              centerY: 0.5 * (resL.centerY + resR.centerY),
              normWidth: 0.5 * (resL.normWidth + resR.normWidth),
              normHeight: dCenter,
              plateUnitsPerNormY,
              romPlates: romPlatesCenter,
              plateDiameterMeters,
              metersPerNormY: plateUnitsPerNormY * plateDiameterMeters,
              romMeters: romPlatesCenter * plateDiameterMeters,
              confidence: 0.5 * (resL.confidence + resR.confidence),
              ellipses: { left: resL.ellipses, right: resR.ellipses, top: resL.ellipses.top, measured: resL.ellipses.measured },
              debug: { w, h, resL, resR },
            };
          }
        }
      }
    }

    // 2. Single-sleeve calibration (preferring the sleeve closest to `trackPoints` when localized!)
    let eRef = findPlateEllipse(edgeRef, pass.opts);
    if (hasReliableBarTrack && eLeft && eRight && eLeft.coverage >= 0.54 && eRight.coverage >= 0.54) {
      const trackX = interpolatePoint(trackPoints, tRef).x ?? 0.5;
      const distL = Math.abs(eLeft.cx / w - trackX);
      const distR = Math.abs(eRight.cx / w - trackX);
      eRef = distL <= distR ? eLeft : eRight;
    }
    if (!eRef || eRef.coverage < 0.55) {
      lastDebug = { et: eRef, w, h };
      continue;
    }

    const single = await measureSingleSleeveEllipse(eRef, pass, tRef, con, bottomTime, trackPoints, getFrameAtFrac, Fref, w, h, hasReliableBarTrack);
    if (!single.ok) {
      lastReason = single.reason;
      lastDebug = { eb: single.debugOpp, et: eRef, w, h, measurements: single.measurements };
      continue;
    }

    const result = evaluatePlateScale(eRef, tRef, single.chosen, w, h, trackPoints, bottomTime, topTime);
    if (!result) {
      lastReason = 'sanity';
      lastDebug = { eb: single.chosen.ef, et: eRef, w, h, measurements: single.measurements };
      continue;
    }
    return { ...result, dualSleeve: false, debug: { eb: single.chosen.ef, et: eRef, w, h, measurements: single.measurements } };
  }

  return { failed: true, reason: lastReason, debug: lastDebug };
}

function evaluatePlateScale(eRef, tRef, m, w, h, trackPoints, bottomTime, topTime) {
  const plateNormDiam = (2 * eRef.b) / h;
  if (plateNormDiam < 0.035 || plateNormDiam > 0.56) return null;
  const dTrackTotal = interpolatePoint(trackPoints, topTime).smoothY - interpolatePoint(trackPoints, bottomTime).smoothY;
  if (!(dTrackTotal > 0.012)) return null;

  const plateUnitsPerNormY = m.ratio / plateNormDiam;
  const romPlates = dTrackTotal * plateUnitsPerNormY;
  if (!(romPlates >= 0.18 && romPlates <= 3.20)) return null;
  const velPlates = romPlates / Math.max(0.05, topTime - bottomTime);
  if (!(velPlates >= 0.08 && velPlates <= 6.0)) return null;

  const plateDiameterMeters = romPlates > 2.15 ? 0.35 : 0.45;
  const metersPerNormY = plateUnitsPerNormY * plateDiameterMeters;
  const romMeters = romPlates * plateDiameterMeters;

  return {
    source: m.ratioSource === 'rigidBarTrack' ? 'autoRigid' : 'auto',
    frameTime: tRef,
    centerX: eRef.cx / (w - 1),
    centerY: 1 - eRef.cy / (h - 1),
    normWidth: (2 * eRef.a) / w,
    normHeight: plateNormDiam,
    plateUnitsPerNormY,
    romPlates,
    plateDiameterMeters,
    metersPerNormY,
    romMeters,
    confidence: Math.min(eRef.coverage, m.coverage),
    ellipses: {
      measured: { cx: m.ef.cx / w, cy: m.ef.cy / h, a: m.ef.a / w, b: m.ef.b / h, time: m.tf },
      top: { cx: eRef.cx / w, cy: eRef.cy / h, a: eRef.a / w, b: eRef.b / h, time: tRef },
    },
  };
}

/**
 * Fallback plate-diameter calibration from Cloud Vision's `plateDiameterNormY` when a low-contrast
 * black plate didn't yield a full CV edge ellipse, paired with a verified rigid barbell track.
 */
export function buildVisionPlateCalibration(trackPoints, bottomTime, topTime, plateDiameterNormY) {
  if (!trackPoints?.length || !(topTime > bottomTime)) return null;
  if (!Number.isFinite(plateDiameterNormY) || plateDiameterNormY < 0.04 || plateDiameterNormY > 0.56) return null;
  const dTrackTotal = interpolatePoint(trackPoints, topTime).smoothY - interpolatePoint(trackPoints, bottomTime).smoothY;
  if (!(dTrackTotal > 0.015)) return null;
  const plateUnitsPerNormY = 1 / plateDiameterNormY;
  const romPlates = dTrackTotal * plateUnitsPerNormY;
  if (!(romPlates >= 0.18 && romPlates <= 3.20)) return null;
  const plateDiameterMeters = romPlates > 2.15 ? 0.35 : 0.45;
  return {
    source: 'aiPlate',
    normHeight: plateDiameterNormY,
    plateUnitsPerNormY,
    romPlates,
    plateDiameterMeters,
    metersPerNormY: plateUnitsPerNormY * plateDiameterMeters,
    romMeters: romPlates * plateDiameterMeters,
    confidence: 0.55,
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
  const px = Math.round(prevX);
  const py = Math.round(prevY);
  const xMin = Math.max(r, px - searchR);
  const xMax = Math.min(w - 1 - r, px + searchR);
  const yMin = Math.max(r, py - searchR);
  const yMax = Math.min(h - 1 - r, py + searchR);

  let bestObj = -2;
  let bestScore = -2;
  let bestX = px;
  let bestY = py;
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

  // Sub-pixel 2D parabolic ZNCC peak refinement (±0.5 px) eliminates staircase quantization noise.
  let subX = bestX;
  let subY = bestY;
  if (bestX > r && bestX < w - 1 - r) {
    const sL = scoreZNCC(gray, w, bestX - 1, bestY, r, tVals, tNorm, count);
    const sR = scoreZNCC(gray, w, bestX + 1, bestY, r, tVals, tNorm, count);
    const den = 2 * (sL - 2 * bestScore + sR);
    if (den < -1e-6) subX = bestX + Math.max(-0.5, Math.min(0.5, (sL - sR) / den));
  }
  if (bestY > r && bestY < h - 1 - r) {
    const sU = scoreZNCC(gray, w, bestX, bestY - 1, r, tVals, tNorm, count);
    const sD = scoreZNCC(gray, w, bestX, bestY + 1, r, tVals, tNorm, count);
    const den = 2 * (sU - 2 * bestScore + sD);
    if (den < -1e-6) subY = bestY + Math.max(-0.5, Math.min(0.5, (sU - sD) / den));
  }

  return { x: subX, y: subY, score: bestScore };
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

// MARK: - Spatio-Temporal Upright Perceptual Video Fingerprint (vph1)

const NIBBLE_POPCOUNT = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

const DCT_N = 32;
const DCT_K = 8;
const DCT_COS = (() => {
  const m = new Float64Array(DCT_K * DCT_N);
  for (let u = 0; u < DCT_K; u++) {
    for (let x = 0; x < DCT_N; x++) {
      m[u * DCT_N + x] = Math.cos(((2 * x + 1) * u * Math.PI) / (2 * DCT_N));
    }
  }
  return m;
})();

function medianOf(values) {
  const sorted = Array.from(values).sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * True 64-bit 2D-DCT Perceptual Hash (32×32 box-averaged luma -> top-left 8×8 AC DCT harmonics vs median).
 * Immune to flat-wall pixel noise, H.264/HEVC re-compression, resolution scaling, and container remuxing.
 */
function dctPHash64Hex(plane, w, h) {
  const small = new Float64Array(DCT_N * DCT_N);
  for (let r = 0; r < DCT_N; r++) {
    const y0 = Math.floor((r * h) / DCT_N);
    const y1 = Math.max(y0 + 1, Math.floor(((r + 1) * h) / DCT_N));
    for (let c = 0; c < DCT_N; c++) {
      const x0 = Math.floor((c * w) / DCT_N);
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * w) / DCT_N));
      let sum = 0;
      let cnt = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * w;
        for (let x = x0; x < x1; x++) {
          sum += plane[row + x];
          cnt++;
        }
      }
      small[r * DCT_N + c] = sum / Math.max(1, cnt);
    }
  }

  // Row-wise 1D DCT (8 frequencies × 32 rows)
  const tmp = new Float64Array(DCT_N * DCT_K);
  for (let r = 0; r < DCT_N; r++) {
    const rowOff = r * DCT_N;
    for (let v = 0; v < DCT_K; v++) {
      const cosOff = v * DCT_N;
      let s = 0;
      for (let c = 0; c < DCT_N; c++) s += small[rowOff + c] * DCT_COS[cosOff + c];
      tmp[r * DCT_K + v] = s;
    }
  }

  // Column-wise 1D DCT -> 8×8 low-frequency block
  const coeffs = new Float64Array(64);
  for (let u = 0; u < DCT_K; u++) {
    const cosOff = u * DCT_N;
    for (let v = 0; v < DCT_K; v++) {
      let s = 0;
      for (let r = 0; r < DCT_N; r++) s += DCT_COS[cosOff + r] * tmp[r * DCT_K + v];
      coeffs[u * DCT_K + v] = s;
    }
  }

  // Exclude DC offset coeffs[0] when computing AC median so overall brightness shift cancels out.
  const acMed = medianOf(coeffs.subarray(1));
  coeffs[0] = acMed; // slot 0 becomes deterministic 0 bit

  let hex = '';
  for (let row = 0; row < 8; row++) {
    let byte = 0;
    const base = row * 8;
    for (let col = 0; col < 8; col++) {
      if (coeffs[base + col] > acMed + 1e-6) byte |= (1 << (7 - col));
    }
    hex += byte.toString(16).padStart(2, '0');
  }
  return hex;
}

/**
 * 128-bit Spatio-Temporal Foreground Trajectory Hash (16 normalized time slices × 8 coarse 4×2 zones).
 * Static tripod background cancels via `|frame[t] - temporalMean|`, leaving ONLY where the lifter &
 * barbell are moving at each 1/16th of the clip!
 */
function motionTrajectoryHash128Hex(frames, meanPlane, w, h) {
  const n = frames.length;
  let hex = '';
  const zoneEnergies = new Float64Array(8);
  for (let s = 0; s < 16; s++) {
    const frac = 0.06 + (s / 15) * 0.88;
    const fr = frames[Math.min(n - 1, Math.max(0, Math.round(frac * (n - 1))))];
    zoneEnergies.fill(0);
    for (let rz = 0; rz < 4; rz++) {
      const y0 = Math.floor((rz * h) / 4);
      const y1 = Math.max(y0 + 1, Math.floor(((rz + 1) * h) / 4));
      for (let cz = 0; cz < 2; cz++) {
        const x0 = Math.floor((cz * w) / 2);
        const x1 = Math.max(x0 + 1, Math.floor(((cz + 1) * w) / 2));
        let sum = 0;
        let cnt = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * w;
          for (let x = x0; x < x1; x++) {
            sum += Math.abs(fr[row + x] - meanPlane[row + x]);
            cnt++;
          }
        }
        zoneEnergies[rz * 2 + cz] = sum / Math.max(1, cnt);
      }
    }
    const med = medianOf(zoneEnergies);
    let byte = 0;
    for (let z = 0; z < 8; z++) {
      if (zoneEnergies[z] > med + 1e-6) byte |= (1 << (7 - z));
    }
    hex += byte.toString(16).padStart(2, '0');
  }
  return hex;
}

/**
 * Computes a 320-bit (`vph1:<80-hex>`) upright spatio-temporal video fingerprint:
 *   - 192 bits (48 hex): 2D-DCT spatial pHash at canonical clip timestamps [18%, 50%, 82%]
 *   - 128 bits (32 hex): 16-timeslice × 8-zone moving-foreground trajectory hash
 *
 * Invariant to iOS Photos re-muxing, recompression, resolution scaling, and 90°/180°/270° rotation
 * (once turned upright), while separating distinct sets filmed on the same static tripod!
 */
export function computeVideoPerceptualHash(frames, w, h) {
  const n = frames?.length || 0;
  if (n < 3 || !(w >= 8 && h >= 8)) return null;
  const len = w * h;
  const pick = (frac) => frames[Math.min(n - 1, Math.max(0, Math.round(frac * (n - 1))))];

  const spatialHex = [0.18, 0.50, 0.82].map((f) => dctPHash64Hex(pick(f), w, h)).join('');

  const meanPlane = new Float32Array(len);
  const sampleCount = Math.min(n, 16);
  for (let k = 0; k < sampleCount; k++) {
    const fr = frames[Math.min(n - 1, Math.round((k / Math.max(1, sampleCount - 1)) * (n - 1)))];
    for (let p = 0; p < len; p++) meanPlane[p] += fr[p];
  }
  const inv = 1 / sampleCount;
  for (let p = 0; p < len; p++) meanPlane[p] *= inv;

  const motionHex = motionTrajectoryHash128Hex(frames, meanPlane, w, h);
  return `vph1:${spatialHex}${motionHex}`;
}

/**
 * Returns Hamming bit distances between two `vph1:<80-hex>` perceptual video hashes.
 */
export function videoHashDistance(h1, h2) {
  if (typeof h1 !== 'string' || typeof h2 !== 'string') return null;
  if (!h1.startsWith('vph1:') || !h2.startsWith('vph1:')) return null;
  const a = h1.slice(5).toLowerCase();
  const b = h2.slice(5).toLowerCase();
  if (a.length !== 80 || b.length !== 80) return null;
  let spatialBits = 0;
  let motionBits = 0;
  for (let i = 0; i < 80; i++) {
    const na = parseInt(a[i], 16);
    const nb = parseInt(b[i], 16);
    if (Number.isNaN(na) || Number.isNaN(nb)) return null;
    const bits = NIBBLE_POPCOUNT[na ^ nb];
    if (i < 48) spatialBits += bits;
    else motionBits += bits;
  }
  const totalBits = spatialBits + motionBits;
  return {
    totalBits,
    spatialBits,
    motionBits,
    totalNorm: totalBits / 320,
    spatialNorm: spatialBits / 192,
    motionNorm: motionBits / 128,
  };
}

/**
 * Strict physical-video identity check for eval dataset de-duplication (max 1 appearance per video).
 * Catches both exact byte duplicates (SHA-256) and iOS Photos re-muxed / re-encoded / rotated copies (`vph1`).
 */
export function isSameVideoFingerprint(fpA, fpB) {
  if (!fpA || !fpB) return { match: false, reason: null, distance: null };
  const dist = videoHashDistance(fpA.pHash, fpB.pHash);
  if (fpA.sha256 && fpB.sha256 && fpA.sha256 === fpB.sha256) {
    return { match: true, reason: 'exact_sha256', distance: dist };
  }
  if (!dist) return { match: false, reason: null, distance: null };

  const durA = Number(fpA.duration);
  const durB = Number(fpB.duration);
  if (Number.isFinite(durA) && Number.isFinite(durB) && durA > 0 && durB > 0) {
    const maxDurDelta = Math.max(0.35, 0.04 * Math.max(durA, durB));
    if (Math.abs(durA - durB) > maxDurDelta) {
      return { match: false, reason: null, distance: dist };
    }
  }
  const arA = fpA.uprightWidth && fpA.uprightHeight ? fpA.uprightWidth / fpA.uprightHeight : null;
  const arB = fpB.uprightWidth && fpB.uprightHeight ? fpB.uprightWidth / fpB.uprightHeight : null;
  if (arA && arB && Math.abs(arA - arB) / Math.max(arA, arB) > 0.12) {
    return { match: false, reason: null, distance: dist };
  }

  if (dist.spatialBits <= 26 && dist.motionBits <= 22 && dist.totalBits <= 42) {
    return { match: true, reason: 'perceptual_vph1', distance: dist };
  }
  return { match: false, reason: null, distance: dist };
}

