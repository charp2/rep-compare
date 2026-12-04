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

export const LIFT_TYPES = {
  squat: {
    id: 'squat',
    label: 'Squat',
    isConcentricFirst: false,
    onsetLabel: 'Bottom',
    defaultMVT: 0.30,
    velocityPerRPE: 0.065,
  },
  bench: {
    id: 'bench',
    label: 'Bench',
    isConcentricFirst: false,
    onsetLabel: 'Chest Press',
    defaultMVT: 0.17,
    velocityPerRPE: 0.055,
  },
  deadlift: {
    id: 'deadlift',
    label: 'Deadlift',
    isConcentricFirst: true,
    onsetLabel: 'Lift-Off',
    defaultMVT: 0.24,
    velocityPerRPE: 0.060,
  },
  ohp: {
    id: 'ohp',
    label: 'OHP',
    isConcentricFirst: true,
    onsetLabel: 'Drive Start',
    defaultMVT: 0.22,
    velocityPerRPE: 0.060,
  },
  custom: {
    id: 'custom',
    label: 'Other',
    isConcentricFirst: false,
    onsetLabel: 'Onset',
    defaultMVT: 0.25,
    velocityPerRPE: 0.060,
  },
};

export const ALIGNMENT_MODES = [
  {
    id: 'concentricOnset',
    shortTitle: 'Concentric',
    subtitle: 'Locks bottom / lift-off in true 1× time — best for speed & RPE',
    isRealTime: true,
  },
  {
    id: 'repStart',
    shortTitle: 'Rep Start',
    subtitle: 'Locks start of descent in true 1× time — best for tempo & pause',
    isRealTime: true,
  },
  {
    id: 'lockout',
    shortTitle: 'Lockout',
    subtitle: 'Locks finish together in true 1× time — see who starts driving earlier',
    isRealTime: true,
  },
  {
    id: 'phaseNormalized',
    shortTitle: 'Phase 0–100%',
    subtitle: 'Warps Start → Bottom → Lockout together — best for form & bar path',
    isRealTime: false,
  },
  {
    id: 'manual',
    shortTitle: 'Manual',
    subtitle: 'Manual time offset in true 1× time — full frame-by-frame control',
    isRealTime: true,
  },
];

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

export function detectReps(points, liftTypeId, clipDuration) {
  const lift = LIFT_TYPES[liftTypeId] || LIFT_TYPES.squat;
  const safeDur = Math.max(0.2, clipDuration);
  if (!points || points.length < 8) {
    return [fallbackRep(safeDur, lift)];
  }

  const times = points.map((p) => p.time);
  const ys = points.map((p) => p.smoothY);
  const vys = points.map((p) => p.velocityNormY);

  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const span = maxY - minY;
  if (span < 0.02) {
    return [fallbackRep(safeDur, lift)];
  }

  const detected = lift.isConcentricFirst
    ? detectConcentricFirstReps(times, ys, vys, span, safeDur)
    : detectEccentricFirstReps(times, ys, vys, span, safeDur);

  return detected.length > 0 ? detected : [fallbackRep(safeDur, lift)];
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

function detectEccentricFirstReps(times, ys, vys, totalSpan, clipDuration) {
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

    // 5. Lockout: first moment after peakUpIdx reaching >= 95% of lockout height where upward speed settles
    const lockVelThresh = Math.max(peakUpVel * 0.08, 0.008);
    let lockoutIdx = bestTopIdx;
    for (let j = peakUpIdx; j <= bestTopIdx; j++) {
      const nearTop = postPeakY - ys[j] <= conSpan * 0.05;
      if (nearTop && vys[j] <= lockVelThresh) {
        lockoutIdx = j;
        break;
      }
    }
    let lockout = times[lockoutIdx];
    if (lockoutIdx > peakUpIdx && vys[lockoutIdx - 1] > lockVelThresh && vys[lockoutIdx] <= lockVelThresh) {
      lockout = interpolatedCrossingTime(times, vys, lockoutIdx - 1, lockoutIdx, lockVelThresh);
    }
    lockout = Math.max(lockout, concentricOnset + 0.12);

    // 6. Rep Start (TOP / lockout right before eccentric descent — NEVER at the bottom!)
    let peakDownIdx = prePeakIdx;
    let peakDownSpeed = 0;
    for (let j = prePeakIdx; j <= bIdx; j++) {
      if (-vys[j] > peakDownSpeed) {
        peakDownSpeed = -vys[j];
        peakDownIdx = j;
      }
    }

    const startVelThresh = Math.max(peakDownSpeed * 0.08, 0.008);
    let startIdx = prePeakIdx;
    if (peakDownIdx > prePeakIdx) {
      let j = peakDownIdx;
      while (j >= prePeakIdx) {
        const nearTop = prePeakY - ys[j] <= eccSpan * 0.06;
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

function detectConcentricFirstReps(times, ys, vys, totalSpan, clipDuration) {
  const n = ys.length;
  const minSep = 0.85;
  const promThresh = totalSpan * 0.32;
  const radius = Math.max(2, Math.floor(n / 36));
  const candidates = [];

  for (let i = 1; i < n - 1; i++) {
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

  return filtered.map((item, ord) => {
    const peakIdx = item.index;
    const prevBound = ord > 0 ? Math.floor((filtered[ord - 1].index + peakIdx) / 2) : 0;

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

    const lockThresh = Math.max(peakUpVel * 0.07, 0.012);
    let lockoutIdx = peakIdx;
    for (let k = peakUpIdx; k <= peakIdx; k++) {
      if (ys[peakIdx] - ys[k] <= rise * 0.05 && vys[k] <= lockThresh) {
        lockoutIdx = k;
        break;
      }
    }

    const repStart = Math.max(0, concentricOnset - 0.12);
    const lockout = Math.max(times[lockoutIdx], concentricOnset + 0.12);
    return {
      index: ord,
      title: `Rep ${ord + 1}`,
      prominence: item.prominence,
      markers: clampMarkers({ repStart, concentricOnset, lockout }, clipDuration),
    };
  });
}

function fallbackRep(duration, lift) {
  const markers = lift.isConcentricFirst
    ? { repStart: duration * 0.18, concentricOnset: duration * 0.24, lockout: duration * 0.78 }
    : { repStart: duration * 0.15, concentricOnset: duration * 0.50, lockout: duration * 0.85 };
  return { index: 0, title: 'Rep 1', prominence: 0, markers };
}

// MARK: - Unified Alignment Engine (All 5 Modes Share `getRepAnchors`)

export function buildTimeline(clipA, clipB, mode, liftTypeId, manualOffsetB = 0) {
  const lift = LIFT_TYPES[liftTypeId] || LIFT_TYPES.squat;
  const a = getRepAnchors(clipA);
  const b = getRepAnchors(clipB);

  let timeline;

  if (mode === 'phaseNormalized') {
    // Exact 0% -> 50% -> 100% warp for eccentric-first lifts (Start -> Bottom -> Lockout),
    // with ZERO dead-time pre-roll/post-roll so Phase 0% is always Start, 50% is Bottom, 100% is Lockout!
    const hasEcc = !lift.isConcentricFirst && a.eccDuration >= 0.06 && b.eccDuration >= 0.06;
    const avgCon = Math.max(0.50, 0.5 * (a.conDuration + b.conDuration));
    const avgEcc = hasEcc ? Math.max(0.50, 0.5 * (a.eccDuration + b.eccDuration)) : 0;
    // Equal half-duration guarantees Phase 50% = exact Bottom, Phase 65% = 30% press, Phase 83% = 66% press!
    const halfDur = hasEcc ? Math.max(0.60, 0.5 * (avgEcc + avgCon)) : avgCon;
    const totalDuration = hasEcc ? halfDur * 2.0 : avgCon;

    timeline = {
      mode,
      liftTypeId,
      hasEcc,
      duration: totalDuration,
      syncAnchorMasterTime: hasEcc ? halfDur : 0,
      phaseStartMaster: 0,
      phaseMidMaster: hasEcc ? halfDur : 0,
      phaseEndMaster: totalDuration,
      anchorA: a.bottom,
      anchorB: b.bottom,
      clipA,
      clipB,
      anchorsA: a,
      anchorsB: b,
    };
  } else if (mode === 'concentricOnset') {
    // Shared t = 0 is Bottom/Onset; ends cleanly right when the slower rep locks out (ZERO frozen dead time!)
    const preLead = Math.min(0.20, Math.max(a.bottom, b.bottom));
    const afterAnchor = Math.max(a.conDuration, b.conDuration);
    timeline = {
      mode,
      liftTypeId,
      hasEcc: false,
      duration: preLead + afterAnchor,
      syncAnchorMasterTime: preLead,
      phaseStartMaster: 0,
      phaseMidMaster: preLead,
      phaseEndMaster: preLead + afterAnchor,
      anchorA: a.bottom,
      anchorB: b.bottom,
      clipA,
      clipB,
      anchorsA: a,
      anchorsB: b,
    };
  } else if (mode === 'repStart') {
    // Shared t = 0 is Start of Descent (top/lockout for bench/squat); ends when slower rep locks out (ZERO dead time!)
    const preLead = Math.min(0.15, Math.max(a.start, b.start));
    const afterAnchor = Math.max(a.totalDuration, b.totalDuration);
    timeline = {
      mode,
      liftTypeId,
      hasEcc: false,
      duration: preLead + afterAnchor,
      syncAnchorMasterTime: preLead,
      phaseStartMaster: 0,
      phaseMidMaster: preLead,
      phaseEndMaster: preLead + afterAnchor,
      anchorA: a.start,
      anchorB: b.start,
      clipA,
      clipB,
      anchorsA: a,
      anchorsB: b,
    };
  } else if (mode === 'lockout') {
    // Shared t = 0 is Lockout (exact end of timeline — ZERO frozen dead time!)
    // Runs from -max(conDuration) - 0.15s up to 0.00s so at t = -0.33s both are ~75% through press.
    const beforeAnchor = Math.max(a.conDuration, b.conDuration) + 0.15;
    timeline = {
      mode,
      liftTypeId,
      hasEcc: false,
      duration: beforeAnchor,
      syncAnchorMasterTime: beforeAnchor,
      phaseStartMaster: 0,
      phaseMidMaster: beforeAnchor,
      phaseEndMaster: beforeAnchor,
      anchorA: a.lockout,
      anchorB: b.lockout,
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
      liftTypeId,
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
    // In Concentric / Rep Start, clamp each clip at its lockout once finished (no re-rack distraction)
    // while keeping it active up to lockout.
    const maxA = tl.mode === 'manual' ? a.clipDuration : a.lockout;
    const maxB = tl.mode === 'manual' ? b.clipDuration : b.lockout;
    rateA = rawA >= 0 && rawA < maxA ? 1.0 : 0.0;
    rateB = rawB >= 0 && rawB < maxB ? 1.0 : 0.0;
    rawA = Math.min(maxA, rawA);
    rawB = Math.min(maxB, rawB);
  } else {
    if (tl.hasEcc && m <= tl.phaseMidMaster) {
      const seg = Math.max(0.05, tl.phaseMidMaster);
      const u = m / seg; // 0..1 across descent
      rawA = a.start + u * a.eccDuration;
      rawB = b.start + u * b.eccDuration;
      rateA = a.eccDuration / seg;
      rateB = b.eccDuration / seg;
      phaseProgress = u * 0.5;
    } else {
      const segStart = tl.hasEcc ? tl.phaseMidMaster : 0;
      const seg = Math.max(0.05, tl.phaseEndMaster - segStart);
      const u = Math.max(0, Math.min(1, (m - segStart) / seg)); // 0..1 across press
      rawA = a.bottom + u * a.conDuration;
      rawB = b.bottom + u * b.conDuration;
      rateA = a.conDuration / seg;
      rateB = b.conDuration / seg;
      phaseProgress = tl.hasEcc ? 0.5 + u * 0.5 : u;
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

export function computeClipMetrics(clip, liftTypeId) {
  const lift = LIFT_TYPES[liftTypeId] || LIFT_TYPES.squat;
  const anc = getRepAnchors(clip);
  const ecc = anc.eccDuration;
  const con = anc.conDuration;
  const total = anc.totalDuration;

  if (!clip.plateCalibration || !clip.plateCalibration.metersPerNormY) {
    return {
      eccentricDuration: ecc,
      concentricDuration: con,
      totalDuration: total,
      meanConcentricVelocity: null,
      peakConcentricVelocity: null,
      minStickingVelocity: null,
      displacementMeters: null,
      estimatedRPE: null,
      isMetricCalibrated: false,
    };
  }

  const scale = clip.plateCalibration.metersPerNormY;
  const steps = Math.max(20, Math.round(con * 50));
  const vels = [];
  for (let i = 0; i <= steps; i++) {
    const t = anc.bottom + (i / steps) * con;
    const pt = interpolatePoint(clip.points, t);
    if (pt) vels.push(pt.velocityNormY * scale);
  }

  const startY = interpolatePoint(clip.points, anc.bottom)?.smoothY ?? 0;
  const endY = interpolatePoint(clip.points, anc.lockout)?.smoothY ?? startY;
  const disp = Math.max(0, (endY - startY) * scale);
  const posV = vels.map((v) => Math.max(0, v));
  const intMean = posV.length ? posV.reduce((s, v) => s + v, 0) / posV.length : 0;
  const mcv = disp > 0.05 ? disp / con : intMean;
  const peak = posV.length ? Math.max(...posV) : mcv;

  const s0 = Math.floor(vels.length * 0.18);
  const s1 = Math.max(s0, Math.floor(vels.length * 0.82));
  let minSticky = null;
  if (s1 > s0) {
    minSticky = Math.max(0, Math.min(...vels.slice(s0, s1 + 1)));
  }

  const estRPE = clampRPE(10.0 - (mcv - lift.defaultMVT) / lift.velocityPerRPE);

  return {
    eccentricDuration: ecc,
    concentricDuration: con,
    totalDuration: total,
    meanConcentricVelocity: mcv,
    peakConcentricVelocity: peak,
    minStickingVelocity: minSticky,
    displacementMeters: disp,
    estimatedRPE: estRPE,
    isMetricCalibrated: true,
  };
}

export function compareMetrics(clipA, clipB, liftTypeId, anchorClipARPE = null) {
  const lift = LIFT_TYPES[liftTypeId] || LIFT_TYPES.squat;
  const mA = computeClipMetrics(clipA, liftTypeId);
  const mB = computeClipMetrics(clipB, liftTypeId);

  const concentricDurationDelta = mB.concentricDuration - mA.concentricDuration;
  const durationSpeedChangePct = ((mA.concentricDuration / Math.max(0.05, mB.concentricDuration)) - 1.0) * 100.0;

  let meanVelocityDelta = null;
  if (mA.meanConcentricVelocity != null && mB.meanConcentricVelocity != null) {
    meanVelocityDelta = mB.meanConcentricVelocity - mA.meanConcentricVelocity;
  }

  let resolvedRPEA = mA.estimatedRPE;
  let resolvedRPEB = mB.estimatedRPE;
  let deltaRPE = null;
  let isAnchored = false;

  if (mA.meanConcentricVelocity != null && mB.meanConcentricVelocity != null) {
    if (anchorClipARPE != null) {
      const estB = clampRPE(anchorClipARPE - (mB.meanConcentricVelocity - mA.meanConcentricVelocity) / lift.velocityPerRPE);
      resolvedRPEA = anchorClipARPE;
      resolvedRPEB = estB;
      deltaRPE = estB - anchorClipARPE;
      isAnchored = true;
    } else if (mA.estimatedRPE != null && mB.estimatedRPE != null) {
      deltaRPE = mB.estimatedRPE - mA.estimatedRPE;
    }
  } else if (anchorClipARPE != null) {
    const ratio = mA.concentricDuration / Math.max(0.05, mB.concentricDuration);
    const proxyA = Math.max(lift.defaultMVT, lift.defaultMVT + (10.0 - anchorClipARPE) * lift.velocityPerRPE);
    const proxyB = proxyA * ratio;
    const estB = clampRPE(anchorClipARPE - (proxyB - proxyA) / lift.velocityPerRPE);
    resolvedRPEA = anchorClipARPE;
    resolvedRPEB = estB;
    deltaRPE = estB - anchorClipARPE;
    isAnchored = true;
  }

  return {
    metricsA: mA,
    metricsB: mB,
    concentricDurationDelta,
    durationSpeedChangePct,
    meanVelocityDelta,
    resolvedRPEA,
    resolvedRPEB,
    deltaRPE,
    isAnchored,
  };
}

function clampRPE(val) {
  return Math.max(5.0, Math.min(10.0, Math.round(val * 10) / 10));
}

// MARK: - Video Frame Decoding & Real Barbell Tracking

export function seekVideoOnce(video, targetTime, timeoutMs = 1200) {
  return new Promise((resolve) => {
    const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : targetTime + 1;
    const clamped = Math.max(0, Math.min(Math.max(0, dur - 0.01), targetTime));
    if (Math.abs(video.currentTime - clamped) < 0.008 && video.readyState >= 2) {
      resolve();
      return;
    }
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      video.removeEventListener('seeked', finish);
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(finish, timeoutMs);
    video.addEventListener('seeked', finish, { once: true });
    video.currentTime = clamped;
  });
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
export async function analyzeVideoAuto(video, liftTypeId, onProgress) {
  const duration = Math.max(0.2, video.duration || 1);
  const aspect = (video.videoWidth || 1080) / Math.max(1, video.videoHeight || 1920);
  const longSide = 160;
  const w = aspect >= 1 ? longSide : Math.max(80, Math.round(longSide * aspect));
  const h = aspect >= 1 ? Math.max(80, Math.round(longSide / aspect)) : longSide;

  const sampleFPS = Math.min(20, Math.max(12, 84 / duration));
  const frameCount = Math.max(28, Math.min(100, Math.round(duration * sampleFPS)));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  const frames = [];
  const times = [];

  for (let i = 0; i < frameCount; i++) {
    const t = (i / Math.max(1, frameCount - 1)) * Math.max(0.05, duration - 0.03);
    await seekVideoOnce(video, t);
    ctx.drawImage(video, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h).data;
    const gray = new Float32Array(w * h);
    for (let p = 0, q = 0; p < img.length; p += 4, q++) {
      gray[q] = img[p] * 0.299 + img[p + 1] * 0.587 + img[p + 2] * 0.114;
    }
    frames.push(gray);
    times.push(t);
    if (onProgress) onProgress(((i + 1) / frameCount) * 0.62);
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

  // Always detect rep timestamps from the clean, drift-free horizontal-edge optical flow
  // (or verified high-correlation bar track when correlation >= 0.96)
  const repSignal = (rigidResult && rigidResult.isReliableBarLock && rigidResult.flowCorr >= 0.96)
    ? rigidResult.points
    : flowPoints;
  const reps = detectReps(repSignal, liftTypeId, duration);
  const idx = primaryRepIndex(reps);
  if (onProgress) onProgress(1.0);

  return {
    points: chosenPoints,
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
      maxResidualRatio <= 0.24;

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

  for (let f = 1; f < n; f++) {
    const prev = frames[f - 1];
    const cur = frames[f];

    const activeCoords = [];
    for (let y = maxShift + 1; y < h - maxShift - 1; y += 2) {
      const row = y * w;
      for (let x = 2; x < w - 2; x += 2) {
        const k = row + x;
        if (Math.abs(cur[k] - prev[k]) <= 11) continue;
        // Require horizontal-edge vertical gradient (barbell shaft & plate rims!)
        const gyPrev = Math.abs(prev[k + w] - prev[k - w]);
        const gyCur = Math.abs(cur[k + w] - cur[k - w]);
        if (gyPrev + gyCur < 22) continue;
        activeCoords.push(x, y);
      }
    }

    if (activeCoords.length < 20) {
      yIntegrated[f] = yIntegrated[f - 1];
      continue;
    }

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
      if (err < bestErr) {
        bestErr = err;
        bestS = s;
      }
    }

    let refinedS = bestS;
    if (bestS > -maxShift && bestS < maxShift) {
      const eL = errs[bestS - 1 + maxShift];
      const eC = errs[bestS + maxShift];
      const eR = errs[bestS + 1 + maxShift];
      const denom = 2 * (eL - 2 * eC + eR);
      if (Math.abs(denom) > 1e-6) {
        refinedS = bestS + Math.max(-0.5, Math.min(0.5, (eL - eR) / denom));
      }
    }

    // Moving UP in image corresponds to negative refinedS -> positive upward dy!
    const dyNorm = -refinedS / Math.max(1, h);
    yIntegrated[f] = yIntegrated[f - 1] + dyNorm;
  }

  // Gentle linear drift removal only when clip begins and ends near rest height (typical single rep)
  const totalDrift = yIntegrated[n - 1] - yIntegrated[0];
  let minRaw = Infinity, maxRaw = -Infinity;
  for (let i = 0; i < n; i++) {
    if (yIntegrated[i] < minRaw) minRaw = yIntegrated[i];
    if (yIntegrated[i] > maxRaw) maxRaw = yIntegrated[i];
  }
  const rawSpan = Math.max(1e-4, maxRaw - minRaw);
  const detrended = new Float64Array(n);
  const applyDetrend = Math.abs(totalDrift) < rawSpan * 0.45;
  for (let i = 0; i < n; i++) {
    detrended[i] = yIntegrated[i] - (applyDetrend ? totalDrift * (i / Math.max(1, n - 1)) : 0);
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

/**
 * 1-Tap 450mm Plate ZNCC Template Tracker (Zero-mean Normalized Cross-Correlation).
 * Explicitly locks onto the user-selected barbell plate -> sets `hasReliableBarTrack = true`.
 */
export async function trackPlateZNCC(video, calibration, liftTypeId, onProgress) {
  const duration = Math.max(0.2, video.duration || 1);
  const aspect = (video.videoWidth || 1080) / Math.max(1, video.videoHeight || 1920);
  const longSide = 220;
  const w = aspect >= 1 ? longSide : Math.max(96, Math.round(longSide * aspect));
  const h = aspect >= 1 ? Math.max(96, Math.round(longSide / aspect)) : longSide;

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  const sampleFPS = Math.min(24, Math.max(14, 110 / duration));
  const frameCount = Math.max(30, Math.min(130, Math.round(duration * sampleFPS)));

  const frames = [];
  const times = [];
  let anchorIdx = 0;
  let bestAnchorDist = Infinity;

  for (let i = 0; i < frameCount; i++) {
    const t = (i / Math.max(1, frameCount - 1)) * Math.max(0.05, duration - 0.03);
    await seekVideoOnce(video, t);
    ctx.drawImage(video, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h).data;
    const gray = new Float32Array(w * h);
    for (let p = 0, q = 0; p < img.length; p += 4, q++) {
      gray[q] = img[p] * 0.299 + img[p + 1] * 0.587 + img[p + 2] * 0.114;
    }
    frames.push(gray);
    times.push(t);
    const dist = Math.abs(t - calibration.frameTime);
    if (dist < bestAnchorDist) {
      bestAnchorDist = dist;
      anchorIdx = i;
    }
    if (onProgress) onProgress(((i + 1) / frameCount) * 0.72);
  }

  const initCx = Math.round(calibration.centerX * (w - 1));
  const initCy = Math.round((1.0 - calibration.centerY) * (h - 1));
  const halfSize = Math.max(7, Math.min(22, Math.round(Math.min(calibration.normWidth * w, calibration.normHeight * h) * 0.48)));
  const tpl = extractTemplate(frames[anchorIdx], w, h, initCx, initCy, halfSize);

  const xsRaw = new Array(frameCount);
  const ysRaw = new Array(frameCount);
  const confs = new Array(frameCount);
  xsRaw[anchorIdx] = calibration.centerX;
  ysRaw[anchorIdx] = calibration.centerY;
  confs[anchorIdx] = 1.0;

  const searchRadius = Math.max(8, Math.round(Math.max(w, h) * 0.065));

  let cx = initCx;
  let cy = initCy;
  for (let i = anchorIdx + 1; i < frameCount; i++) {
    const match = findBestZNCC(frames[i], w, h, tpl, halfSize, cx, cy, searchRadius, 0.012);
    if (match.score > 0.40) {
      cx = match.x;
      cy = match.y;
    }
    xsRaw[i] = cx / (w - 1);
    ysRaw[i] = 1.0 - cy / (h - 1);
    confs[i] = Math.max(0, match.score);
  }
  if (onProgress) onProgress(0.86);

  cx = initCx;
  cy = initCy;
  for (let i = anchorIdx - 1; i >= 0; i--) {
    const match = findBestZNCC(frames[i], w, h, tpl, halfSize, cx, cy, searchRadius, 0.012);
    if (match.score > 0.40) {
      cx = match.x;
      cy = match.y;
    }
    xsRaw[i] = cx / (w - 1);
    ysRaw[i] = 1.0 - cy / (h - 1);
    confs[i] = Math.max(0, match.score);
  }

  const xsClean = median3Filter(xsRaw);
  const ysClean = median3Filter(ysRaw);
  const tracked = times.map((t, i) => ({
    time: t,
    x: xsClean[i],
    y: ysClean[i],
    smoothY: ysClean[i],
    velocityNormY: 0,
    confidence: confs[i],
  }));

  const enriched = enrichTrackPoints(tracked, sampleFPS);
  const reps = detectReps(enriched, liftTypeId, duration);
  const idx = primaryRepIndex(reps);
  if (onProgress) onProgress(1.0);

  return {
    points: enriched,
    detectedReps: reps,
    selectedRepIndex: idx,
    markers: reps[idx].markers,
    trackingSource: 'plateTracked',
    hasReliableBarTrack: true,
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
