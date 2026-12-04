/**
 * RepCompare Core Biomechanics, Tracking & Synchronization Engine (100% On-Device)
 *
 * Mirrors the native Swift engine:
 * - Zero-phase quadratic Savitzky-Golay smoothing & VFR-safe local regression velocity
 * - Automatic multi-rep detection (eccentric-first with paused-bottom skip + concentric-first)
 * - 5 temporal alignment modes (Concentric 1x, Rep Start 1x, Lockout 1x, Phase 0-100%, Manual)
 * - Metric velocity (m/s), sticking-point min velocity, and RPE / anchored ΔRPE estimation
 * - Zero-tap foreground motion tracker + 1-tap 450mm ZNCC plate template tracker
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
  const smoothHalf = Math.max(2, Math.min(8, Math.round(sampleFPS * 0.12)));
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

// MARK: - Rep Detection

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

    let peakUpIdx = bIdx;
    let peakUpVel = 0;
    for (let j = bIdx; j <= nextBound; j++) {
      if (vys[j] > peakUpVel) {
        peakUpVel = vys[j];
        peakUpIdx = j;
      }
    }

    let peakDownIdx = bIdx;
    let peakDownSpeed = 0;
    for (let j = prevBound; j <= bIdx; j++) {
      if (-vys[j] > peakDownSpeed) {
        peakDownSpeed = -vys[j];
        peakDownIdx = j;
      }
    }

    const bottomY = ys[bIdx];
    let postPeakY = bottomY + item.prominence;
    for (let j = bIdx; j <= nextBound; j++) if (ys[j] > postPeakY) postPeakY = ys[j];
    const conSpan = Math.max(0.01, postPeakY - bottomY);
    const onsetThresh = Math.max(peakUpVel * 0.08, 0.012);

    let onsetIdx = bIdx;
    if (peakUpIdx > bIdx) {
      let j = peakUpIdx;
      while (j > bIdx) {
        const nearBottom = ys[j] - bottomY <= conSpan * 0.09;
        if ((vys[j] <= onsetThresh && nearBottom) || vys[j] <= 0) {
          onsetIdx = j;
          break;
        }
        j--;
      }
    }

    let concentricOnset = times[onsetIdx];
    if (onsetIdx + 1 < n && vys[onsetIdx] <= 0 && vys[onsetIdx + 1] > 0) {
      concentricOnset = interpolatedCrossingTime(times, vys, onsetIdx, onsetIdx + 1, 0);
    } else if (onsetIdx + 1 < n && vys[onsetIdx] < onsetThresh && vys[onsetIdx + 1] >= onsetThresh) {
      concentricOnset = interpolatedCrossingTime(times, vys, onsetIdx, onsetIdx + 1, onsetThresh * 0.5);
    }

    let prePeakY = bottomY + item.prominence;
    for (let j = prevBound; j <= bIdx; j++) if (ys[j] > prePeakY) prePeakY = ys[j];
    const eccSpan = Math.max(0.01, prePeakY - bottomY);
    const startThresh = Math.max(peakDownSpeed * 0.08, 0.012);
    let startIdx = prevBound;
    if (peakDownIdx > prevBound) {
      let j = peakDownIdx;
      while (j > prevBound) {
        if (prePeakY - ys[j] <= eccSpan * 0.09 && -vys[j] <= startThresh) {
          startIdx = j;
          break;
        }
        j--;
      }
    }
    const repStart = Math.min(times[startIdx], concentricOnset - 0.08);

    const lockThresh = Math.max(peakUpVel * 0.08, 0.012);
    let bestTopIdx = peakUpIdx;
    for (let j = peakUpIdx; j <= nextBound; j++) {
      if (ys[j] > ys[bestTopIdx]) bestTopIdx = j;
    }
    let lockoutIdx = bestTopIdx;
    for (let j = peakUpIdx; j <= bestTopIdx; j++) {
      if (ys[bestTopIdx] - ys[j] <= conSpan * 0.05 && vys[j] <= lockThresh) {
        lockoutIdx = j;
        break;
      }
    }
    const lockout = Math.max(times[lockoutIdx], concentricOnset + 0.12);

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
    let j = peakUpIdx;
    while (j > floorIdx) {
      if (((ys[j] - floorY) <= rise * 0.07 && vys[j] <= liftThresh) || vys[j] <= 0) {
        onsetIdx = j;
        break;
      }
      j--;
    }

    let concentricOnset = times[onsetIdx];
    if (onsetIdx + 1 < n && vys[onsetIdx] < liftThresh && vys[onsetIdx + 1] >= liftThresh) {
      concentricOnset = interpolatedCrossingTime(times, vys, onsetIdx, onsetIdx + 1, liftThresh * 0.6);
    }

    const lockThresh = Math.max(peakUpVel * 0.08, 0.012);
    let lockoutIdx = peakIdx;
    for (let k = peakUpIdx; k <= peakIdx; k++) {
      if (ys[peakIdx] - ys[k] <= rise * 0.05 && vys[k] <= lockThresh) {
        lockoutIdx = k;
        break;
      }
    }

    const repStart = Math.max(0, concentricOnset - 0.15);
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

// MARK: - Alignment Engine (5 Modes)

export function buildTimeline(clipA, clipB, mode, liftTypeId, manualOffsetB = 0, preRoll = 0.45, postRoll = 0.45) {
  const lift = LIFT_TYPES[liftTypeId] || LIFT_TYPES.squat;
  const mA = clipA.markers;
  const mB = clipB.markers;
  const eccA = Math.max(0, mA.concentricOnset - mA.repStart);
  const eccB = Math.max(0, mB.concentricOnset - mB.repStart);
  const conA = Math.max(0.05, mA.lockout - mA.concentricOnset);
  const conB = Math.max(0.05, mB.lockout - mB.concentricOnset);

  let timeline;
  if (mode === 'phaseNormalized') {
    const hasEcc = !lift.isConcentricFirst && eccA >= 0.08 && eccB >= 0.08;
    const startPtA = hasEcc ? mA.repStart : mA.concentricOnset;
    const startPtB = hasEcc ? mB.repStart : mB.concentricOnset;
    const effPre = Math.min(preRoll, Math.max(startPtA, startPtB));
    const effPost = Math.min(postRoll, Math.max(clipA.duration - mA.lockout, clipB.duration - mB.lockout));
    const normEcc = hasEcc ? Math.max(0.35, 0.5 * (eccA + eccB)) : 0;
    const normCon = Math.max(0.35, 0.5 * (conA + conB));
    const phaseStart = effPre;
    const phaseMid = phaseStart + normEcc;
    const phaseEnd = phaseMid + normCon;
    timeline = {
      mode,
      liftTypeId,
      hasEcc,
      duration: Math.max(0.4, phaseEnd + effPost),
      syncAnchorMasterTime: hasEcc ? phaseMid : phaseStart,
      phaseStartMaster: phaseStart,
      phaseMidMaster: phaseMid,
      phaseEndMaster: phaseEnd,
      anchorA: mA.concentricOnset,
      anchorB: mB.concentricOnset,
      clipA,
      clipB,
      eccA,
      eccB,
      conA,
      conB,
    };
  } else {
    let anchorA = mA.concentricOnset;
    let anchorB = mB.concentricOnset;
    if (mode === 'repStart') {
      anchorA = mA.repStart;
      anchorB = mB.repStart;
    } else if (mode === 'lockout') {
      anchorA = mA.lockout;
      anchorB = mB.lockout;
    } else if (mode === 'manual') {
      anchorA = mA.concentricOnset;
      anchorB = Math.max(0, Math.min(clipB.duration, mB.concentricOnset + manualOffsetB));
    }

    const winStartA = Math.max(0, mA.repStart - preRoll);
    const winEndA = Math.min(clipA.duration, mA.lockout + postRoll);
    const winStartB = Math.max(0, mB.repStart - preRoll);
    const winEndB = Math.min(clipB.duration, mB.lockout + postRoll);

    const before = Math.max(0.15, anchorA - winStartA, anchorB - winStartB);
    const after = Math.max(0.15, winEndA - anchorA, winEndB - anchorB);
    timeline = {
      mode,
      liftTypeId,
      hasEcc: false,
      duration: before + after,
      syncAnchorMasterTime: before,
      phaseStartMaster: 0,
      phaseMidMaster: before,
      phaseEndMaster: before + after,
      anchorA,
      anchorB,
      clipA,
      clipB,
      eccA,
      eccB,
      conA,
      conB,
    };
  }

  timeline.sample = (masterTime) => sampleTimeline(timeline, masterTime);
  return timeline;
}

function sampleTimeline(tl, masterTime) {
  const m = Math.max(0, Math.min(tl.duration, masterTime));
  const { clipA, clipB, eccA, eccB, conA, conB } = tl;
  const mA = clipA.markers;
  const mB = clipB.markers;

  let rawA, rawB, rateA, rateB;
  let phaseProgress = null;

  if (tl.mode !== 'phaseNormalized') {
    const delta = m - tl.syncAnchorMasterTime;
    rawA = tl.anchorA + delta;
    rawB = tl.anchorB + delta;
    rateA = rawA >= 0 && rawA < clipA.duration ? 1.0 : 0.0;
    rateB = rawB >= 0 && rawB < clipB.duration ? 1.0 : 0.0;
  } else {
    if (m < tl.phaseStartMaster) {
      const dt = tl.phaseStartMaster - m;
      const sA = tl.hasEcc ? mA.repStart : mA.concentricOnset;
      const sB = tl.hasEcc ? mB.repStart : mB.concentricOnset;
      rawA = sA - dt;
      rawB = sB - dt;
      rateA = 1.0;
      rateB = 1.0;
      phaseProgress = 0;
    } else if (tl.hasEcc && m < tl.phaseMidMaster) {
      const seg = Math.max(0.05, tl.phaseMidMaster - tl.phaseStartMaster);
      const u = (m - tl.phaseStartMaster) / seg;
      rawA = mA.repStart + u * eccA;
      rawB = mB.repStart + u * eccB;
      rateA = eccA / seg;
      rateB = eccB / seg;
      phaseProgress = u * 0.5;
    } else if (m <= tl.phaseEndMaster) {
      const segStart = tl.hasEcc ? tl.phaseMidMaster : tl.phaseStartMaster;
      const seg = Math.max(0.05, tl.phaseEndMaster - segStart);
      const u = (m - segStart) / seg;
      rawA = mA.concentricOnset + u * conA;
      rawB = mB.concentricOnset + u * conB;
      rateA = conA / seg;
      rateB = conB / seg;
      phaseProgress = tl.hasEcc ? 0.5 + u * 0.5 : u;
    } else {
      const dt = m - tl.phaseEndMaster;
      rawA = mA.lockout + dt;
      rawB = mB.lockout + dt;
      rateA = 1.0;
      rateB = 1.0;
      phaseProgress = 1.0;
    }
    if (rawA < 0 || rawA >= clipA.duration) rateA = 0;
    if (rawB < 0 || rawB >= clipB.duration) rateB = 0;
  }

  const timeA = Math.max(0, Math.min(clipA.duration, rawA));
  const timeB = Math.max(0, Math.min(clipB.duration, rawB));

  const concentricElapsedA = timeA >= mA.concentricOnset - 1e-4 ? Math.min(conA, Math.max(0, timeA - mA.concentricOnset)) : null;
  const concentricElapsedB = timeB >= mB.concentricOnset - 1e-4 ? Math.min(conB, Math.max(0, timeB - mB.concentricOnset)) : null;

  return {
    masterTime: m,
    timeA,
    timeB,
    concentricElapsedA,
    concentricElapsedB,
    isAFinished: timeA >= mA.lockout - 1e-3,
    isBFinished: timeB >= mB.lockout - 1e-3,
    phaseProgress,
    relativeRateA: rateA,
    relativeRateB: rateB,
  };
}

// MARK: - Velocity & RPE Estimator

export function computeClipMetrics(clip, liftTypeId) {
  const lift = LIFT_TYPES[liftTypeId] || LIFT_TYPES.squat;
  const m = clip.markers;
  const ecc = Math.max(0, m.concentricOnset - m.repStart);
  const con = Math.max(0.05, m.lockout - m.concentricOnset);
  const total = Math.max(0.05, m.lockout - m.repStart);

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
    const t = m.concentricOnset + (i / steps) * con;
    const pt = interpolatePoint(clip.points, t);
    if (pt) vels.push(pt.velocityNormY * scale);
  }

  const startY = interpolatePoint(clip.points, m.concentricOnset)?.smoothY ?? 0;
  const endY = interpolatePoint(clip.points, m.lockout)?.smoothY ?? startY;
  const disp = Math.max(0, (endY - startY) * scale);
  const posV = vels.map((v) => Math.max(0, v));
  const intMean = posV.length ? posV.reduce((a, b) => a + b, 0) / posV.length : 0;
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

// MARK: - In-Browser Video Frame Decoding & Tracking (iOS Safari Safe!)

export function seekVideoOnce(video, targetTime, timeoutMs = 1200) {
  return new Promise((resolve) => {
    const clamped = Math.max(0, Math.min(Math.max(0, (video.duration || 0) - 0.01), targetTime));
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
 * Zero-tap instant motion-centroid analyzer.
 * Decodes ~48-84 low-res grayscale frames directly on-device, subtracts the static gym background,
 * and computes the vertical trajectory of the lifter + barbell with zero external downloads.
 */
export async function analyzeVideoAuto(video, liftTypeId, onProgress) {
  const duration = Math.max(0.2, video.duration || 1);
  const sampleFPS = Math.min(18, Math.max(10, 72 / duration));
  const frameCount = Math.max(24, Math.min(96, Math.round(duration * sampleFPS)));

  const w = 112;
  const h = 112;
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
    const gray = new Uint8Array(w * h);
    for (let p = 0, q = 0; p < img.length; p += 4, q++) {
      gray[q] = (img[p] * 77 + img[p + 1] * 150 + img[p + 2] * 29) >> 8;
    }
    frames.push(gray);
    times.push(t);
    if (onProgress) onProgress((i + 1) / (frameCount + 4));
  }

  // Temporal mean background (cleanly separates moving lifter/bar from static rack/walls)
  const bg = new Float32Array(w * h);
  for (let f = 0; f < frames.length; f++) {
    const fr = frames[f];
    for (let k = 0; k < bg.length; k++) bg[k] += fr[k];
  }
  const invN = 1 / frames.length;
  for (let k = 0; k < bg.length; k++) bg[k] *= invN;

  // Compute temporal variance per pixel to isolate active lifter ROI (ignoring static clutter)
  const variance = new Float32Array(w * h);
  for (let f = 0; f < frames.length; f++) {
    const fr = frames[f];
    for (let k = 0; k < bg.length; k++) {
      const d = fr[k] - bg[k];
      variance[k] += d * d;
    }
  }
  let maxVar = 1;
  for (let k = 0; k < variance.length; k++) {
    variance[k] *= invN;
    if (variance[k] > maxVar) maxVar = variance[k];
  }
  const activeVarThresh = maxVar * 0.08;

  // Compute foreground center of mass (x, y) per frame in upward-positive [0, 1] coords
  const rawPoints = [];
  for (let f = 0; f < frames.length; f++) {
    const fr = frames[f];
    let sumX = 0;
    let sumY = 0;
    let sumW = 0;

    for (let y = 0; y < h; y++) {
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const k = rowOff + x;
        if (variance[k] < activeVarThresh) continue;
        const diff = Math.abs(fr[k] - bg[k]);
        if (diff > 14) {
          const weight = (diff - 14) * (diff - 14);
          sumX += (x / (w - 1)) * weight;
          sumY += (1.0 - y / (h - 1)) * weight; // upward-positive!
          sumW += weight;
        }
      }
    }

    const prev = rawPoints[rawPoints.length - 1];
    const cx = sumW > 100 ? sumX / sumW : (prev ? prev.x : 0.5);
    const cy = sumW > 100 ? sumY / sumW : (prev ? prev.y : 0.5);
    rawPoints.push({
      time: times[f],
      x: cx,
      y: cy,
      smoothY: cy,
      velocityNormY: 0,
      confidence: sumW > 100 ? 0.85 : 0.2,
    });
  }

  const enriched = enrichTrackPoints(rawPoints, sampleFPS);
  const reps = detectReps(enriched, liftTypeId, duration);
  const idx = primaryRepIndex(reps);
  if (onProgress) onProgress(1);

  return {
    points: enriched,
    detectedReps: reps,
    selectedRepIndex: idx,
    markers: reps[idx].markers,
    trackingSource: 'autoMotion',
  };
}

/**
 * 1-Tap 450mm Plate ZNCC Template Tracker (Zero-mean Normalized Cross-Correlation).
 * Tracks the calibrated barbell plate forward and backward from `cal.frameTime`
 * to deliver true bar path, metric m/s velocity, sticking point, and RPE.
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

  // Decode frames once into compact grayscale buffers (~30 KB each -> < 4 MB total!)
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

  // Extract template around calibrated plate center (converted to top-left canvas pixels)
  const initCx = Math.round(calibration.centerX * (w - 1));
  const initCy = Math.round((1.0 - calibration.centerY) * (h - 1));
  const halfSize = Math.max(7, Math.min(22, Math.round(Math.min(calibration.normWidth * w, calibration.normHeight * h) * 0.48)));
  const tpl = extractTemplate(frames[anchorIdx], w, h, initCx, initCy, halfSize);

  const tracked = new Array(frameCount);
  tracked[anchorIdx] = {
    time: times[anchorIdx],
    x: calibration.centerX,
    y: calibration.centerY,
    smoothY: calibration.centerY,
    velocityNormY: 0,
    confidence: 1.0,
  };

  const searchRadius = Math.max(12, Math.round(Math.max(w, h) * 0.11));

  // Track forward from anchorIdx
  let cx = initCx;
  let cy = initCy;
  for (let i = anchorIdx + 1; i < frameCount; i++) {
    const match = findBestZNCC(frames[i], w, h, tpl, halfSize, cx, cy, searchRadius);
    if (match.score > 0.35) {
      cx = match.x;
      cy = match.y;
    }
    tracked[i] = {
      time: times[i],
      x: cx / (w - 1),
      y: 1.0 - cy / (h - 1),
      smoothY: 1.0 - cy / (h - 1),
      velocityNormY: 0,
      confidence: Math.max(0, match.score),
    };
  }
  if (onProgress) onProgress(0.86);

  // Track backward from anchorIdx
  cx = initCx;
  cy = initCy;
  for (let i = anchorIdx - 1; i >= 0; i--) {
    const match = findBestZNCC(frames[i], w, h, tpl, halfSize, cx, cy, searchRadius);
    if (match.score > 0.35) {
      cx = match.x;
      cy = match.y;
    }
    tracked[i] = {
      time: times[i],
      x: cx / (w - 1),
      y: 1.0 - cy / (h - 1),
      smoothY: 1.0 - cy / (h - 1),
      velocityNormY: 0,
      confidence: Math.max(0, match.score),
    };
  }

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

function findBestZNCC(gray, w, h, tpl, r, prevX, prevY, searchR) {
  const xMin = Math.max(r, prevX - searchR);
  const xMax = Math.min(w - 1 - r, prevX + searchR);
  const yMin = Math.max(r, prevY - searchR);
  const yMax = Math.min(h - 1 - r, prevY + searchR);

  let bestScore = -2;
  let bestX = prevX;
  let bestY = prevY;
  const tVals = tpl.vals;
  const tNorm = tpl.norm;
  const count = tVals.length;

  // Coarse 2px pass then 1px refinement around winner for high speed on mobile
  for (let cy = yMin; cy <= yMax; cy += 2) {
    for (let cx = xMin; cx <= xMax; cx += 2) {
      const score = scoreZNCC(gray, w, cx, cy, r, tVals, tNorm, count);
      if (score > bestScore) {
        bestScore = score;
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
      const score = scoreZNCC(gray, w, cx, cy, r, tVals, tNorm, count);
      if (score > bestScore) {
        bestScore = score;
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
