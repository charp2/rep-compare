/**
 * RepCompare Flight-Recorder Telemetry & Eval Bundle Engine
 *
 * Architecture:
 *  1. Always-on on-device flight recorder (IndexedDB ring buffer of last 30 comparisons, with
 *     in-memory fallback for strict private browsing): automatically logs complete diagnostic
 *     traces — SHA-256 + 320-bit upright perceptual video hashes (`vph1`), full kinematic bar &
 *     optical-flow trajectories, plate-ellipse calibration, Cloud Vision output, RPE/e1RM comparison
 *     metrics, and compact 20-tile timestamped storyboards — on every comparison with zero UI friction.
 *  2. Non-blocking background Cloud Sync: streams runs & user-flagged issues to either
 *     (a) private GitHub repo `charp2/rep-compare-telemetry` via fine-grained PAT stored strictly
 *         in device `localStorage`, or
 *     (b) a stateless Cloudflare Worker ingest endpoint (`telemetry-worker/worker.js`) for public
 *         anonymous traction.
 *  3. Self-contained `.repcompare-eval.json` bundle export for 1-tap iOS Share / offline handoff
 *     directly into `node scripts/evals.mjs promote`.
 */

export const APP_VERSION = 'v18';
export const TELEMETRY_SCHEMA_VERSION = 1;
export const DEFAULT_TELEMETRY_REPO = 'charp2/rep-compare-telemetry';
export const DEFAULT_TELEMETRY_ENDPOINT = '';

const DB_NAME = 'rc_telemetry_db';
const DB_VERSION = 1;
const STORE_NAME = 'runs';
const MAX_LOCAL_RUNS = 30;

const STORAGE_GH_TOKEN = 'rc_telemetry_gh_token';
const STORAGE_GH_REPO = 'rc_telemetry_gh_repo';
const STORAGE_ENDPOINT = 'rc_telemetry_endpoint';

export const FLAG_REASONS = [
  { id: 'rep_start', label: 'Start / lift-off off' },
  { id: 'lockout', label: 'Lockout off' },
  { id: 'wrong_rep', label: 'Wrong rep picked' },
  { id: 'speed_rpe', label: 'Bar speed / RPE off' },
  { id: 'rotation_crop', label: 'Rotation / crop' },
  { id: 'load_e1rm', label: 'Plate load / e1RM' },
];

const r3 = (v) => (Number.isFinite(v) ? Math.round(v * 1e3) / 1e3 : null);
const r4 = (v) => (Number.isFinite(v) ? Math.round(v * 1e4) / 1e4 : null);
const r5 = (v) => (Number.isFinite(v) ? Math.round(v * 1e5) / 1e5 : null);
const r6 = (v) => (Number.isFinite(v) ? Math.round(v * 1e6) / 1e6 : null);

// MARK: - Cryptographic File SHA-256 & Signal Packing

export async function computeFileSha256(file) {
  try {
    if (!file || typeof file.arrayBuffer !== 'function' || !globalThis.crypto?.subtle) return null;
    const buf = await file.arrayBuffer();
    const digest = await globalThis.crypto.subtle.digest('SHA-256', buf);
    const bytes = new Uint8Array(digest);
    let hex = '';
    for (let i = 0; i < bytes.length; i++) hex += bytes[i].toString(16).padStart(2, '0');
    return hex;
  } catch {
    return null;
  }
}

/**
 * Packs kinematic track points into compact 6-element tuples `[t, x, y, smoothY, velY, conf]`
 * (~25 KB per comparison pair while remaining 100% deterministically replayable in `engine.js`).
 */
export function packPoints(points) {
  if (!Array.isArray(points)) return [];
  return points.map((p) => [
    r5(p.time) ?? 0,
    r6(p.x) ?? 0.5,
    r6(p.y) ?? 0,
    r6(p.smoothY) ?? 0,
    r6(p.velocityNormY) ?? 0,
    r4(p.confidence ?? 0.8) ?? 0.8,
  ]);
}

export function unpackPoints(packed) {
  if (!Array.isArray(packed)) return [];
  return packed.map((item) => {
    if (Array.isArray(item)) {
      return {
        time: Number(item[0]) || 0,
        x: Number(item[1]) || 0.5,
        y: Number(item[2]) || 0,
        smoothY: Number(item[3]) || 0,
        velocityNormY: Number(item[4]) || 0,
        confidence: item[5] != null ? Number(item[5]) : 0.8,
      };
    }
    return { ...item };
  });
}

export function generateRunId(now = new Date()) {
  const iso = now.toISOString(); // YYYY-MM-DDTHH:MM:SS.sssZ
  const day = iso.slice(0, 10).replace(/-/g, '');
  const hms = iso.slice(11, 19).replace(/:/g, '');
  const rand = Math.floor(Math.random() * 0x10000).toString(16).padStart(4, '0');
  return `rc_${day}_${hms}_${rand}`;
}

function dateKeyFromIso(iso) {
  return typeof iso === 'string' && iso.length >= 10 ? iso.slice(0, 10) : new Date().toISOString().slice(0, 10);
}

// MARK: - Cloud Sink Configuration (Device LocalStorage Only)

export function getTelemetryConfig() {
  try {
    const ghToken = (localStorage.getItem(STORAGE_GH_TOKEN) || '').trim();
    const ghRepo = (localStorage.getItem(STORAGE_GH_REPO) || DEFAULT_TELEMETRY_REPO).trim() || DEFAULT_TELEMETRY_REPO;
    const endpoint = (localStorage.getItem(STORAGE_ENDPOINT) || DEFAULT_TELEMETRY_ENDPOINT).trim();
    return { ghToken, ghRepo, endpoint };
  } catch {
    return { ghToken: '', ghRepo: DEFAULT_TELEMETRY_REPO, endpoint: DEFAULT_TELEMETRY_ENDPOINT };
  }
}

export function setTelemetryConfig({ ghToken, ghRepo, endpoint } = {}) {
  try {
    if (ghToken !== undefined) {
      const t = String(ghToken || '').trim();
      if (t) localStorage.setItem(STORAGE_GH_TOKEN, t);
      else localStorage.removeItem(STORAGE_GH_TOKEN);
    }
    if (ghRepo !== undefined) {
      const r = String(ghRepo || '').trim();
      if (r && r !== DEFAULT_TELEMETRY_REPO) localStorage.setItem(STORAGE_GH_REPO, r);
      else localStorage.removeItem(STORAGE_GH_REPO);
    }
    if (endpoint !== undefined) {
      const e = String(endpoint || '').trim();
      if (e) localStorage.setItem(STORAGE_ENDPOINT, e);
      else localStorage.removeItem(STORAGE_ENDPOINT);
    }
  } catch { /* ignore private-mode storage restrictions */ }
  notifyListeners();
}

export function hasCloudTelemetrySink(cfg = getTelemetryConfig()) {
  return Boolean((cfg.ghToken && /^[\w.-]+\/[\w.-]+$/.test(cfg.ghRepo)) || cfg.endpoint);
}

// MARK: - Diagnostic Trace Construction

function cleanMetrics(m) {
  if (!m) return null;
  return {
    eccentricDuration: r4(m.eccentricDuration),
    concentricDuration: r4(m.concentricDuration),
    coreConcentricDuration: r4(m.coreConcentricDuration),
    tailCreepWeight: r4(m.tailCreepWeight),
    speedMultiplier: r5(m.speedMultiplier),
    totalDuration: r4(m.totalDuration),
    displacementNorm: r5(m.displacementNorm),
    displacementPlates: r5(m.displacementPlates),
    meanVelocityPlates: r5(m.meanVelocityPlates),
    plateUnitsPerNormY: r5(m.plateUnitsPerNormY),
    metersPerNormY: r5(m.metersPerNormY),
    calibrationMethod: m.calibrationMethod || null,
    meanConcentricVelocity: r5(m.meanConcentricVelocity),
    romNormalizedVelocity: r5(m.romNormalizedVelocity),
    peakConcentricVelocity: r5(m.peakConcentricVelocity),
    minStickingVelocity: r5(m.minStickingVelocity),
    displacementMeters: r5(m.displacementMeters),
    estimatedRPE: r3(m.estimatedRPE),
    isMetricCalibrated: Boolean(m.isMetricCalibrated),
    profileId: m.profile?.id || null,
  };
}

function cleanLoad(load) {
  if (!load) return null;
  return {
    status: load.status || null,
    source: load.source || null,
    kg: r3(load.kg),
    unit: load.unit || null,
    confidence: r3(load.confidence),
    summary: load.summary || null,
    model: load.model || null,
    plateStyle: load.plateStyle || null,
    sleeveFillPct: r3(load.sleeveFillPct),
    sliceAudit: load.sliceAudit || null,
    propagated: Boolean(load.propagated),
    message: load.message || null,
  };
}

function buildClipTrace(clip) {
  if (!clip) return null;
  const f = clip.file;
  const flow = clip.flowPoints || clip.debugSignal?.flow || clip.points || [];
  const pts = clip.points || [];
  const sameSignal = pts === flow;
  const sampleFPS = clip.sampleFPS || (flow.length > 1 ? (flow.length - 1) / Math.max(0.2, clip.duration || 1) : 20);

  return {
    slot: clip.slot || null,
    fingerprint: {
      sha256: clip.sha256 || null,
      pHash: clip.perceptualHash || null,
      fileName: f?.name || null,
      fileSize: Number.isFinite(f?.size) ? f.size : null,
      fileType: f?.type || null,
      fileLastModified: Number.isFinite(f?.lastModified) ? f.lastModified : null,
      duration: r4(clip.duration),
      rawWidth: clip.rawVideoWidth || null,
      rawHeight: clip.rawVideoHeight || null,
      uprightWidth: clip.videoWidth || null,
      uprightHeight: clip.videoHeight || null,
      rotation: clip.rotation ?? 0,
      rotationSource: clip.rotationSource || 'auto',
    },
    analysis: {
      motionPattern: clip.motionPattern || null,
      liftType: clip.liftType || null,
      visionApplied: Boolean(clip.visionApplied),
      trackingSource: clip.trackingSource || (clip.hasReliableBarTrack ? 'autoBar' : 'autoFlow'),
      repSignalSource: clip.debugSignal?.source || (clip.hasReliableBarTrack ? 'rigid' : 'flow'),
      hasReliableBarTrack: Boolean(clip.hasReliableBarTrack),
      sampleFPS: r3(sampleFPS),
      frameCount: flow.length,
      orientation: clip.orientation ? JSON.parse(JSON.stringify(clip.orientation)) : null,
      rigidDiagnostics: clip.rigidDiagnostics ? JSON.parse(JSON.stringify(clip.rigidDiagnostics)) : null,
      poseScale: clip.pose?.poseScale ? JSON.parse(JSON.stringify(clip.pose.poseScale)) : null,
      stanceWidthRatio: r3(clip.pose?.stanceWidthRatio),
      selectedRepIndex: clip.selectedRepIndex ?? 0,
      markers: clip.markers ? {
        repStart: r4(clip.markers.repStart),
        concentricOnset: r4(clip.markers.concentricOnset),
        lockout: r4(clip.markers.lockout),
      } : null,
      detectedReps: Array.isArray(clip.detectedReps)
        ? clip.detectedReps.map((rep, idx) => ({
            index: rep.index ?? idx,
            title: rep.title || `Rep ${idx + 1}`,
            prominence: r5(rep.prominence),
            source: rep.source || 'kinematics',
            markers: {
              repStart: r4(rep.markers?.repStart),
              concentricOnset: r4(rep.markers?.concentricOnset),
              lockout: r4(rep.markers?.lockout),
            },
            roi: rep.roi ? {
              x0: r4(rep.roi.x0),
              y0: r4(rep.roi.y0),
              x1: r4(rep.roi.x1),
              y1: r4(rep.roi.y1),
            } : null,
          }))
        : [],
      plateCalibration: clip.plateCalibration ? JSON.parse(JSON.stringify(clip.plateCalibration)) : null,
      plateFailReason: clip.plateFailReason || null,
      timings: clip.timings ? { ...clip.timings } : null,
    },
    visionReading: clip.visionReading ? JSON.parse(JSON.stringify(clip.visionReading)) : null,
    load: cleanLoad(clip.load),
    signals: {
      sampleFPS: r4(sampleFPS),
      flowPoints: packPoints(flow),
      points: sameSignal ? 'same_as_flow' : packPoints(pts),
    },
  };
}

function readEnvironmentInfo(cloudVisionEnabled) {
  if (typeof window === 'undefined') {
    return { viewport: null, dpr: 1, standalone: false, cloudVisionEnabled: Boolean(cloudVisionEnabled), ua: 'node' };
  }
  const standalone = Boolean(
    window.matchMedia?.('(display-mode: standalone)')?.matches || window.navigator?.standalone === true
  );
  return {
    viewport: [window.innerWidth || 0, window.innerHeight || 0],
    dpr: r3(window.devicePixelRatio || 1),
    standalone,
    cloudVisionEnabled: Boolean(cloudVisionEnabled),
    ua: String(navigator?.userAgent || '').slice(0, 180),
  };
}

export function buildComparisonTrace({
  runId,
  createdAt,
  updatedAt = new Date().toISOString(),
  state,
  cmp,
  unit = 'lb',
  e1rmA = null,
  e1rmB = null,
  cloudVisionEnabled = false,
  existingFlag = null,
}) {
  const clipA = state?.clipA;
  const clipB = state?.clipB;
  const sameVideo = Boolean(clipA && clipB && clipA.objectUrl && clipA.objectUrl === clipB.objectUrl);

  return {
    schemaVersion: TELEMETRY_SCHEMA_VERSION,
    runId,
    createdAt,
    updatedAt,
    appVersion: APP_VERSION,
    env: readEnvironmentInfo(cloudVisionEnabled),
    sameVideo,
    ui: {
      mode: state?.mode || 'concentricOnset',
      layout: state?.layout || 'split',
      panesKind: state?.panes?.kind || null,
      anchorRPE: state?.anchorRPE ?? null,
    },
    clipA: buildClipTrace(clipA),
    clipB: buildClipTrace(clipB),
    comparison: cmp ? {
      profileId: cmp.profile?.id || null,
      profileLabel: cmp.profile?.label || null,
      bothMetric: Boolean(cmp.bothMetric),
      sharedPlateDiameterMeters: r4(cmp.sharedPlateDiameterMeters),
      relativeSpeedBasis: cmp.relativeSpeedBasis || null,
      relativeSpeedRatio: r5(cmp.relativeSpeedRatio),
      relativeSpeedChangePct: r3(cmp.relativeSpeedChangePct),
      effortSpeedRatio: r5(cmp.effortSpeedRatio),
      effortSpeedChangePct: r3(cmp.effortSpeedChangePct),
      romDiffPct: r3(cmp.romDiffPct),
      concentricDurationDelta: r4(cmp.concentricDurationDelta),
      durationSpeedChangePct: r3(cmp.durationSpeedChangePct),
      meanVelocityDelta: r5(cmp.meanVelocityDelta),
      rawRPEA: r3(cmp.rawRPEA),
      rawRPEB: r3(cmp.rawRPEB),
      appliedOffset: r3(cmp.appliedOffset),
      resolvedRPEA: r3(cmp.resolvedRPEA),
      resolvedRPEB: r3(cmp.resolvedRPEB),
      deltaRPE: r3(cmp.deltaRPE),
      isAnchored: Boolean(cmp.isAnchored),
      isPersonalized: Boolean(cmp.isPersonalized),
      displayUnit: unit,
      e1rmA,
      e1rmB,
      metricsA: cleanMetrics(cmp.metricsA),
      metricsB: cleanMetrics(cmp.metricsB),
    } : null,
    storyboardsMeta: {
      hasA: Boolean(clipA?.visionPayload?.images?.[0]),
      hasB: Boolean(!sameVideo && clipB?.visionPayload?.images?.[0]),
      tileCountA: clipA?.visionPayload?.tileCount || 0,
      tileCountB: clipB?.visionPayload?.tileCount || 0,
    },
    flag: existingFlag || null,
  };
}

// MARK: - IndexedDB Store (with In-Memory Fallback)

const memStore = new Map();
let dbPromise = null;

function openTelemetryDB() {
  if (dbPromise) return dbPromise;
  if (typeof indexedDB === 'undefined') {
    dbPromise = Promise.resolve(null);
    return dbPromise;
  }
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          const store = db.createObjectStore(STORE_NAME, { keyPath: 'runId' });
          store.createIndex('createdAtMs', 'createdAtMs', { unique: false });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

async function dbGet(runId) {
  if (!runId) return null;
  const db = await openTelemetryDB();
  if (!db) return memStore.get(runId) || null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(runId);
      req.onsuccess = () => resolve(req.result || memStore.get(runId) || null);
      req.onerror = () => resolve(memStore.get(runId) || null);
    } catch {
      resolve(memStore.get(runId) || null);
    }
  });
}

async function dbPut(record) {
  memStore.set(record.runId, record);
  if (memStore.size > MAX_LOCAL_RUNS + 8) {
    const oldest = [...memStore.values()].sort((a, b) => a.createdAtMs - b.createdAtMs)[0];
    if (oldest) memStore.delete(oldest.runId);
  }
  const db = await openTelemetryDB();
  if (!db) return;
  await new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

async function dbGetAll() {
  const db = await openTelemetryDB();
  if (!db) return [...memStore.values()].sort((a, b) => b.createdAtMs - a.createdAtMs);
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const list = Array.isArray(req.result) ? req.result : [...memStore.values()];
        list.sort((a, b) => b.createdAtMs - a.createdAtMs);
        resolve(list);
      };
      req.onerror = () => resolve([...memStore.values()].sort((a, b) => b.createdAtMs - a.createdAtMs));
    } catch {
      resolve([...memStore.values()].sort((a, b) => b.createdAtMs - a.createdAtMs));
    }
  });
}

async function pruneOldRuns() {
  const all = await dbGetAll();
  if (all.length <= MAX_LOCAL_RUNS) return;
  // Prefer keeping un-synced flagged runs if we ever exceed the 30-run local ring buffer.
  const removable = all
    .slice(MAX_LOCAL_RUNS)
    .filter((r) => !(r.trace?.flag && !(r.sync?.syncedRev >= r.sync?.rev)));
  const toDelete = removable.length ? removable : all.slice(MAX_LOCAL_RUNS + 5);
  const db = await openTelemetryDB();
  for (const rec of toDelete) {
    memStore.delete(rec.runId);
    if (db) {
      await new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, 'readwrite');
          tx.objectStore(STORE_NAME).delete(rec.runId);
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch { resolve(); }
      });
    }
  }
}

// MARK: - Listeners & Lifecycle

const listeners = new Set();
export function onTelemetryChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
function notifyListeners() {
  listeners.forEach((fn) => {
    try { fn(); } catch { /* ignore */ }
  });
}

const syncTimers = new Map();
const syncInFlight = new Map();

function scheduleCloudSync(runId, delayMs = 850) {
  if (!runId || !hasCloudTelemetrySink()) return;
  const prev = syncTimers.get(runId);
  if (prev) clearTimeout(prev);
  const timer = setTimeout(() => {
    syncTimers.delete(runId);
    syncRunToCloud(runId).catch(() => {});
  }, Math.max(0, delayMs));
  syncTimers.set(runId, timer);
}

/**
 * Records a new comparison run or updates an existing `runId` (when late Cloud Vision, manual
 * plate weight, rep picker change, or upright rotation updates the active comparison).
 */
export async function recordOrUpdateComparison({
  runId,
  state,
  cmp,
  unit = 'lb',
  e1rmA = null,
  e1rmB = null,
  cloudVisionEnabled = false,
  immediateSync = false,
}) {
  if (!state?.clipA || !state?.clipB) return null;
  const now = new Date();
  const nowIso = now.toISOString();
  const id = runId || generateRunId(now);
  const existing = await dbGet(id);

  const createdAt = existing?.trace?.createdAt || nowIso;
  const createdAtMs = existing?.createdAtMs || now.getTime();
  const dateKey = existing?.dateKey || dateKeyFromIso(createdAt);
  const sameVideo = Boolean(state.clipA.objectUrl && state.clipA.objectUrl === state.clipB.objectUrl);

  const sbA = state.clipA.visionPayload?.images?.[0] || existing?.storyboards?.a || null;
  const sbB = sameVideo ? null : (state.clipB.visionPayload?.images?.[0] || existing?.storyboards?.b || null);

  const trace = buildComparisonTrace({
    runId: id,
    createdAt,
    updatedAt: nowIso,
    state,
    cmp,
    unit,
    e1rmA,
    e1rmB,
    cloudVisionEnabled,
    existingFlag: existing?.trace?.flag || null,
  });

  const prevSync = existing?.sync || {
    rev: 0,
    syncedRev: 0,
    syncedAt: null,
    storyboardsSynced: false,
    flagSyncedRev: 0,
    remoteShas: {},
    lastError: null,
  };
  const storyboardsChanged = Boolean(
    (sbA && !existing?.storyboards?.a) || (sbB && !existing?.storyboards?.b)
  );

  const record = {
    runId: id,
    createdAtMs,
    updatedAtMs: now.getTime(),
    dateKey,
    trace,
    storyboards: { a: sbA, b: sbB },
    sync: {
      ...prevSync,
      rev: (prevSync.rev || 0) + 1,
      storyboardsSynced: storyboardsChanged ? false : Boolean(prevSync.storyboardsSynced),
    },
  };

  await dbPut(record);
  if (!existing) {
    console.info(`[RepCompare] Telemetry Run ${id}`, JSON.stringify({
      sameVideo,
      fpA: { sha256: trace.clipA?.fingerprint?.sha256?.slice(0, 12), pHash: trace.clipA?.fingerprint?.pHash?.slice(0, 21) },
      fpB: { sha256: trace.clipB?.fingerprint?.sha256?.slice(0, 12), pHash: trace.clipB?.fingerprint?.pHash?.slice(0, 21) },
      rpe: [trace.comparison?.resolvedRPEA, trace.comparison?.resolvedRPEB],
      basis: trace.comparison?.relativeSpeedBasis,
    }));
    pruneOldRuns().catch(() => {});
  }
  notifyListeners();
  scheduleCloudSync(id, immediateSync ? 0 : 850);
  return record;
}

/**
 * Flags a comparison run with structured issue categories & user note, immediately persisting
 * locally and pushing both the full run and `flags/<runId>.json` to the cloud sink if configured.
 */
export async function flagComparisonRun(runId, {
  reasons = [],
  note = '',
  playheadMasterTime = 0,
  clipTimeA = null,
  clipTimeB = null,
  mode = null,
  layout = null,
} = {}) {
  const rec = await dbGet(runId);
  if (!rec) throw new Error('Comparison trace not found.');
  const nowIso = new Date().toISOString();
  const cleanReasons = Array.isArray(reasons) ? [...new Set(reasons.filter(Boolean))] : [];
  rec.trace.flag = {
    flaggedAt: nowIso,
    reasons: cleanReasons,
    note: String(note || '').trim().slice(0, 1000),
    playheadMasterTime: r3(playheadMasterTime),
    clipTimeA: r3(clipTimeA),
    clipTimeB: r3(clipTimeB),
    mode: mode || rec.trace.ui?.mode || null,
    layout: layout || rec.trace.ui?.layout || null,
  };
  rec.trace.updatedAt = nowIso;
  rec.updatedAtMs = Date.now();
  rec.sync.rev = (rec.sync.rev || 0) + 1;
  await dbPut(rec);
  console.info(`[RepCompare] Flagged ${runId}`, JSON.stringify(rec.trace.flag));
  notifyListeners();

  let syncResult = { synced: false, reason: 'no_sink' };
  if (hasCloudTelemetrySink()) {
    const prev = syncTimers.get(runId);
    if (prev) { clearTimeout(prev); syncTimers.delete(runId); }
    syncResult = await syncRunToCloud(runId);
  }
  return { record: rec, syncResult };
}

export async function getRunRecord(runId) {
  return dbGet(runId);
}

export async function listRecentRuns(limit = 20) {
  const all = await dbGetAll();
  return all.slice(0, limit).map((rec) => {
    const t = rec.trace || {};
    const cmp = t.comparison || {};
    const synced = Boolean(rec.sync?.syncedAt && (rec.sync.syncedRev || 0) >= (rec.sync.rev || 1));
    return {
      runId: rec.runId,
      createdAt: t.createdAt,
      updatedAt: t.updatedAt,
      dateKey: rec.dateKey,
      sameVideo: Boolean(t.sameVideo),
      clipAName: t.clipA?.fingerprint?.fileName || 'Rep A',
      clipBName: t.sameVideo ? 'Same clip' : (t.clipB?.fingerprint?.fileName || 'Rep B'),
      rpeA: cmp.resolvedRPEA,
      rpeB: cmp.resolvedRPEB,
      bothMetric: Boolean(cmp.bothMetric),
      speedA: cmp.metricsA?.meanConcentricVelocity,
      speedB: cmp.metricsB?.meanConcentricVelocity,
      durA: cmp.metricsA?.concentricDuration,
      durB: cmp.metricsB?.concentricDuration,
      flagged: Boolean(t.flag),
      flagReasons: t.flag?.reasons || [],
      flagNote: t.flag?.note || '',
      synced,
      syncedAt: rec.sync?.syncedAt || null,
      syncError: rec.sync?.lastError || null,
    };
  });
}

// MARK: - Cloud Sync Transport (GitHub Private Telemetry Repo + Serverless Worker)

function utf8ToBase64(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

async function putGitHubFile({ repo, path, contentBase64, message, token, knownSha = null }) {
  const url = `https://api.github.com/repos/${repo}/contents/${path}`;
  const headers = {
    Accept: 'application/vnd.github+json',
    Authorization: `Bearer ${token}`,
    'Content-Type': 'application/json',
    'X-GitHub-Api-Version': '2022-11-28',
  };

  const attemptPut = async (sha) => {
    const body = { message, content: contentBase64 };
    if (sha) body.sha = sha;
    return fetch(url, { method: 'PUT', headers, body: JSON.stringify(body) });
  };

  let res = await attemptPut(knownSha);
  if ((res.status === 409 || res.status === 422) && !knownSha) {
    // File already exists on remote; fetch current blob sha and retry idempotently.
    const getRes = await fetch(url, { headers });
    if (getRes.ok) {
      const meta = await getRes.json();
      if (meta?.sha) res = await attemptPut(meta.sha);
    }
  } else if (res.status === 409 && knownSha) {
    const getRes = await fetch(url, { headers });
    if (getRes.ok) {
      const meta = await getRes.json();
      if (meta?.sha) res = await attemptPut(meta.sha);
    }
  }

  if (!res.ok) {
    let detail = '';
    try { detail = (await res.json())?.message || ''; } catch { /* ignore */ }
    throw new Error(detail ? `GitHub ${res.status}: ${detail}` : `GitHub sync error (${res.status})`);
  }
  const out = await res.json();
  return out?.content?.sha || knownSha || null;
}

function buildFlagIndexDocument(rec) {
  const t = rec.trace;
  return {
    schemaVersion: TELEMETRY_SCHEMA_VERSION,
    runId: rec.runId,
    dateKey: rec.dateKey,
    runPath: `runs/${rec.dateKey}/${rec.runId}.json`,
    storyboardAPath: rec.storyboards?.a ? `runs/${rec.dateKey}/${rec.runId}_A.jpg` : null,
    storyboardBPath: rec.storyboards?.b ? `runs/${rec.dateKey}/${rec.runId}_B.jpg` : null,
    createdAt: t.createdAt,
    flag: t.flag,
    sameVideo: t.sameVideo,
    clipAFingerprint: t.clipA?.fingerprint || null,
    clipBFingerprint: t.clipB?.fingerprint || null,
    markersA: t.clipA?.analysis?.markers || null,
    markersB: t.clipB?.analysis?.markers || null,
    patternA: t.clipA?.analysis?.motionPattern || null,
    patternB: t.clipB?.analysis?.motionPattern || null,
    comparison: {
      resolvedRPEA: t.comparison?.resolvedRPEA,
      resolvedRPEB: t.comparison?.resolvedRPEB,
      relativeSpeedRatio: t.comparison?.relativeSpeedRatio,
      relativeSpeedBasis: t.comparison?.relativeSpeedBasis,
      bothMetric: t.comparison?.bothMetric,
    },
  };
}

async function syncRunOnce(runId) {
  const cfg = getTelemetryConfig();
  if (!hasCloudTelemetrySink(cfg)) return { synced: false, reason: 'no_sink' };
  const rec = await dbGet(runId);
  if (!rec) return { synced: false, reason: 'missing' };

  const targetRev = rec.sync?.rev || 1;
  if (rec.sync?.syncedAt && (rec.sync.syncedRev || 0) >= targetRev) {
    return { synced: true, cached: true };
  }

  const remoteShas = { ...(rec.sync?.remoteShas || {}) };
  let storyboardsSynced = Boolean(rec.sync?.storyboardsSynced);

  try {
    if (cfg.endpoint) {
      const payload = {
        runId: rec.runId,
        dateKey: rec.dateKey,
        trace: rec.trace,
        flagIndex: rec.trace?.flag ? buildFlagIndexDocument(rec) : null,
        storyboards: storyboardsSynced ? null : rec.storyboards,
      };
      const res = await fetch(cfg.endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`Telemetry endpoint ${res.status}`);
      storyboardsSynced = true;
    } else if (cfg.ghToken && cfg.ghRepo) {
      const baseDir = `runs/${rec.dateKey}`;
      if (!storyboardsSynced) {
        if (rec.storyboards?.a) {
          const pA = `${baseDir}/${rec.runId}_A.jpg`;
          remoteShas[pA] = await putGitHubFile({
            repo: cfg.ghRepo,
            path: pA,
            contentBase64: rec.storyboards.a,
            message: `telemetry: storyboard A for ${rec.runId}`,
            token: cfg.ghToken,
            knownSha: remoteShas[pA] || null,
          });
        }
        if (rec.storyboards?.b) {
          const pB = `${baseDir}/${rec.runId}_B.jpg`;
          remoteShas[pB] = await putGitHubFile({
            repo: cfg.ghRepo,
            path: pB,
            contentBase64: rec.storyboards.b,
            message: `telemetry: storyboard B for ${rec.runId}`,
            token: cfg.ghToken,
            knownSha: remoteShas[pB] || null,
          });
        }
        storyboardsSynced = true;
      }

      const runPath = `${baseDir}/${rec.runId}.json`;
      remoteShas[runPath] = await putGitHubFile({
        repo: cfg.ghRepo,
        path: runPath,
        contentBase64: utf8ToBase64(JSON.stringify(rec.trace, null, 2)),
        message: rec.trace?.flag
          ? `telemetry(flagged): ${rec.runId} [${(rec.trace.flag.reasons || []).join(',') || 'note'}]`
          : `telemetry: ${rec.runId}`,
        token: cfg.ghToken,
        knownSha: remoteShas[runPath] || null,
      });

      if (rec.trace?.flag) {
        const flagPath = `flags/${rec.runId}.json`;
        const flagDoc = buildFlagIndexDocument(rec);
        remoteShas[flagPath] = await putGitHubFile({
          repo: cfg.ghRepo,
          path: flagPath,
          contentBase64: utf8ToBase64(JSON.stringify(flagDoc, null, 2)),
          message: `flag: ${rec.runId} [${(rec.trace.flag.reasons || []).join(',') || 'issue'}]`,
          token: cfg.ghToken,
          knownSha: remoteShas[flagPath] || null,
        });
      }
    }

    const latest = await dbGet(runId);
    if (latest) {
      latest.sync = {
        ...(latest.sync || {}),
        syncedRev: Math.max(latest.sync?.syncedRev || 0, targetRev),
        syncedAt: new Date().toISOString(),
        storyboardsSynced,
        flagSyncedRev: rec.trace?.flag ? targetRev : (latest.sync?.flagSyncedRev || 0),
        remoteShas,
        lastError: null,
      };
      await dbPut(latest);
      notifyListeners();
      if ((latest.sync.rev || 1) > targetRev) {
        scheduleCloudSync(runId, 400);
      }
    }
    return { synced: true };
  } catch (err) {
    const msg = err?.message || 'Cloud sync failed';
    console.warn(`[RepCompare] Telemetry sync failed (${runId}):`, msg);
    const latest = await dbGet(runId);
    if (latest) {
      latest.sync = { ...(latest.sync || {}), remoteShas, storyboardsSynced, lastError: msg };
      await dbPut(latest);
      notifyListeners();
    }
    return { synced: false, error: msg };
  }
}

export function syncRunToCloud(runId) {
  if (!runId) return Promise.resolve({ synced: false, reason: 'no_run' });
  const prev = syncInFlight.get(runId) || Promise.resolve();
  const next = prev.then(() => syncRunOnce(runId), () => syncRunOnce(runId));
  syncInFlight.set(runId, next.finally(() => {
    if (syncInFlight.get(runId) === next) syncInFlight.delete(runId);
  }));
  return next;
}

export async function syncAllPendingRuns() {
  if (!hasCloudTelemetrySink()) return { total: 0, synced: 0, failed: 0, reason: 'no_sink' };
  const all = await dbGetAll();
  const pending = all.filter((r) => !r.sync?.syncedAt || (r.sync.syncedRev || 0) < (r.sync.rev || 1));
  // Sync flagged runs first, then newest runs.
  pending.sort((a, b) => Number(Boolean(b.trace?.flag)) - Number(Boolean(a.trace?.flag)) || b.createdAtMs - a.createdAtMs);
  let synced = 0;
  let failed = 0;
  let lastError = null;
  for (const rec of pending) {
    const res = await syncRunToCloud(rec.runId);
    if (res.synced) synced++;
    else { failed++; lastError = res.error || lastError; }
  }
  return { total: pending.length, synced, failed, lastError };
}

// MARK: - Self-Contained Eval Bundle Export

export async function buildEvalBundle(runId) {
  const rec = await dbGet(runId);
  if (!rec) return null;
  return {
    bundleType: 'repcompare-eval-bundle',
    schemaVersion: TELEMETRY_SCHEMA_VERSION,
    exportedAt: new Date().toISOString(),
    runId: rec.runId,
    trace: rec.trace,
    storyboards: {
      a: rec.storyboards?.a || null,
      b: rec.storyboards?.b || null,
    },
  };
}

export async function buildEvalBundleBlob(runId) {
  const bundle = await buildEvalBundle(runId);
  if (!bundle) return null;
  return new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
}
