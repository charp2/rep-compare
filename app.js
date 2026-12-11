import {
  getRepAnchors,
  buildTimeline,
  compareMetrics,
  primaryRepIndex,
  interpolatePoint,
  analyzeVideoAuto,
  applyPoseToAnalysis,
  autoCalibratePlate,
  seekVideoOnce,
  estimateOneRepMax,
  orientedSize,
  drawVideoOriented,
  applyCloudVisionToAnalysis,
  buildVisionPlateCalibration,
} from './engine.js?v=18';
import {
  analyzePoseOnUprightFrames,
} from './pose.js?v=18';
import {
  decodeFrameWindow,
  releaseFrameWindow,
  drawClipFrame,
  drawBarPath,
  MasterClock,
  aspectFitRect,
} from './player.js?v=18';
import {
  getApiKey,
  setApiKey,
  captureNativePlateStills,
  buildVisionPayload,
  analyzeClipWithGemini,
  readLoadWithGemini,
  grabJpegBase64,
  toKg,
  fromKg,
} from './load.js?v=18';
import {
  estimateClipLoadOnDevice,
} from './localLoad.js?v=18';
import {
  FLAG_REASONS,
  computeFileSha256,
  generateRunId,
  getTelemetryConfig,
  setTelemetryConfig,
  hasCloudTelemetrySink,
  recordOrUpdateComparison,
  flagComparisonRun,
  getRunRecord,
  listRecentRuns,
  syncAllPendingRuns,
  buildEvalBundleBlob,
  onTelemetryChange,
} from './telemetry.js?v=18';

// MARK: - State

const COLOR = { a: '#38BDF8', b: '#F59E0B' };
const SPEEDS = [0.5, 1, 0.25];
const SPEED_LABEL = { 0.5: '½×', 1: '1×', 0.25: '¼×' };
const PANE_GAP = 4; // css px between the two videos
let pairTokenSeq = 0;

const state = {
  clipA: null,
  clipB: null,
  mode: 'concentricOnset',
  layout: 'split', // 'split' (auto side-by-side / stacked) or 'ghost' (overlay)
  panes: null,
  showPath: true,
  anchorRPE: null,
  preAnchorOffset: undefined,
  timeline: null,
  jobs: { a: 0, b: 0 },
  exportBlob: null,
  exportExt: 'mp4',
  currentRunId: null,
  currentPairKey: null,
  currentRunFlagged: false,
  selectedFlagReasons: new Set(),
};

function offsetKey(profileId) { return `rc_rpe_offset_${profileId}`; }

function loadSavedOffset(profileId) {
  try {
    const raw = localStorage.getItem(offsetKey(profileId));
    if (raw == null) return null;
    const val = parseFloat(raw);
    return Number.isFinite(val) ? Math.max(-3, Math.min(3, val)) : null;
  } catch { return null; }
}

function saveSavedOffset(profileId, offset) {
  try {
    if (offset == null || !Number.isFinite(offset)) {
      localStorage.removeItem(offsetKey(profileId));
    } else {
      const clamped = Math.max(-3, Math.min(3, Math.round(offset * 100) / 100));
      localStorage.setItem(offsetKey(profileId), String(clamped));
    }
  } catch { /* ignore private-mode storage errors */ }
}

function currentComparison(anchorOverride = state.anchorRPE) {
  const base = compareMetrics(state.clipA, state.clipB, null, 0);
  const saved = loadSavedOffset(base.profile.id);
  return compareMetrics(state.clipA, state.clipB, anchorOverride, saved ?? 0);
}

const $ = (id) => document.getElementById(id);
const clock = new MasterClock((t, playing) => render(t, playing));
clock.speed = 0.5;

// MARK: - Setup: two tiles, nothing else

function initSetup() {
  $('fileInputBoth').addEventListener('change', (e) => onFilesPicked(e, null));
  $('fileInputA').addEventListener('change', (e) => onFilesPicked(e, 'a'));
  $('fileInputB').addEventListener('change', (e) => onFilesPicked(e, 'b'));
  $('sameVideoBtn').addEventListener('click', compareRepsWithinA);
  $('resumeBtn').addEventListener('click', () => { if (state.clipA && state.clipB) enterCompare(); });
  $('swapClipsBtn').addEventListener('click', swapClips);

  // Desktop / iPad drag-and-drop: drop 1 or 2 videos anywhere on Setup.
  const sv = $('setupView');
  sv.addEventListener('dragover', (e) => { e.preventDefault(); sv.classList.add('drag-over'); });
  sv.addEventListener('dragleave', (e) => { if (!sv.contains(e.relatedTarget)) sv.classList.remove('drag-over'); });
  sv.addEventListener('drop', (e) => {
    e.preventDefault();
    sv.classList.remove('drag-over');
    if (e.dataTransfer?.files?.length) handlePickedFiles(e.dataTransfer.files, null);
  });

  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
  const standalone = window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
  if (isIOS && !standalone && !localStorage.getItem('rc_pwa_dismissed')) $('pwaHint').classList.remove('hidden');
  $('dismissPwaHint').addEventListener('click', () => {
    $('pwaHint').classList.add('hidden');
    localStorage.setItem('rc_pwa_dismissed', '1');
  });
}

function onFilesPicked(event, preferredSlot) {
  const files = Array.from(event.target.files || []);
  event.target.value = '';
  handlePickedFiles(files, preferredSlot);
}

/**
 * Handles 1 or 2+ videos selected in one go (from "Pick 2 lift videos", either A/B card, or drag-and-drop).
 * - 2+ files: loads files[0] → Rep A and files[1] → Rep B automatically!
 * - 1 file: loads into `preferredSlot` if tapped directly, otherwise fills the next empty slot (A, then B).
 */
function handlePickedFiles(fileList, preferredSlot = null) {
  const all = Array.from(fileList || []).filter((f) => f && (!f.type || f.type.startsWith('video/') || /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(f.name)));
  if (all.length === 0) return;
  if (all.length >= 2) {
    ingest('a', { file: all[0] });
    ingest('b', { file: all[1] });
    return;
  }
  const single = all[0];
  if (preferredSlot === 'a' || preferredSlot === 'b') {
    ingest(preferredSlot, { file: single });
    return;
  }
  // Single file picked from the unified "Pick 2 lift videos" button:
  if (!state.clipA) {
    ingest('a', { file: single });
  } else if (!state.clipB) {
    ingest('b', { file: single });
  } else {
    // Both slots already loaded → start fresh in A (and clear B so multi-rep single-clip prompt appears if applicable).
    const oldB = state.clipB;
    state.clipB = null;
    if (oldB) disposeClip(oldB);
    setTileDone('b', null);
    ingest('a', { file: single });
  }
}

function swapClips() {
  if (!state.clipA || !state.clipB) return;
  const a = state.clipA;
  const b = state.clipB;
  a.slot = 'b';
  b.slot = 'a';
  state.clipA = b;
  state.clipB = a;
  setTileDone('a', state.clipA);
  setTileDone('b', state.clipB);
  enterCompare();
}

function setTileStatus(slot, text, frac) {
  const up = slot.toUpperCase();
  $(`tileStatus${up}`).classList.remove('hidden');
  $(`tileHint${up}`).classList.add('hidden');
  if (text != null) $(`tileStatusText${up}`).textContent = text;
  if (frac != null) $(`tileProgress${up}`).style.width = `${Math.round(Math.max(0.03, Math.min(1, frac)) * 100)}%`;
}

function setTileDone(slot, clip) {
  const up = slot.toUpperCase();
  $(`tileStatus${up}`).classList.add('hidden');
  const thumb = $(`thumb${up}`);
  if (clip) {
    thumb.src = clip.thumbnailUrl;
    thumb.classList.remove('hidden');
    $(`tileHint${up}`).classList.add('hidden');
    $(`tile${up}`).classList.add('loaded');
  } else {
    thumb.classList.add('hidden');
    $(`tileHint${up}`).classList.remove('hidden');
    $(`tile${up}`).classList.remove('loaded');
  }
}

function createHelperVideo() {
  const v = document.createElement('video');
  v.muted = true;
  v.playsInline = true;
  v.setAttribute('playsinline', '');
  v.setAttribute('webkit-playsinline', '');
  v.preload = 'auto';
  return v;
}

function loadVideo(video, url) {
  return new Promise((resolve, reject) => {
    const ok = () => { cleanup(); resolve(); };
    const bad = () => { cleanup(); reject(new Error('This video format could not be read. Try another clip.')); };
    const cleanup = () => {
      video.removeEventListener('loadeddata', ok);
      video.removeEventListener('error', bad);
    };
    video.addEventListener('loadeddata', ok);
    video.addEventListener('error', bad);
    video.src = url;
    video.load();
  });
}

function repWindow(clip) {
  const m = clip.markers;
  const start = Math.max(0, Math.min(m.repStart - 0.35, m.concentricOnset - 0.3));
  const end = Math.min(clip.duration, m.lockout + 0.12);
  return [start, end];
}

/**
 * Full zero-input pipeline for one clip: find the rep → measure the plate → decode the rep into
 * memory for glitch-free playback.
 */
let workQueue = Promise.resolve();

function ingest(slot, opts) {
  // Clips are processed one at a time: analysis is single-threaded JS anyway, and decoding two
  // videos at once makes frame grabs less reliable on some devices.
  const token = ++state.jobs[slot];
  if (!opts.background) {
    $('setupError').classList.add('hidden');
    const old = getClip(slot);
    setClip(slot, null);
    if (old) disposeClip(old);
    updateSameVideoButton();
    setTileStatus(slot, 'Waiting…', 0.03);
  } else {
    setPaneBusy(slot, opts.busyText || 'Turning upright…');
  }
  const run = workQueue.then(() => (token === state.jobs[slot] ? ingestNow(slot, opts, token) : null));
  workQueue = run.catch(() => {});
  return run;
}

async function ingestNow(slot, opts, token) {
  const { file = null, fromClip = null, repIndex = null, rotation = null, rotationSource = 'auto', presetLoad = null, background = false } = opts;
  const status = (text, frac) => { if (!background && token === state.jobs[slot]) setTileStatus(slot, text, frac); };
  try {
    let clip;
    const tStart = performance.now();
    const timings = {};
    const video = createHelperVideo();
    if (fromClip) {
      status('Preparing rep…', 0.05);
      await loadVideo(video, fromClip.objectUrl);
      const preservedToken = background && getClip(slot)?.pairToken ? getClip(slot).pairToken : ++pairTokenSeq;
      clip = {
        ...fromClip,
        pairToken: preservedToken,
        slot,
        cache: null,
        ownsUrl: false,
        view: null,
        points: fromClip.points.map((p) => ({ ...p })),
        detectedReps: fromClip.detectedReps.map((r) => ({ ...r, markers: { ...r.markers } })),
      };
      clip.selectedRepIndex = repIndex ?? clip.selectedRepIndex;
      clip.markers = { ...clip.detectedReps[clip.selectedRepIndex].markers };
    } else {
      status('Reading video…', 0.03);
      const existingSlotClip = background ? getClip(slot) : null;
      const shaPromise = existingSlotClip?.sha256
        ? Promise.resolve(existingSlotClip.sha256)
        : computeFileSha256(file);
      const objectUrl = URL.createObjectURL(file);
      await loadVideo(video, objectUrl);
      if (token !== state.jobs[slot]) { URL.revokeObjectURL(objectUrl); return; }
      const rawW = video.videoWidth || 1080;
      const rawH = video.videoHeight || 1920;
      const clipDur = Math.max(0.2, video.duration || 1);
      let analysis = await analyzeVideoAuto(video, (f) => status('Finding the rep…', 0.03 + f * 0.44), { rotation, captureVision: true });
      if (token !== state.jobs[slot]) { URL.revokeObjectURL(objectUrl); return; }

      // On-device 3D Pose & Biomechanical Calibration (MediaPipe BlazePose GHUM 3D world meters + joint angles)
      const poseSnaps = analysis._poseFrames;
      analysis._poseFrames = null;
      const [owPre, ohPre] = orientedSize(rawW, rawH, analysis.rotation);
      if (poseSnaps?.length) {
        status('3D pose & bar center…', 0.49);
        const pose = await analyzePoseOnUprightFrames(
          poseSnaps.map((s) => s.canvas),
          poseSnaps.map((s) => s.time),
          analysis.points.map((p) => p.time),
          owPre,
          ohPre,
          analysis.sampleFPS || 20
        );
        if (token !== state.jobs[slot]) { URL.revokeObjectURL(objectUrl); return; }
        if (pose) analysis = applyPoseToAnalysis(analysis, pose);
      }

      // Capture full native-sensor-resolution stationary stills (lockout + pre-liftoff rest) for 1:1 sleeve zoom crops
      const nativeStills = await captureNativePlateStills(video, analysis.rotation, analysis);
      if (token !== state.jobs[slot]) { URL.revokeObjectURL(objectUrl); return; }

      // Start domain-trained 2-stage On-Device ONNX load inference (`yolo11n-pose + plate-metrology-onnx`)
      // concurrently with frame-cache decode so Load & e1RM are ready immediately on Compare entry!
      const inFlightLocalLoadPromise = (!presetLoad && !prefersCloudLoad() && nativeStills?.top?.canvas)
        ? estimateClipLoadOnDevice(nativeStills, { pose: analysis.pose, markers: analysis.markers })
            .then((res) => ({ status: 'ok', res }))
            .catch((err) => ({ status: 'err', err }))
        : null;

      const visionPayload = buildVisionPayload(analysis.visionRaw, analysis.rotation, { nativeStills, analysis });
      analysis.visionRaw = null; // release temporary tile canvases immediately

      // Cloud Multimodal Vision (when key is set & not a preset-load reorient): verifies lift type,
      // upright orientation, plate hub location, exact rep start/lockout, and barbell weight in ONE call.
      let preResolvedVision = null;
      let inFlightVisionPromise = null;
      const apiKey = !presetLoad ? getApiKey() : '';
      if (apiKey && visionPayload) {
        status('AI verifying rep & plates…', 0.55);
        const vp = analyzeClipWithGemini(visionPayload, clipDur, apiKey);
        const raced = await Promise.race([
          vp.then((v) => ({ status: 'ok', v })).catch((err) => ({ status: 'err', err })),
          new Promise((res) => setTimeout(() => res({ status: 'timeout' }), 5600)),
        ]);
        if (token !== state.jobs[slot]) { URL.revokeObjectURL(objectUrl); return; }
        if (raced.status === 'ok') {
          preResolvedVision = raced;
          const savedPose = analysis.pose || null;
          analysis = applyCloudVisionToAnalysis(analysis, raced.v);
          if (savedPose && !raced.v?.rotationToUpright) analysis = applyPoseToAnalysis(analysis, savedPose);
        } else if (raced.status === 'err') {
          preResolvedVision = raced;
        } else {
          inFlightVisionPromise = vp;
        }
      }
      analysis._internal = null; // release grayscale analysis buffers before frame cache decode
      const sha256 = await shaPromise;

      const idx = analysis.selectedRepIndex;
      const [ow, oh] = orientedSize(rawW, rawH, analysis.rotation);
      const resolvedRotSrc = rotation != null
        ? rotationSource
        : (analysis.orientation?.aiAdjusted ? 'ai' : 'auto');
      const preservedToken = existingSlotClip?.pairToken || ++pairTokenSeq;
      clip = {
        pairToken: preservedToken,
        slot,
        file,
        sha256,
        perceptualHash: analysis.perceptualHash || null,
        sampleFPS: analysis.sampleFPS || null,
        trackingSource: analysis.trackingSource || null,
        rigidDiagnostics: analysis.rigidDiagnostics || null,
        pose: analysis.pose || null,
        rawVideoWidth: rawW,
        rawVideoHeight: rawH,
        objectUrl,
        ownsUrl: true,
        duration: clipDur,
        rotation: analysis.rotation,
        rotationSource: resolvedRotSrc,
        orientation: analysis.orientation,
        videoWidth: ow, // upright size
        videoHeight: oh,
        motionPattern: analysis.motionPattern,
        liftType: analysis.liftType || null,
        visionApplied: Boolean(analysis.visionApplied),
        visionReading: preResolvedVision?.status === 'ok' ? preResolvedVision.v : null,
        visionPayload,
        nativeStills: nativeStills || null,
        inFlightLocalLoadPromise,
        preResolvedVision,
        inFlightVisionPromise,
        points: analysis.points,
        flowPoints: analysis.flowPoints,
        hasReliableBarTrack: analysis.hasReliableBarTrack,
        detectedReps: analysis.detectedReps,
        selectedRepIndex: idx,
        markers: { ...analysis.markers },
        plateCalibration: null,
        cache: null,
        debugSignal: { source: analysis.repSignalSource, flow: analysis.flowPoints, rep: analysis.repSignal },
      };

      timings.analyze = Math.round(performance.now() - tStart);
      status('Measuring bar speed…', 0.6);
      const cal = await autoCalibratePlate(video, {
        bottomTime: clip.markers.concentricOnset,
        topTime: clip.markers.lockout,
        trackPoints: clip.points,
        rotation: clip.rotation,
        hasReliableBarTrack: clip.hasReliableBarTrack,
      });
      if (token !== state.jobs[slot]) { URL.revokeObjectURL(objectUrl); return; }
      if (cal && !cal.failed) {
        const { debug, ...clean } = cal;
        clip.plateCalibration = clean;
      } else if (clip.hasReliableBarTrack && preResolvedVision?.v?.plateDiameterNormY) {
        clip.plateCalibration = buildVisionPlateCalibration(
          clip.points,
          clip.markers.concentricOnset,
          clip.markers.lockout,
          preResolvedVision.v.plateDiameterNormY
        );
      }
      clip.plateFailReason = clip.plateCalibration ? null : (cal?.failed ? cal.reason : null);
      console.info(`[RepCompare] Clip ${slot.toUpperCase()}`, JSON.stringify({
        pattern: clip.motionPattern,
        liftType: clip.liftType,
        visionApplied: clip.visionApplied,
        trackingSource: clip.trackingSource,
        poseScale: clip.pose?.poseScale || null,
        rotation: clip.rotation,
        orientation: clip.orientation,
        roi: clip.detectedReps[idx].roi,
        markers: clip.markers,
        barTrack: clip.hasReliableBarTrack,
        plate: clip.plateCalibration ? { source: clip.plateCalibration.source, romMeters: clip.plateCalibration.romMeters, metersPerNormY: clip.plateCalibration.metersPerNormY } : `none (${cal?.reason})`,
      }));
    }

    await seekVideoOnce(video, clip.markers.concentricOnset);
    clip.thumbnailUrl = captureThumb(video, clip.rotation);
    if (!fromClip && !clip.visionPayload) {
      try {
        const frames = [grabJpegBase64(video, clip.rotation)];
        await seekVideoOnce(video, clip.markers.lockout);
        frames.push(grabJpegBase64(video, clip.rotation));
        clip.loadFrames = frames;
      } catch { clip.loadFrames = null; }
    }

    timings.plate = Math.round(performance.now() - tStart);
    status('Preparing playback…', 0.66);
    const [w0, w1] = repWindow(clip);
    clip.cache = await decodeFrameWindow(video, w0, w1, {
      fps: 30,
      rotation: clip.rotation,
      onProgress: (f) => status(null, 0.66 + f * 0.34),
    });
    // Free the decoder — playback never needs the <video> again.
    video.removeAttribute('src');
    video.load();
    if (token !== state.jobs[slot]) {
      releaseFrameWindow(clip.cache);
      if (!fromClip) URL.revokeObjectURL(clip.objectUrl);
      return;
    }

    let preResolvedLocalLoad = null;
    if (clip.inFlightLocalLoadPromise) {
      preResolvedLocalLoad = await Promise.race([
        clip.inFlightLocalLoadPromise,
        new Promise((res) => setTimeout(() => res(null), 1500)),
      ]);
      if (token !== state.jobs[slot]) {
        releaseFrameWindow(clip.cache);
        if (!fromClip) URL.revokeObjectURL(clip.objectUrl);
        return;
      }
    }

    timings.total = Math.round(performance.now() - tStart);
    clip.timings = timings;
    const old = background ? getClip(slot) : null;
    setClip(slot, clip);
    if (old && old !== clip) disposeClip(old);
    if (presetLoad) {
      clip.load = { ...presetLoad };
      clip.orientChecked = true;
    } else if (fromClip) {
      shareLoad(clip, fromClip);
    } else if (!prefersCloudLoad() && (preResolvedLocalLoad || clip.inFlightLocalLoadPromise)) {
      const lp = clip.inFlightLocalLoadPromise;
      clip.inFlightLocalLoadPromise = null;
      let cloudFallback = null;
      if (clip.preResolvedVision) {
        const pr = clip.preResolvedVision;
        clip.preResolvedVision = null;
        clip.orientChecked = true;
        if (pr.status === 'ok') cloudFallback = formatVisionLoad(pr.v);
      }
      const localLd = preResolvedLocalLoad?.status === 'ok' ? formatLocalLoad(preResolvedLocalLoad.res) : null;
      if (localLd) {
        clip.load = localLd;
        console.info(`[RepCompare] On-Device Load ${clip.slot.toUpperCase()}`, JSON.stringify(clip.load));
        onLoadChanged();
      } else if (preResolvedLocalLoad) {
        if (cloudFallback) {
          clip.load = cloudFallback;
          onLoadChanged();
        } else if (clip.inFlightVisionPromise) {
          const vp = clip.inFlightVisionPromise;
          clip.inFlightVisionPromise = null;
          attachVisionPromise(clip, vp);
        } else {
          clip.load = getApiKey() ? { status: 'none' } : { status: 'nokey' };
          onLoadChanged();
        }
      } else if (lp) {
        attachLocalLoadPromise(
          clip,
          lp.then((r) => (r.status === 'ok' ? r.res : null)),
          { fallbackLoad: cloudFallback }
        );
      }
      // Still let any late in-flight Cloud Vision call finish upgrading rep boundaries & orientation
      if (clip.inFlightVisionPromise) {
        const vp = clip.inFlightVisionPromise;
        clip.inFlightVisionPromise = null;
        vp.then((v) => applyLateVisionToClip(clip, v, null)).catch((err) => console.warn('[RepCompare] Late Cloud Vision failed', err));
      }
    } else if (clip.preResolvedVision) {
      const pr = clip.preResolvedVision;
      clip.preResolvedVision = null;
      clip.orientChecked = true;
      const vLoad = pr.status === 'ok' ? formatVisionLoad(pr.v) : null;
      if (vLoad) {
        clip.load = vLoad;
        console.info(`[RepCompare] Vision+Load ${clip.slot.toUpperCase()}`, JSON.stringify({ ...clip.load, liftType: pr.v.liftType, reps: pr.v.reps?.length || 0, rotationToUpright: pr.v.rotationToUpright }));
      } else if (pr.status === 'ok') {
        clip.load = { status: 'none' };
      } else {
        console.warn('[RepCompare] Cloud Vision failed', pr.err);
        clip.load = { status: 'error', message: pr.err?.message || 'Couldn\u2019t read the load.', fatal: Boolean(pr.err?.fatal) };
      }
      onLoadChanged();
    } else if (clip.inFlightVisionPromise) {
      const vp = clip.inFlightVisionPromise;
      clip.inFlightVisionPromise = null;
      attachVisionPromise(clip, vp);
    } else {
      startLoadRead(clip);
    }
    setPaneBusy(slot, null);
    if (background && !$('compareView').classList.contains('hidden')) {
      refreshCompare();
      return;
    }
    setTileDone(slot, clip);
    updateSameVideoButton();
    if (state.clipA && state.clipB) enterCompare();
  } catch (err) {
    console.error(err);
    if (token !== state.jobs[slot]) return;
    setPaneBusy(slot, null);
    if (background) return; // keep showing the previous version
    setTileDone(slot, null);
    $('setupError').textContent = err?.message || 'Could not read this video.';
    $('setupError').classList.remove('hidden');
  }
}

/**
 * Re-read a clip with a different rotation, in the background: the current version keeps
 * playing until the upright one is ready. Two reps from one video are turned together.
 */
async function reorient(slot, rotation, { source = 'manual', presetLoad = null } = {}) {
  let clip = getClip(slot);
  if (!clip) return;
  const pair = sameVideo();
  if (pair && slot === 'b') { slot = 'a'; clip = state.clipA; }
  if (!clip.file) return;
  const keepRep = pair ? state.clipB.selectedRepIndex : null;
  await ingest(slot, { file: clip.file, rotation: ((rotation % 360) + 360) % 360, rotationSource: source, presetLoad, background: true });
  if (pair && state.clipA && state.clipA !== clip) {
    await ingest('b', { fromClip: state.clipA, repIndex: keepRep, background: true });
  }
}

function captureThumb(video, rotation = 0) {
  const [vw, vh] = orientedSize(video.videoWidth || 270, video.videoHeight || 480, rotation);
  const c = document.createElement('canvas');
  const s = Math.min(1, 360 / Math.max(1, vw));
  c.width = Math.max(60, Math.round(vw * s));
  c.height = Math.max(60, Math.round(vh * s));
  drawVideoOriented(c.getContext('2d'), video, rotation, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.8);
}

function disposeClip(clip) {
  releaseFrameWindow(clip.cache);
  clip.nativeStills = null;
  clip.loadReq = (clip.loadReq || 0) + 1; // ignore any in-flight load reading
  const other = getClip(clip.slot === 'a' ? 'b' : 'a');
  if (clip.ownsUrl && clip.objectUrl && clip.objectUrl !== other?.objectUrl) URL.revokeObjectURL(clip.objectUrl);
}

// MARK: - Load & estimated max

function prefersCloudLoad() {
  try { return localStorage.getItem('rc_load_engine') === 'cloud'; } catch { return false; }
}

function formatVisionLoad(v) {
  if (!v) return null;
  if (v.load && v.load.kg > 0) {
    return {
      status: 'done',
      source: 'ai',
      kg: v.load.kg,
      unit: v.load.unit,
      confidence: v.load.confidence,
      summary: v.load.summary,
      model: v.model,
      plateStyle: v.load.plateStyle || null,
      sleeveFillPct: v.load.sleeveFillPct ?? null,
      sliceAudit: v.load.sliceAudit || null,
    };
  }
  if (v.kg > 0) {
    return { status: 'done', source: 'ai', kg: v.kg, unit: v.unit, confidence: v.confidence, summary: v.summary, model: v.model };
  }
  return null;
}

function formatLocalLoad(res) {
  if (!res || !(res.kg > 0)) return null;
  return {
    status: 'done',
    source: 'local',
    kg: res.kg,
    unit: res.unit,
    confidence: res.confidence,
    summary: res.summary,
    model: res.model,
    plateStyle: res.plateStyle || null,
    sleeveFillPct: res.sleeveFillPct ?? null,
    sliceAudit: res.sliceAudit || null,
  };
}

/** Apply a late or post-upload Cloud Vision reading to an already-loaded clip. */
async function applyLateVisionToClip(clip, v, req) {
  if (!clip || (req != null && clip.loadReq !== req)) return;
  clip.visionReading = v;
  const keepExisting = clip.load?.source === 'manual'
    || (!prefersCloudLoad() && clip.load?.source === 'local' && clip.load?.status === 'done');
  if (!keepExisting) {
    const vLoad = formatVisionLoad(v);
    clip.load = vLoad || { status: 'none' };
  }
  console.info(`[RepCompare] Load ${clip.slot.toUpperCase()}`, JSON.stringify({ ...clip.load, liftType: v.liftType, rotationToUpright: v.rotationToUpright }));

  if (v.rotationToUpright && clip.rotationSource !== 'manual' && !clip.orientChecked && getClip(clip.slot) === clip) {
    clip.orientChecked = true;
    reorient(clip.slot, (clip.rotation || 0) + v.rotationToUpright, { source: 'ai', presetLoad: clip.load });
    return;
  }
  clip.orientChecked = true;

  // Upgrade rep start / lockout markers live if Cloud Vision returned confident rep boundaries!
  if (Array.isArray(v.reps) && v.reps.length > 0 && (v.repConfidence ?? 0) >= 0.55 && getClip(clip.slot) === clip) {
    const prevM = clip.markers;
    let fused = applyCloudVisionToAnalysis({
      rotation: clip.rotation,
      orientation: clip.orientation,
      perceptualHash: clip.perceptualHash,
      sampleFPS: clip.sampleFPS,
      motionPattern: clip.motionPattern,
      flowPoints: clip.flowPoints || clip.points,
      points: clip.points,
      detectedReps: clip.detectedReps,
      selectedRepIndex: clip.selectedRepIndex,
      markers: clip.markers,
      trackingSource: clip.trackingSource || (clip.hasReliableBarTrack ? 'autoBar' : 'autoFlow'),
      hasReliableBarTrack: clip.hasReliableBarTrack,
      rigidDiagnostics: clip.rigidDiagnostics,
      _internal: null,
    }, { ...v, rotationToUpright: 0 });
    if (clip.pose) fused = applyPoseToAnalysis(fused, clip.pose);

    const newIdx = Math.min(clip.selectedRepIndex, fused.detectedReps.length - 1);
    const newM = fused.detectedReps[newIdx].markers;
    const shifted = Math.abs(newM.repStart - prevM.repStart) > 0.10
      || Math.abs(newM.concentricOnset - prevM.concentricOnset) > 0.10
      || Math.abs(newM.lockout - prevM.lockout) > 0.12
      || fused.detectedReps.length !== clip.detectedReps.length
      || fused.motionPattern !== clip.motionPattern;

    clip.motionPattern = fused.motionPattern;
    clip.liftType = fused.liftType || clip.liftType;
    clip.perceptualHash = fused.perceptualHash || clip.perceptualHash;
    clip.trackingSource = fused.trackingSource || clip.trackingSource;
    clip.visionApplied = true;
    clip.detectedReps = fused.detectedReps.map((r, i) => ({
      ...r,
      roi: r.roi || clip.detectedReps[Math.min(i, clip.detectedReps.length - 1)]?.roi || null,
    }));
    clip.selectedRepIndex = newIdx;
    clip.markers = { ...newM };

    if (shifted && clip.cache) {
      const [w0, w1] = repWindow(clip);
      const cacheEnd = clip.cache.t0 + (clip.cache.count - 1) / Math.max(1, clip.cache.fps);
      if (w0 < clip.cache.t0 - 0.04 || w1 > cacheEnd + 0.04) {
        try {
          const hv = createHelperVideo();
          await loadVideo(hv, clip.objectUrl);
          const nextCache = await decodeFrameWindow(hv, w0, w1, { fps: 30, rotation: clip.rotation || 0 });
          hv.removeAttribute('src');
          hv.load();
          if (getClip(clip.slot) === clip) {
            releaseFrameWindow(clip.cache);
            clip.cache = nextCache;
          } else {
            releaseFrameWindow(nextCache);
          }
        } catch { /* keep existing cache */ }
      }
      if (sameVideo()) {
        const other = getClip(clip.slot === 'a' ? 'b' : 'a');
        if (other && other !== clip) {
          other.motionPattern = clip.motionPattern;
          other.liftType = clip.liftType;
          other.visionApplied = true;
          other.detectedReps = clip.detectedReps.map((r) => ({ ...r, markers: { ...r.markers } }));
          other.selectedRepIndex = clip.slot === 'a' ? Math.max(0, clip.detectedReps.length - 1) : 0;
          other.markers = { ...other.detectedReps[other.selectedRepIndex].markers };
        }
      }
      refreshCompare();
    }
  }
  onLoadChanged();
}

function attachLocalLoadPromise(clip, promise, { fallbackLoad = null } = {}) {
  const req = (clip.loadReq = (clip.loadReq || 0) + 1);
  clip.load = { status: 'pending', source: 'local' };
  clip.loadPromise = promise
    .then((res) => {
      if (clip.loadReq !== req || clip.load?.source === 'manual') return;
      const localLd = formatLocalLoad(res);
      if (localLd) {
        clip.load = localLd;
        console.info(`[RepCompare] On-Device Load ${clip.slot.toUpperCase()}`, JSON.stringify(clip.load));
      } else if (fallbackLoad) {
        clip.load = fallbackLoad;
      } else {
        clip.load = getApiKey() ? { status: 'none' } : { status: 'nokey' };
      }
    })
    .catch((err) => {
      if (clip.loadReq !== req) return;
      console.warn('[RepCompare] On-device ONNX load failed', err);
      clip.load = fallbackLoad || (getApiKey() ? { status: 'none' } : { status: 'nokey' });
    })
    .finally(onLoadChanged);
}

function attachVisionPromise(clip, promise) {
  const req = (clip.loadReq = (clip.loadReq || 0) + 1);
  clip.load = { status: 'pending' };
  clip.loadPromise = promise
    .then((v) => applyLateVisionToClip(clip, v, req))
    .catch((err) => {
      if (clip.loadReq !== req) return;
      console.warn('[RepCompare] Cloud Vision failed', err);
      clip.load = { status: 'error', message: err?.message || 'Couldn\u2019t read the load.', fatal: Boolean(err?.fatal) };
    })
    .finally(onLoadChanged);
}

/** Kick off (or redo) barbell load analysis for a clip (On-Device ONNX primary; Cloud Vision rep-boundary verification when key is set). */
function startLoadRead(clip, { force = false } = {}) {
  if (!clip) return;
  if (!force && clip.load?.source === 'manual' && clip.visionApplied) return;
  const key = getApiKey();

  if (!prefersCloudLoad() && clip.nativeStills?.top?.canvas) {
    if (force || clip.load?.source !== 'manual') {
      const fallbackLoad = formatVisionLoad(clip.visionReading);
      attachLocalLoadPromise(
        clip,
        estimateClipLoadOnDevice(clip.nativeStills, { pose: clip.pose, markers: clip.markers }),
        { fallbackLoad }
      );
    }
    if (key && !clip.visionApplied && clip.visionPayload) {
      analyzeClipWithGemini(clip.visionPayload, clip.duration, key)
        .then((v) => applyLateVisionToClip(clip, v, null))
        .catch((err) => console.warn('[RepCompare] Post-upload Cloud Vision failed', err));
    }
    return;
  }

  if (!key) {
    if (clip.load?.source !== 'manual') clip.load = { status: 'nokey' };
    return;
  }
  if (clip.visionPayload) {
    attachVisionPromise(clip, analyzeClipWithGemini(clip.visionPayload, clip.duration, key));
    return;
  }
  if (!clip.loadFrames?.length) { clip.load = { status: 'none' }; return; }
  attachVisionPromise(clip, readLoadWithGemini(clip.loadFrames, key));
}

/** Second rep from the same video = same bar: reuse rep A's reading instead of asking again. */
function shareLoad(clip, fromClip) {
  clip.load = fromClip.load ? { ...fromClip.load } : { status: 'none' };
  if (clip.load.status === 'pending' && fromClip.loadPromise) {
    const req = (clip.loadReq = (clip.loadReq || 0) + 1);
    fromClip.loadPromise.finally(() => {
      if (clip.loadReq !== req || clip.load?.status !== 'pending') return;
      clip.load = { ...fromClip.load };
      onLoadChanged();
    });
  }
}

function setManualLoad(clip, value, unit, propagated = false) {
  if (!clip) return;
  clip.loadReq = (clip.loadReq || 0) + 1;
  clip.load = value > 0
    ? { status: 'manual', source: 'manual', kg: toKg(value, unit), unit, propagated }
    : (getApiKey() ? { status: 'none' } : { status: 'nokey' });
}

function hasLoad(clip) { return clip?.load?.kg > 0 && (clip.load.status === 'done' || clip.load.status === 'manual'); }

function displayUnit() {
  try {
    const u = localStorage.getItem('rc_unit');
    if (u === 'lb' || u === 'kg') return u;
  } catch { /* ignore */ }
  const a = hasLoad(state.clipA) ? state.clipA.load.unit : null;
  const b = hasLoad(state.clipB) ? state.clipB.load.unit : null;
  return a || b || 'lb';
}

function roundLoad(v) { return Math.round(v * 2) / 2; }
function fmtNum(v) { return Number.isInteger(v) ? String(v) : v.toFixed(1); }
function loadText(clip, unit) { return hasLoad(clip) ? `${fmtNum(roundLoad(fromKg(clip.load.kg, unit)))} ${unit}` : null; }

function e1rmValue(clip, rpe, unit) {
  if (!hasLoad(clip)) return null;
  const kg = estimateOneRepMax(clip.load.kg, rpe);
  return kg != null ? Math.round(fromKg(kg, unit)) : null;
}

function confidenceWord(c) { return c >= 0.75 ? 'high confidence' : c >= 0.45 ? 'medium confidence' : 'low confidence — double-check'; }

function onLoadChanged() {
  updateStats();
  refreshInsights();
  updatePrivacyNote();
  if (!$('compareView').classList.contains('hidden')) logActiveComparison();
}

function updatePrivacyNote() {
  const hasKey = Boolean(getApiKey());
  $('setupFoot').textContent = hasKey
    ? 'Videos stay on your phone. A compact storyboard & plate frame go to Google Gemini for rep timing and load.'
    : 'Everything runs on your phone. Nothing is uploaded.';
  const btn = $('setupAiBtn');
  if (btn) {
    btn.classList.toggle('on', hasKey);
    $('setupAiLabel').textContent = hasKey
      ? 'Cloud Vision AI active · precision rep start & plates'
      : 'Enable Cloud Vision AI · precision rep start & plate weight';
    $('setupKeyRemoveBtn').classList.toggle('hidden', !hasKey);
  }
  updateTelemetryStatusUI();
}

function updateSameVideoButton() {
  const btn = $('sameVideoBtn');
  const a = state.clipA;
  const show = Boolean(a && !state.clipB && a.detectedReps.length > 1 && state.jobs.b >= 0);
  btn.classList.toggle('hidden', !show);
  $('resumeRow').classList.toggle('hidden', !(state.clipA && state.clipB));
  if (show) btn.textContent = `Or compare rep 1 vs rep ${a.detectedReps.length} from this video →`;
}

async function compareRepsWithinA() {
  const a = state.clipA;
  if (!a || a.detectedReps.length < 2) return;
  if (a.selectedRepIndex !== 0) await switchRep('a', 0, false);
  ingest('b', { fromClip: state.clipA, repIndex: state.clipA.detectedReps.length - 1 });
}

// MARK: - Compare screen

function enterCompare() {
  $('setupView').classList.add('hidden');
  $('compareView').classList.remove('hidden');
  state.layout = 'split';
  state.mode = 'concentricOnset';
  state.anchorRPE = null;
  state.preAnchorOffset = undefined;
  $('anchorToggle').checked = false;
  $('anchorRow').classList.add('hidden');

  const pk = `${state.clipA?.pairToken || 'a'}:${state.clipB?.pairToken || 'b'}`;
  if (state.currentPairKey !== pk || !state.currentRunId) {
    state.currentPairKey = pk;
    state.currentRunId = generateRunId();
    state.currentRunFlagged = false;
    state.selectedFlagReasons = new Set();
  }
  updateFlagButton();

  updateLayoutButton();
  applyLayout();
  rebuildTimeline();
  updateRepPickers();
  updateStats();
  updateRotateButtons();
  logActiveComparison();
  clock.seek(0);
  clock.play(); // canvas playback: no autoplay restrictions, starts instantly
}

/** A clip was re-read in the background (e.g. turned upright): swap it in without leaving. */
function refreshCompare() {
  if (!state.clipA || !state.clipB || $('compareView').classList.contains('hidden')) return;
  applyLayout();
  rebuildTimeline();
  updateRepPickers();
  updateStats();
  updateRotateButtons();
  refreshInsights();
  logActiveComparison();
  clock.seek(0);
  clock.play();
}

function leaveCompare() {
  clock.pause();
  $('compareView').classList.add('hidden');
  $('setupView').classList.remove('hidden');
  setTileDone('a', state.clipA);
  setTileDone('b', state.clipB);
  updateSameVideoButton();
}

function initCompare() {
  $('newBtn').addEventListener('click', leaveCompare);
  $('layoutBtn').addEventListener('click', () => {
    state.layout = state.layout === 'ghost' ? 'split' : 'ghost';
    updateLayoutButton();
    applyLayout();
  });
  $('flagBtn').addEventListener('click', () => {
    clock.pause();
    openFlagSheet({ fromCompare: true });
  });
  $('rotA').addEventListener('click', (e) => { e.stopPropagation(); rotateTap('a'); });
  $('rotB').addEventListener('click', (e) => { e.stopPropagation(); rotateTap('b'); });
  $('shareBtn').addEventListener('click', () => { clock.pause(); openSheet('shareSheet'); resetExportUI(); });
  $('statsRow').addEventListener('click', () => { openSheet('insightsSheet'); refreshInsights(); });
  $('stage').addEventListener('click', (e) => {
    if (e.target.closest('.rep-pick, .pane-rot')) return;
    clock.toggle();
  });
  $('playBtn').addEventListener('click', () => clock.toggle());
  $('stepBack').addEventListener('click', () => { clock.pause(); clock.seek(clock.time - 1 / 30); });
  $('stepFwd').addEventListener('click', () => { clock.pause(); clock.seek(clock.time + 1 / 30); });
  $('speedBtn').addEventListener('click', () => {
    clock.speed = SPEEDS[(SPEEDS.indexOf(clock.speed) + 1) % SPEEDS.length];
    $('speedBtn').textContent = SPEED_LABEL[clock.speed];
  });
  $('pathBtn').addEventListener('click', () => {
    state.showPath = !state.showPath;
    $('pathBtn').classList.toggle('active', state.showPath);
    render(clock.time, clock.playing);
  });
  $('repPickA').addEventListener('click', () => cycleRep('a'));
  $('repPickB').addEventListener('click', () => cycleRep('b'));

  // Scrubber
  const track = $('scrubTrack');
  let dragging = false;
  let resumeAfter = false;
  const seekFromX = (x) => {
    const r = track.getBoundingClientRect();
    const f = Math.max(0, Math.min(1, (x - r.left) / Math.max(1, r.width)));
    clock.seek(f * clock.duration);
  };
  track.addEventListener('pointerdown', (e) => {
    dragging = true;
    resumeAfter = clock.playing;
    clock.pause();
    track.setPointerCapture(e.pointerId);
    seekFromX(e.clientX);
  });
  track.addEventListener('pointermove', (e) => { if (dragging) seekFromX(e.clientX); });
  const end = () => {
    if (!dragging) return;
    dragging = false;
    if (resumeAfter) clock.play();
  };
  track.addEventListener('pointerup', end);
  track.addEventListener('pointercancel', end);

  // Sheets
  document.querySelectorAll('[data-close]').forEach((b) => b.addEventListener('click', () => closeSheet(b.dataset.close)));
  document.querySelectorAll('.sheet').forEach((s) => s.addEventListener('click', (e) => { if (e.target === s) closeSheet(s.id); }));

  $('anchorToggle').addEventListener('change', (e) => {
    if (!state.clipA || !state.clipB) return;
    const cmp = currentComparison(null);
    if (e.target.checked) {
      state.preAnchorOffset = loadSavedOffset(cmp.profile.id);
      const initial = Math.max(5, Math.min(10, Math.round(cmp.resolvedRPEA * 2) / 2));
      $('anchorSlider').value = String(initial);
      $('anchorValue').textContent = initial.toFixed(1);
      state.anchorRPE = initial;
      saveSavedOffset(cmp.profile.id, initial - cmp.rawRPEA);
    } else {
      state.anchorRPE = null;
      if (state.preAnchorOffset !== undefined) {
        saveSavedOffset(cmp.profile.id, state.preAnchorOffset);
        state.preAnchorOffset = undefined;
      }
    }
    $('anchorRow').classList.toggle('hidden', !e.target.checked);
    updateStats();
    refreshInsights();
    logActiveComparison();
  });
  $('anchorSlider').addEventListener('input', (e) => {
    if (!state.clipA || !state.clipB) return;
    state.anchorRPE = parseFloat(e.target.value);
    $('anchorValue').textContent = state.anchorRPE.toFixed(1);
    const cmp = currentComparison(state.anchorRPE);
    saveSavedOffset(cmp.profile.id, cmp.appliedOffset);
    updateStats();
    refreshInsights();
    logActiveComparison();
  });
  $('resetCalBtn').addEventListener('click', () => {
    if (!state.clipA || !state.clipB) return;
    saveSavedOffset(currentComparison(null).profile.id, null);
    state.anchorRPE = null;
    state.preAnchorOffset = undefined;
    $('anchorToggle').checked = false;
    $('anchorRow').classList.add('hidden');
    updateStats();
    refreshInsights();
    logActiveComparison();
  });

  $('exportVideoBtn').addEventListener('click', onExportVideoClick);
  $('exportImageBtn').addEventListener('click', exportImage);

  let resizeRaf = 0;
  const onResize = () => {
    cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => applyLayout());
  };
  window.addEventListener('resize', onResize);
  window.addEventListener('orientationchange', onResize);
  document.addEventListener('visibilitychange', () => { if (document.hidden) clock.pause(); });
}

// MARK: - Layout: give the two lifters as many pixels as possible

/** The part of the (upright) frame that must stay visible: lifter, bar and plates. */
function roiFor(clip) {
  return clip?.detectedReps?.[clip.selectedRepIndex]?.roi || null;
}

/** Width ÷ height of a clip's region of interest, in real pixels. */
function roiAspect(clip) {
  const r = roiFor(clip) || { x0: 0, y0: 0, x1: 1, y1: 1 };
  const w = (r.x1 - r.x0) * (clip?.videoWidth || 9);
  const h = (r.y1 - r.y0) * (clip?.videoHeight || 16);
  return Math.max(0.2, Math.min(5, w / Math.max(1e-6, h)));
}

/** Pixel area the region of interest gets when fitted into a w×h pane. */
function shownArea(w, h, aspect) {
  const sw = Math.min(w, h * aspect);
  return sw * (sw / aspect);
}

/**
 * Pick side-by-side or stacked (whichever shows both lifters bigger) and size each pane to its
 * clip's shape, so neither video wastes space on black bars.
 */
function computePanes(W, H, layout, gap = PANE_GAP) {
  const aA = roiAspect(state.clipA);
  const aB = roiAspect(state.clipB);
  if (layout === 'ghost') {
    const full = { x: 0, y: 0, w: W, h: H };
    return { kind: 'ghost', a: full, b: full };
  }
  const clampF = (f) => Math.max(0.3, Math.min(0.7, f));
  // Side by side: full height, widths in proportion to each clip's shape.
  const sw = Math.max(1, W - gap);
  const fA = clampF(aA / (aA + aB));
  const side = {
    kind: 'side',
    a: { x: 0, y: 0, w: sw * fA, h: H },
    b: { x: sw * fA + gap, y: 0, w: sw * (1 - fA), h: H },
  };
  // Stacked: full width, heights in proportion to each clip's height-for-width.
  const sh = Math.max(1, H - gap);
  const gA = clampF((1 / aA) / (1 / aA + 1 / aB));
  const stack = {
    kind: 'stack',
    a: { x: 0, y: 0, w: W, h: sh * gA },
    b: { x: 0, y: sh * gA + gap, w: W, h: sh * (1 - gA) },
  };
  const score = (p) => {
    const A = shownArea(p.a.w, p.a.h, aA);
    const B = shownArea(p.b.w, p.b.h, aB);
    return A + B - 0.5 * Math.abs(A - B); // big, and fair to both reps
  };
  return score(side) * 1.05 >= score(stack) ? side : stack;
}

function applyLayout() {
  if (!state.clipA || !state.clipB) return;
  const stage = $('stage');
  const W = stage.clientWidth;
  const H = stage.clientHeight;
  if (!W || !H) return;
  const panes = computePanes(W, H, state.layout);
  state.panes = panes;
  const place = (el, r) => {
    el.style.left = `${Math.round(r.x)}px`;
    el.style.top = `${Math.round(r.y)}px`;
    el.style.width = `${Math.round(r.w)}px`;
    el.style.height = `${Math.round(r.h)}px`;
  };
  place($('paneA'), panes.a);
  place($('paneB'), panes.b);
  $('paneB').classList.toggle('hidden', panes.kind === 'ghost');
  stage.dataset.layout = panes.kind;
  render(clock.time, clock.playing);
}

function updateLayoutButton() {
  const ghost = state.layout === 'ghost';
  $('layoutBtn').classList.toggle('active', ghost);
  $('layoutBtn').setAttribute('aria-label', ghost ? 'Show reps separately' : 'Overlay reps');
}

// MARK: - Orientation fixes

function rotateButtonWanted(clip) {
  if (!clip) return false;
  const o = clip.orientation || {};
  return clip.rotationSource !== 'auto' || Boolean(o.sideways) || (o.confidence ?? 1) < 0.7 || clip.rotation !== 0;
}

function updateRotateButtons() {
  const same = sameVideo();
  ['a', 'b'].forEach((slot) => {
    const clip = getClip(slot);
    // Two reps from one video turn together: one button is enough.
    const show = rotateButtonWanted(clip) && !(same && slot === 'b');
    $(`rot${slot.toUpperCase()}`).classList.toggle('hidden', !show);
  });
}

function rotateTap(slot) {
  const clip = getClip(slot);
  if (!clip || !$(`paneBusy${slot.toUpperCase()}`).classList.contains('hidden')) return;
  // An auto-turned clip that is still wrong is almost always upside down → flip it; otherwise
  // step a quarter turn at a time.
  const step = clip.rotationSource === 'auto' && clip.orientation?.sideways ? 180 : 90;
  reorient(slot, clip.rotation + step, { source: 'manual' });
}

function setPaneBusy(slot, text) {
  const el = $(`paneBusy${slot.toUpperCase()}`);
  if (!el) return;
  el.textContent = text || '';
  el.classList.toggle('hidden', !text);
}

function rebuildTimeline() {
  if (!state.clipA || !state.clipB) return;
  state.mode = 'concentricOnset';
  state.timeline = buildTimeline(state.clipA, state.clipB, 'concentricOnset');
  clock.setDuration(state.timeline.duration);
  const tickPct = (state.timeline.syncAnchorMasterTime / state.timeline.duration) * 100;
  $('scrubTick').style.left = `${tickPct}%`;
  // Show the turnaround tick only when there is an eccentric descent before the upward lift
  // (squat/bench); on deadlifts, lift-off is already t = 0% at the left edge.
  $('scrubTick').classList.toggle('hidden', tickPct <= 1.5);
}

// MARK: - Rendering (pure function of master time)

function sizeCanvas(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return dpr;
}

function render(t, playing) {
  $('playBtn').classList.toggle('playing', Boolean(playing));
  const tl = state.timeline;
  if (!tl || !state.clipA || !state.clipB || $('compareView').classList.contains('hidden')) return;
  const s = tl.sample(t);

  const cA = $('canvasA');
  const dprA = sizeCanvas(cA);
  const ctxA = cA.getContext('2d');
  ctxA.fillStyle = '#000';
  ctxA.fillRect(0, 0, cA.width, cA.height);
  const full = { x: 0, y: 0, w: cA.width, h: cA.height };
  const fitA = drawClipFrame(ctxA, state.clipA.cache, s.timeA, full, 1, roiFor(state.clipA));
  if (state.panes?.kind === 'ghost') {
    const fitB = drawClipFrame(ctxA, state.clipB.cache, s.timeB, full, 0.5, roiFor(state.clipB));
    if (state.showPath) {
      drawBarPath(ctxA, state.clipA, s.timeA, fitA, COLOR.a, dprA, full);
      drawBarPath(ctxA, state.clipB, s.timeB, fitB, COLOR.b, dprA, full);
    }
  } else {
    if (state.showPath) drawBarPath(ctxA, state.clipA, s.timeA, fitA, COLOR.a, dprA, full);
    const cB = $('canvasB');
    const dprB = sizeCanvas(cB);
    const ctxB = cB.getContext('2d');
    ctxB.fillStyle = '#000';
    ctxB.fillRect(0, 0, cB.width, cB.height);
    const fullB = { x: 0, y: 0, w: cB.width, h: cB.height };
    const fitB = drawClipFrame(ctxB, state.clipB.cache, s.timeB, fullB, 1, roiFor(state.clipB));
    if (state.showPath) drawBarPath(ctxB, state.clipB, s.timeB, fitB, COLOR.b, dprB, fullB);
  }

  setChip($('chipA'), s.relToOnsetA, s.concentricElapsedA, s.isAFinished, 'a');
  setChip($('chipB'), s.relToOnsetB, s.concentricElapsedB, s.isBFinished, 'b');

  const pct = (t / Math.max(0.05, tl.duration)) * 100;
  $('scrubFill').style.width = `${pct}%`;
  $('scrubThumb').style.left = `${pct}%`;
  $('clockLabel').textContent = s.phaseProgress != null
    ? `${Math.round(s.phaseProgress * 100)}%`
    : signed(t - tl.syncAnchorMasterTime);
}

function setChip(el, rel, elapsed, finished, slot) {
  if (finished && elapsed != null) {
    el.textContent = `${elapsed.toFixed(2)}s ✓`;
    el.className = `time-chip mono done ${slot}`;
  } else if (elapsed != null) {
    el.textContent = `${elapsed.toFixed(2)}s`;
    el.className = 'time-chip mono';
  } else {
    el.textContent = `${Math.min(-0.01, rel).toFixed(2)}s`;
    el.className = 'time-chip mono pre';
  }
}

// MARK: - Speed & RPE (always on screen)

function speedText(m) {
  return m.meanConcentricVelocity != null ? `${m.meanConcentricVelocity.toFixed(2)} m/s` : `${m.concentricDuration.toFixed(2)} s lift`;
}

function updateStats() {
  if (!state.clipA || !state.clipB) return;
  const cmp = currentComparison();
  const { metricsA: mA, metricsB: mB } = cmp;
  $('rpeA').textContent = cmp.resolvedRPEA.toFixed(1);
  $('rpeB').textContent = cmp.resolvedRPEB.toFixed(1);
  // Only show m/s when BOTH clips were measured, so the two numbers are comparable.
  $('speedA').textContent = cmp.bothMetric ? speedText(mA) : `${mA.concentricDuration.toFixed(2)} s lift`;
  $('speedB').textContent = cmp.bothMetric ? speedText(mB) : `${mB.concentricDuration.toFixed(2)} s lift`;

  const d = cmp.deltaRPE;
  $('deltaMain').textContent = Math.abs(d) < 0.25 ? '≈ same' : `B ${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(1)}`;
  const useRomAdj = (cmp.romDiffPct || 0) >= 14;
  const pct = useRomAdj ? cmp.effortSpeedChangePct : cmp.relativeSpeedChangePct;
  $('deltaSub').textContent = Math.abs(pct) < 2
    ? (useRomAdj ? 'same effort' : 'same speed')
    : `B ${Math.abs(pct).toFixed(0)}% ${pct > 0 ? 'faster' : 'slower'}`;

  const unit = displayUnit();
  setE1rmLine($('e1rmA'), state.clipA, cmp.resolvedRPEA, unit);
  setE1rmLine($('e1rmB'), state.clipB, cmp.resolvedRPEB, unit);
}

function setE1rmLine(el, clip, rpe, unit) {
  const val = e1rmValue(clip, rpe, unit);
  const st = clip?.load?.status;
  el.classList.toggle('muted', val == null);
  el.classList.toggle('unsure', val != null && st === 'done' && clip.load.confidence < 0.45);
  if (val != null) el.textContent = `e1RM ${val} ${unit}`;
  else if (st === 'pending') el.textContent = 'Reading plates…';
  else el.textContent = '+ Add load';
}

function refreshInsights() {
  if (!state.clipA || !state.clipB || $('insightsSheet').classList.contains('hidden')) return;
  const cmp = currentComparison();
  const { metricsA: mA, metricsB: mB } = cmp;
  const d = cmp.deltaRPE;
  $('insightHeadline').textContent = Math.abs(d) < 0.25
    ? 'Both reps took about the same effort'
    : `Rep ${d > 0 ? 'B' : 'A'} was harder by ${Math.abs(d).toFixed(1)} RPE`;

  const notes = [];
  if (state.clipA.visionApplied || state.clipB.visionApplied) {
    const liftLabel = (state.clipA.liftType || state.clipB.liftType || '').replace(/_/g, ' ');
    notes.push(`Rep boundaries verified by Cloud Vision AI + sub-frame bar kinematics${liftLabel ? ` (${liftLabel})` : ''}.`);
  }
  if (cmp.relativeSpeedBasis === 'pose3D') {
    notes.push(`Bar speed is calibrated in 3D from body pose, projective barbell-center geometry & matching outer plates across A & B (A ${mA.meanConcentricVelocity.toFixed(2)} vs B ${mB.meanConcentricVelocity.toFixed(2)} m/s; bar travel A ${Math.round(mA.displacementMeters * 100)} cm · B ${Math.round(mB.displacementMeters * 100)} cm).`);
  } else if (cmp.relativeSpeedBasis === 'samePlate') {
    notes.push(`Relative bar speed is calculated mathematically from projective barbell-center tracking & matching outer plates across A & B (A ${mA.meanVelocityPlates.toFixed(2)} vs B ${mB.meanVelocityPlates.toFixed(2)} plate-Ø/s; bar travel A ${Math.round(mA.displacementMeters * 100)} cm · B ${Math.round(mB.displacementMeters * 100)} cm).`);
  } else if (cmp.relativeSpeedBasis === 'sameCamera') {
    notes.push('Both reps share the same camera & plates, so relative bar speed is exact from tracked bar travel ÷ ascent time.');
  } else {
    notes.push('A clear outer plate wasn\u2019t visible in both clips, so relative speed is estimated from ascent duration.');
  }
  if ((cmp.romDiffPct || 0) >= 14) {
    notes.push(`Bar travel differs by ${Math.round(cmp.romDiffPct)}% (e.g. stance or grip width), so RPE normalizes speed for range of motion.`);
  }
  const calSuffix = cmp.isAnchored
    ? ', calibrated to your Rep A RPE'
    : (cmp.isPersonalized ? ', personalized to you' : '');
  notes.push(`RPE is estimated from upward bar kinematics across the full lift with a trained ${cmp.profile.label} velocity profile${calSuffix}.`);
  $('insightNote').textContent = notes.join(' ');
  $('chartTitle').textContent = cmp.bothMetric ? 'Upward bar speed (m/s)' : 'Relative upward bar speed';

  const saved = loadSavedOffset(cmp.profile.id);
  const showSaved = saved != null && Math.abs(saved) >= 0.05 && !cmp.isAnchored;
  $('savedCalRow').classList.toggle('hidden', !showSaved);
  if (showSaved) {
    const sign = saved > 0 ? '+' : '−';
    $('savedCalLabel').textContent = `Calibrated to you (${sign}${Math.abs(saved).toFixed(1)} RPE on ${cmp.profile.label})`;
  }

  const fmtV = (v) => (v != null ? `${v.toFixed(2)} m/s` : '—');
  const unit = displayUnit();
  const loadCell = (clip) => loadText(clip, unit) ?? (clip.load?.status === 'pending' ? '…' : '—');
  const maxCell = (clip, rpe) => { const v = e1rmValue(clip, rpe, unit); return v != null ? `${v} ${unit}` : '—'; };
  const relPct = cmp.relativeSpeedChangePct;
  const relB = Math.abs(relPct) < 0.5
    ? '1.00× (same)'
    : `${cmp.relativeSpeedRatio.toFixed(2)}× (${relPct > 0 ? '+' : '−'}${Math.abs(relPct).toFixed(0)}%)`;
  const rows = [
    ['RPE (est.)', cmp.resolvedRPEA.toFixed(1), cmp.resolvedRPEB.toFixed(1)],
    ['Load', loadCell(state.clipA), loadCell(state.clipB)],
    ['Est. max', maxCell(state.clipA, cmp.resolvedRPEA), maxCell(state.clipB, cmp.resolvedRPEB)],
    ['Ascent time', `${mA.concentricDuration.toFixed(2)} s`, `${mB.concentricDuration.toFixed(2)} s`],
    ['Relative speed', '1.00×', relB],
  ];
  if ((cmp.romDiffPct || 0) >= 14) {
    const effPct = cmp.effortSpeedChangePct;
    const effB = Math.abs(effPct) < 0.5
      ? '1.00× (same)'
      : `${cmp.effortSpeedRatio.toFixed(2)}× (${effPct > 0 ? '+' : '−'}${Math.abs(effPct).toFixed(0)}%)`;
    rows.push(['ROM-adj. speed', '1.00×', effB]);
  }
  if (state.clipA.motionPattern !== 'concentricFirst' && state.clipB.motionPattern !== 'concentricFirst') {
    rows.push(['Descent time', `${mA.eccentricDuration.toFixed(2)} s`, `${mB.eccentricDuration.toFixed(2)} s`]);
  }
  if (cmp.bothMetric) {
    rows.push(['Mean speed', fmtV(mA.meanConcentricVelocity), fmtV(mB.meanConcentricVelocity)]);
    rows.push(['Peak speed', fmtV(mA.peakConcentricVelocity), fmtV(mB.peakConcentricVelocity)]);
    rows.push(['Slowest point', fmtV(mA.minStickingVelocity), fmtV(mB.minStickingVelocity)]);
    rows.push(['Bar travel', `${Math.round(mA.displacementMeters * 100)} cm`, `${Math.round(mB.displacementMeters * 100)} cm`]);
  }
  $('metricsBody').innerHTML = rows.map(([k, a, b]) => `<tr><td>${k}</td><td class="a">${a}</td><td class="b">${b}</td></tr>`).join('');
  renderLoadCard(unit);
  requestAnimationFrame(() => drawChart($('chart'), cmp));
}

function renderLoadCard(unit) {
  document.querySelectorAll('#unitToggle button').forEach((b) => b.classList.toggle('active', b.dataset.unit === unit));
  const lines = {};
  ['a', 'b'].forEach((slot) => {
    const clip = getClip(slot);
    const up = slot.toUpperCase();
    const input = $(`loadInput${up}`);
    $(`loadUnit${up}`).textContent = unit;
    if (document.activeElement !== input) {
      input.value = hasLoad(clip) ? fmtNum(roundLoad(fromKg(clip.load.kg, unit))) : '';
    }
    input.placeholder = clip?.load?.status === 'pending' ? 'reading…' : 'weight';
    const l = clip?.load;
    if (l?.status === 'done') {
      const via = l.source === 'local' ? ' · on-device AI' : '';
      lines[slot] = `${l.summary || 'read from the plates'}${via} · ${confidenceWord(l.confidence)}`;
    }
    else if (l?.status === 'manual') lines[slot] = 'entered by you';
    else if (l?.status === 'pending') lines[slot] = 'reading the plates…';
    else if (l?.status === 'error') lines[slot] = l.message;
  });
  const statusLines = [];
  if (sameVideo() && lines.a && lines.a === lines.b) statusLines.push(`A & B: ${lines.a}`);
  else ['a', 'b'].forEach((s) => { if (lines[s]) statusLines.push(`${s.toUpperCase()}: ${lines[s]}`); });
  const key = getApiKey();
  const hasAnyLocal = state.clipA?.load?.source === 'local' || state.clipB?.load?.source === 'local';
  if (!key && !hasAnyLocal) statusLines.unshift('Type the weight, or add a free Gemini key below for Cloud Vision verification.');
  $('loadStatus').textContent = statusLines.join('\n');
  const canReread = Boolean(
    state.clipA?.nativeStills || state.clipB?.nativeStills
    || (key && (state.clipA?.visionPayload || state.clipB?.visionPayload || state.clipA?.loadFrames || state.clipB?.loadFrames))
  );
  $('rereadBtn').classList.toggle('hidden', !canReread);
  $('keyRow').classList.toggle('hidden', Boolean(key));
  $('keySavedRow').classList.toggle('hidden', !key);
}

function sameVideo() { return Boolean(state.clipA && state.clipB && state.clipA.objectUrl === state.clipB.objectUrl); }

function initLoadCard() {
  ['a', 'b'].forEach((slot) => {
    const input = $(`loadInput${slot.toUpperCase()}`);
    const commit = () => {
      const clip = getClip(slot);
      if (!clip) return;
      const v = parseFloat(String(input.value).replace(',', '.'));
      const current = hasLoad(clip) ? roundLoad(fromKg(clip.load.kg, displayUnit())) : null;
      if ((Number.isFinite(v) && v > 0 ? v : null) === current) return;
      const unit = displayUnit();
      setManualLoad(clip, Number.isFinite(v) ? v : 0, unit);
      // Two reps from one video share the bar: typing A's weight fills B too (unless B was typed).
      const other = getClip(slot === 'a' ? 'b' : 'a');
      if (sameVideo() && (other.load?.source !== 'manual' || other.load.propagated)) setManualLoad(other, Number.isFinite(v) ? v : 0, unit, true);
      onLoadChanged();
    };
    input.addEventListener('change', commit);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') input.blur(); });
  });
  document.querySelectorAll('#unitToggle button').forEach((b) => b.addEventListener('click', () => {
    try { localStorage.setItem('rc_unit', b.dataset.unit); } catch { /* ignore */ }
    onLoadChanged();
  }));
  $('rereadBtn').addEventListener('click', () => {
    startLoadRead(state.clipA, { force: true });
    if (sameVideo()) shareLoad(state.clipB, state.clipA);
    else startLoadRead(state.clipB, { force: true });
    onLoadChanged();
  });
  const saveNewKey = (rawKey) => {
    const k = (rawKey || '').trim();
    if (!k) return;
    setApiKey(k);
    const needs = (c) => c && ((!hasLoad(c) && c.load?.status !== 'pending') || !c.visionApplied);
    if (needs(state.clipA)) startLoadRead(state.clipA);
    if (needs(state.clipB)) {
      if (sameVideo() && state.clipA.load?.status === 'pending') shareLoad(state.clipB, state.clipA);
      else startLoadRead(state.clipB);
    }
    onLoadChanged();
  };
  const clearKey = () => {
    setApiKey('');
    if (state.clipA && !hasLoad(state.clipA)) startLoadRead(state.clipA, { force: true });
    if (state.clipB && !hasLoad(state.clipB)) {
      if (sameVideo()) shareLoad(state.clipB, state.clipA);
      else startLoadRead(state.clipB, { force: true });
    }
    onLoadChanged();
  };
  $('keySaveBtn').addEventListener('click', () => {
    const k = $('keyInput').value.trim();
    if (!k) return;
    $('keyInput').value = '';
    saveNewKey(k);
  });
  $('keyRemoveBtn').addEventListener('click', clearKey);

  // Setup screen Cloud Vision AI pill & inline key drawer
  $('setupAiBtn')?.addEventListener('click', () => {
    $('setupKeyDrawer').classList.toggle('hidden');
    if (!$('setupKeyDrawer').classList.contains('hidden') && !getApiKey()) $('setupKeyInput').focus();
  });
  $('setupKeySaveBtn')?.addEventListener('click', () => {
    const val = $('setupKeyInput').value.trim();
    if (!val) return;
    $('setupKeyInput').value = '';
    $('setupKeyDrawer').classList.add('hidden');
    saveNewKey(val);
  });
  $('setupKeyInput')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') $('setupKeySaveBtn').click();
  });
  $('setupKeyRemoveBtn')?.addEventListener('click', () => {
    clearKey();
    $('setupKeyDrawer').classList.add('hidden');
  });

  updatePrivacyNote();
}

function drawChart(canvas, cmp) {
  const metric = Boolean(cmp?.bothMetric);
  const dpr = sizeCanvas(canvas);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const series = (clip, m) => {
    const anc = getRepAnchors(clip);
    const scale = metric
      ? (m.metersPerNormY || clip.plateCalibration?.metersPerNormY || 1)
      : (m?.plateUnitsPerNormY || 1);
    const out = [];
    for (let i = 0; i <= 48; i++) {
      const tt = (i / 48) * anc.conDuration;
      const p = interpolatePoint(clip.points, anc.bottom + tt);
      out.push({ t: tt, v: Math.max(0, (p?.velocityNormY ?? 0) * scale) });
    }
    return out;
  };
  const sA = series(state.clipA, cmp?.metricsA);
  const sB = series(state.clipB, cmp?.metricsB);
  const maxT = Math.max(sA[sA.length - 1].t, sB[sB.length - 1].t, 0.3);
  const maxV = Math.max(0.05, ...sA.map((p) => p.v), ...sB.map((p) => p.v)) * 1.15;
  const pad = { l: 34 * dpr, r: 8 * dpr, t: 8 * dpr, b: 20 * dpr };
  const W = canvas.width - pad.l - pad.r;
  const H = canvas.height - pad.t - pad.b;
  ctx.font = `600 ${10 * dpr}px "JetBrains Mono", monospace`;
  ctx.fillStyle = '#667085';
  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth = dpr;
  for (let i = 0; i <= 2; i++) {
    const y = pad.t + (i / 2) * H;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(canvas.width - pad.r, y);
    ctx.stroke();
    if (metric) {
      ctx.textAlign = 'right';
      ctx.fillText((maxV * (1 - i / 2)).toFixed(2), pad.l - 5 * dpr, y + 3 * dpr);
    }
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 3; i++) {
    ctx.textAlign = i === 0 ? 'left' : i === 3 ? 'right' : 'center';
    ctx.fillText(`${((i / 3) * maxT).toFixed(1)}s`, pad.l + (i / 3) * W, canvas.height - 5 * dpr);
  }
  const line = (pts, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4 * dpr;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = pad.l + (p.t / maxT) * W;
      const y = pad.t + (1 - p.v / maxV) * H;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  line(sB, COLOR.b);
  line(sA, COLOR.a);
}

// MARK: - Multi-rep clips (only shown when a clip has more than one rep)

function updateRepPickers() {
  ['a', 'b'].forEach((slot) => {
    const clip = getClip(slot);
    const el = $(`repPick${slot.toUpperCase()}`);
    if (!clip || clip.detectedReps.length < 2) {
      el.classList.add('hidden');
      return;
    }
    el.classList.remove('hidden');
    el.textContent = `Rep ${clip.selectedRepIndex + 1}/${clip.detectedReps.length} ›`;
  });
}

function cycleRep(slot) {
  const clip = getClip(slot);
  if (!clip || clip.detectedReps.length < 2) return;
  switchRep(slot, (clip.selectedRepIndex + 1) % clip.detectedReps.length, true);
}

async function switchRep(slot, idx, resume) {
  const clip = getClip(slot);
  if (!clip) return;
  const el = $(`repPick${slot.toUpperCase()}`);
  const wasPlaying = clock.playing;
  clock.pause();
  el.textContent = 'Loading…';
  clip.selectedRepIndex = idx;
  clip.markers = { ...clip.detectedReps[idx].markers };
  const video = createHelperVideo();
  await loadVideo(video, clip.objectUrl);
  const [w0, w1] = repWindow(clip);
  const cache = await decodeFrameWindow(video, w0, w1, { fps: 30, rotation: clip.rotation || 0 });
  video.removeAttribute('src');
  video.load();
  releaseFrameWindow(clip.cache);
  clip.cache = cache;
  updateRepPickers();
  if (state.clipA && state.clipB && !$('compareView').classList.contains('hidden')) {
    applyLayout();
    rebuildTimeline();
    updateStats();
    logActiveComparison();
    clock.seek(0);
    if (resume || wasPlaying) clock.play();
  }
}

// MARK: - Share (rendered from the in-memory frames: deterministic & fast)

function resetExportUI() {
  $('exportProgress').classList.add('hidden');
  $('exportStatus').classList.add('hidden');
  $('exportVideoBtn').disabled = false;
  $('exportVideoBtn').textContent = 'Save synced video';
  state.exportBlob = null;
}

/**
 * Share layout: 1080 wide, height chosen so both crops fill their panes (no black bars), with the
 * stats footer underneath.
 */
function compositeLayout() {
  const W = 1080;
  const G = 6;
  const cmp = currentComparison();
  const unit = displayUnit();
  const hasMax = e1rmValue(state.clipA, cmp.resolvedRPEA, unit) != null || e1rmValue(state.clipB, cmp.resolvedRPEB, unit) != null;
  const footer = hasMax ? 186 : 150;
  const aA = roiAspect(state.clipA);
  const aB = roiAspect(state.clipB);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const kind = state.layout === 'ghost' ? 'ghost' : (state.panes?.kind || 'side');
  let videoH;
  if (kind === 'ghost') videoH = clamp(W / aA, 540, 1500);
  else if (kind === 'side') videoH = clamp((W - G) / (aA + aB), 540, 1500);
  else videoH = clamp(W / aA + W / aB + G, 600, 1700);
  videoH = Math.round(videoH);
  const panes = computePanes(W, videoH, kind === 'ghost' ? 'ghost' : 'split', G);
  // computePanes may prefer the other arrangement for this canvas; keep what the user sees.
  const forced = kind === 'ghost' ? panes : forcePaneKind(W, videoH, kind, aA, aB, G);
  const H = Math.round((videoH + footer) / 2) * 2;
  return { W, H, footer: H - videoH, panes: forced };
}

function forcePaneKind(W, H, kind, aA, aB, G) {
  const clampF = (f) => Math.max(0.3, Math.min(0.7, f));
  if (kind === 'side') {
    const sw = W - G;
    const f = clampF(aA / (aA + aB));
    return { kind, a: { x: 0, y: 0, w: sw * f, h: H }, b: { x: sw * f + G, y: 0, w: sw * (1 - f), h: H } };
  }
  const sh = H - G;
  const g = clampF((1 / aA) / (1 / aA + 1 / aB));
  return { kind, a: { x: 0, y: 0, w: W, h: sh * g }, b: { x: 0, y: sh * g + G, w: W, h: sh * (1 - g) } };
}

function renderComposite(ctx, L, t) {
  const { W, H, footer } = L;
  const s = state.timeline.sample(t);
  const cmp = currentComparison();
  ctx.fillStyle = '#0B0D11';
  ctx.fillRect(0, 0, W, H);
  const unit = displayUnit();
  const maxA = e1rmValue(state.clipA, cmp.resolvedRPEA, unit);
  const maxB = e1rmValue(state.clipB, cmp.resolvedRPEB, unit);
  const panes = L.panes.kind === 'ghost'
    ? [{ slot: 'a', rect: L.panes.a }, { slot: 'b', rect: L.panes.b, alpha: 0.5 }]
    : [{ slot: 'a', rect: L.panes.a }, { slot: 'b', rect: L.panes.b }];
  panes.forEach(({ slot, rect, alpha }) => {
    const clip = getClip(slot);
    const time = slot === 'a' ? s.timeA : s.timeB;
    if (!alpha) {
      ctx.fillStyle = '#000';
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    }
    const fit = drawClipFrame(ctx, clip.cache, time, rect, alpha ?? 1, roiFor(clip));
    if (state.showPath) drawBarPath(ctx, clip, time, fit, COLOR[slot], 2, rect);
    if (!alpha) {
      ctx.fillStyle = COLOR[slot];
      ctx.beginPath();
      ctx.arc(rect.x + 30, rect.y + 30, 16, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#0B0D11';
      ctx.font = '800 18px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(slot.toUpperCase(), rect.x + 30, rect.y + 36);
      const rel = slot === 'a' ? s.relToOnsetA : s.relToOnsetB;
      const el = slot === 'a' ? s.concentricElapsedA : s.concentricElapsedB;
      const done = slot === 'a' ? s.isAFinished : s.isBFinished;
      const txt = done && el != null ? `${el.toFixed(2)}s ✓` : el != null ? `${el.toFixed(2)}s` : `${Math.min(-0.01, rel).toFixed(2)}s`;
      ctx.font = '700 22px "JetBrains Mono", monospace';
      const tw = ctx.measureText(txt).width + 22;
      ctx.fillStyle = done ? COLOR[slot] : 'rgba(9,11,15,0.88)';
      ctx.fillRect(rect.x + rect.w - tw - 12, rect.y + 12, tw, 36);
      ctx.fillStyle = done ? '#0B0D11' : '#fff';
      ctx.textAlign = 'left';
      ctx.fillText(txt, rect.x + rect.w - tw - 1, rect.y + 38);
    }
  });
  // Footer: RPE + speed for both
  const y0 = H - footer;
  const col = (slot, x, m, rpe, max) => {
    ctx.textAlign = 'left';
    ctx.fillStyle = COLOR[slot];
    ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`Rep ${slot.toUpperCase()}`, x, y0 + 42);
    ctx.fillStyle = '#F3F5F8';
    ctx.font = '800 46px "JetBrains Mono", monospace';
    ctx.fillText(`RPE ${rpe.toFixed(1)}`, x, y0 + 96);
    ctx.fillStyle = '#939CAD';
    ctx.font = '600 22px "JetBrains Mono", monospace';
    ctx.fillText(cmp.bothMetric ? speedText(m) : `${m.concentricDuration.toFixed(2)} s lift`, x, y0 + 130);
    if (max != null) {
      ctx.fillStyle = '#F3F5F8';
      ctx.font = '700 24px "JetBrains Mono", monospace';
      const label = `e1RM ${max} ${unit}`;
      ctx.fillText(label, x, y0 + 166);
      const labelW = ctx.measureText(label).width;
      const load = loadText(getClip(slot), unit);
      if (load) {
        ctx.fillStyle = '#939CAD';
        ctx.font = '600 18px "JetBrains Mono", monospace';
        ctx.fillText(`@ ${load}`, x + labelW + 12, y0 + 166);
      }
    }
  };
  col('a', 28, cmp.metricsA, cmp.resolvedRPEA, maxA);
  col('b', W / 2 + 14, cmp.metricsB, cmp.resolvedRPEB, maxB);
  ctx.fillStyle = '#667085';
  ctx.font = '700 16px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText('REPCOMPARE', W - 24, y0 + 40);
}

async function exportVideo() {
  if (!state.timeline) return;
  if (typeof MediaRecorder === 'undefined') {
    $('exportStatus').textContent = 'Video saving isn\u2019t supported in this browser — use Save this frame.';
    $('exportStatus').classList.remove('hidden');
    return;
  }
  const mime = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m)) || '';
  state.exportExt = mime.includes('mp4') ? 'mp4' : 'webm';
  const L = compositeLayout();
  const canvas = document.createElement('canvas');
  canvas.width = L.W;
  canvas.height = L.H;
  const ctx = canvas.getContext('2d');
  const stream = canvas.captureStream(30);
  const rec = mime ? new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 8_000_000 }) : new MediaRecorder(stream);
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data?.size) chunks.push(e.data); };
  const done = new Promise((r) => { rec.onstop = () => r(new Blob(chunks, { type: mime || 'video/mp4' })); });

  $('exportVideoBtn').disabled = true;
  $('exportVideoBtn').textContent = 'Rendering…';
  $('exportProgress').classList.remove('hidden');
  const fps = 30;
  const speed = clock.speed;
  const loops = 2;
  const perLoop = Math.max(2, Math.round((state.timeline.duration / speed) * fps));
  const holdFrames = Math.round(0.3 * fps);
  const total = (perLoop + holdFrames) * loops;
  rec.start();
  let k = 0;
  const startWall = performance.now();
  for (let loop = 0; loop < loops; loop++) {
    for (let i = 0; i < perLoop + holdFrames; i++) {
      const t = Math.min(state.timeline.duration, (Math.min(i, perLoop - 1) / fps) * speed);
      renderComposite(ctx, L, t);
      k++;
      $('exportProgressFill').style.width = `${Math.round((k / total) * 100)}%`;
      const target = startWall + (k * 1000) / fps;
      await new Promise((r) => setTimeout(r, Math.max(0, target - performance.now())));
    }
  }
  rec.stop();
  state.exportBlob = await done;
  $('exportVideoBtn').disabled = false;
  $('exportVideoBtn').textContent = 'Share video';
  $('exportStatus').textContent = 'Video ready.';
  $('exportStatus').classList.remove('hidden');
}

async function onExportVideoClick() {
  // iOS only opens the share sheet from a direct tap, so rendering and sharing are two taps.
  if (state.exportBlob) {
    await shareBlob(state.exportBlob, `RepCompare.${state.exportExt}`);
    return;
  }
  await exportVideo();
}

async function exportImage() {
  if (!state.timeline) return;
  const L = compositeLayout();
  const canvas = document.createElement('canvas');
  canvas.width = L.W;
  canvas.height = L.H;
  renderComposite(canvas.getContext('2d'), L, clock.time);
  const blob = await new Promise((r) => canvas.toBlob(r, 'image/png'));
  if (blob) await shareBlob(blob, 'RepCompare.png');
}

async function shareBlob(blob, name) {
  const file = new File([blob], name, { type: blob.type });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: 'RepCompare' });
      return;
    } catch (e) {
      if (e?.name === 'AbortError') return;
    }
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// MARK: - Telemetry & Flagging (Flight Recorder + Eval Flywheel)

function logActiveComparison({ immediateSync = false } = {}) {
  if (!state.clipA || !state.clipB || !state.currentRunId) return Promise.resolve(null);
  const cmp = currentComparison();
  const unit = displayUnit();
  const eA = e1rmValue(state.clipA, cmp.resolvedRPEA, unit);
  const eB = e1rmValue(state.clipB, cmp.resolvedRPEB, unit);
  return recordOrUpdateComparison({
    runId: state.currentRunId,
    state,
    cmp,
    unit,
    e1rmA: eA,
    e1rmB: eB,
    cloudVisionEnabled: Boolean(getApiKey()),
    immediateSync,
  }).catch((err) => {
    console.warn('[RepCompare] Telemetry log error', err);
    return null;
  });
}

function updateFlagButton() {
  const btn = $('flagBtn');
  if (!btn) return;
  btn.classList.toggle('flagged', Boolean(state.currentRunFlagged));
  btn.title = state.currentRunFlagged ? 'Flagged for eval (tap to edit)' : 'Flag issue';
}

function updateTelemetryStatusUI() {
  const cfg = getTelemetryConfig();
  const active = hasCloudTelemetrySink(cfg);
  const pill = $('setupTelemetryBtn');
  if (pill) {
    pill.classList.toggle('on', active);
    $('setupTelemetryLabel').textContent = active ? 'Telemetry · cloud sync' : 'Telemetry · local';
  }
  const sinkBadge = $('telemetrySinkBadge');
  if (sinkBadge) {
    sinkBadge.textContent = active ? 'Cloud sync on' : 'Local only';
    sinkBadge.className = `sync-badge${active ? ' ok' : ''}`;
  }
  const savedRow = $('telemetrySavedRow');
  const form = $('telemetryConfigForm');
  if (savedRow && form) {
    savedRow.classList.toggle('hidden', !active);
    form.classList.toggle('hidden', active);
    if (active) {
      $('telemetrySavedLabel').textContent = cfg.endpoint
        ? cfg.endpoint.replace(/^https?:\/\//, '').slice(0, 38)
        : cfg.ghRepo;
    }
  }
}

async function openFlagSheet({ fromCompare = true } = {}) {
  const hasActiveRun = Boolean(fromCompare && state.currentRunId && state.clipA && state.clipB);
  $('flagActiveSection').classList.toggle('hidden', !hasActiveRun);
  $('flagSheetTitle').textContent = hasActiveRun ? 'Flag comparison' : 'Telemetry & recent runs';
  $('flagFeedback').classList.add('hidden');

  if (hasActiveRun) {
    await logActiveComparison({ immediateSync: false });
    const rec = await getRunRecord(state.currentRunId);
    const existingFlag = rec?.trace?.flag || null;
    state.selectedFlagReasons = new Set(existingFlag?.reasons || []);
    $('flagNoteInput').value = existingFlag?.note || '';
    $('copyRunIdBtn').textContent = state.currentRunId;
    $('submitFlagBtn').textContent = existingFlag ? 'Update flag' : 'Flag & save for eval';
    renderFlagReasonChips();
    updateActiveRunSyncBadge(rec);
  }

  updateTelemetryStatusUI();
  await renderRecentRunsList();
  openSheet('flagSheet');
}

function updateActiveRunSyncBadge(rec) {
  const badge = $('runSyncBadge');
  if (!badge) return;
  const synced = Boolean(rec?.sync?.syncedAt && (rec.sync.syncedRev || 0) >= (rec.sync.rev || 1));
  if (synced) {
    badge.textContent = 'Synced to cloud ✓';
    badge.className = 'sync-badge ok';
  } else if (rec?.sync?.lastError) {
    badge.textContent = 'Saved locally (sync error)';
    badge.className = 'sync-badge warn';
  } else {
    badge.textContent = hasCloudTelemetrySink() ? 'Syncing…' : 'Logged on device';
    badge.className = 'sync-badge';
  }
}

function renderFlagReasonChips() {
  const grid = $('flagReasonGrid');
  if (!grid) return;
  grid.innerHTML = '';
  FLAG_REASONS.forEach((r) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.reason = r.id;
    const on = state.selectedFlagReasons.has(r.id);
    b.className = `flag-chip${on ? ' active' : ''}`;
    b.setAttribute('aria-pressed', String(on));
    b.textContent = r.label;
    b.addEventListener('click', () => {
      if (state.selectedFlagReasons.has(r.id)) state.selectedFlagReasons.delete(r.id);
      else state.selectedFlagReasons.add(r.id);
      renderFlagReasonChips();
    });
    grid.appendChild(b);
  });
}

async function renderRecentRunsList() {
  const wrap = $('recentRunsList');
  if (!wrap) return;
  const runs = await listRecentRuns(8);
  $('recentRunsCount').textContent = String(runs.length);
  wrap.innerHTML = '';
  if (runs.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'sheet-note small';
    empty.textContent = 'No comparisons logged yet on this device.';
    wrap.appendChild(empty);
    return;
  }
  runs.forEach((r) => {
    const row = document.createElement('div');
    row.className = 'recent-run-row';

    const main = document.createElement('div');
    main.className = 'recent-run-main';

    const top = document.createElement('div');
    top.className = 'recent-run-id mono';
    const idSpan = document.createElement('span');
    idSpan.textContent = r.runId;
    top.appendChild(idSpan);
    if (r.flagged) {
      const f = document.createElement('span');
      f.className = 'recent-run-flag';
      f.textContent = '⚑';
      top.appendChild(f);
    }

    const sub = document.createElement('div');
    sub.className = 'recent-run-sub';
    const rpeTxt = r.rpeA != null && r.rpeB != null ? `RPE ${r.rpeA.toFixed(1)} vs ${r.rpeB.toFixed(1)}` : '—';
    const syncTxt = r.synced ? 'Cloud ✓' : (r.syncError ? 'Local (retry)' : 'Local');
    sub.textContent = `${rpeTxt} · ${syncTxt}${r.flagReasons?.length ? ` · ${r.flagReasons.join(', ')}` : ''}`;

    main.appendChild(top);
    main.appendChild(sub);

    const dlBtn = document.createElement('button');
    dlBtn.type = 'button';
    dlBtn.className = 'link-btn';
    dlBtn.textContent = 'Bundle';
    dlBtn.addEventListener('click', async () => {
      const blob = await buildEvalBundleBlob(r.runId);
      if (blob) await shareBlob(blob, `${r.runId}.repcompare-eval.json`);
    });

    row.appendChild(main);
    row.appendChild(dlBtn);
    wrap.appendChild(row);
  });
}

function initFlagAndTelemetry() {
  $('setupTelemetryBtn')?.addEventListener('click', () => openFlagSheet({ fromCompare: false }));

  $('copyRunIdBtn')?.addEventListener('click', async () => {
    if (!state.currentRunId) return;
    try {
      await navigator.clipboard?.writeText(state.currentRunId);
      $('copyRunIdBtn').textContent = `${state.currentRunId} ✓`;
      setTimeout(() => {
        if ($('copyRunIdBtn') && state.currentRunId) $('copyRunIdBtn').textContent = state.currentRunId;
      }, 1200);
    } catch { /* ignore */ }
  });

  $('submitFlagBtn')?.addEventListener('click', async () => {
    if (!state.currentRunId) return;
    $('submitFlagBtn').disabled = true;
    try {
      await logActiveComparison({ immediateSync: false });
      const sample = state.timeline ? state.timeline.sample(clock.time) : null;
      const reasons = [...state.selectedFlagReasons];
      const note = $('flagNoteInput').value.trim();
      const { record, syncResult } = await flagComparisonRun(state.currentRunId, {
        reasons: reasons.length ? reasons : ['unspecified'],
        note,
        playheadMasterTime: clock.time,
        clipTimeA: sample?.timeA ?? null,
        clipTimeB: sample?.timeB ?? null,
        mode: state.mode,
        layout: state.panes?.kind || state.layout,
      });
      state.currentRunFlagged = true;
      updateFlagButton();
      updateActiveRunSyncBadge(record);
      const fb = $('flagFeedback');
      fb.classList.remove('hidden', 'warn');
      if (syncResult.synced) {
        fb.textContent = `✓ Flagged ${state.currentRunId} & synced to cloud telemetry.`;
      } else if (hasCloudTelemetrySink()) {
        fb.classList.add('warn');
        fb.textContent = `Flagged locally (${syncResult.error || 'cloud sync pending'}). You can also share the eval bundle below.`;
      } else {
        fb.textContent = `✓ Flagged ${state.currentRunId} on device. Connect cloud sync below or tap Share eval bundle.`;
      }
      $('submitFlagBtn').textContent = 'Update flag';
      await renderRecentRunsList();
    } finally {
      $('submitFlagBtn').disabled = false;
    }
  });

  $('exportBundleBtn')?.addEventListener('click', async () => {
    if (!state.currentRunId) return;
    await logActiveComparison({ immediateSync: false });
    const blob = await buildEvalBundleBlob(state.currentRunId);
    if (blob) await shareBlob(blob, `${state.currentRunId}.repcompare-eval.json`);
  });

  $('telemetrySaveBtn')?.addEventListener('click', async () => {
    const ghToken = $('telemetryTokenInput').value.trim();
    const ghRepo = $('telemetryRepoInput').value.trim();
    const endpoint = $('telemetryEndpointInput').value.trim();
    if (!ghToken && !endpoint) return;
    setTelemetryConfig({
      ghToken: ghToken || undefined,
      ghRepo: ghRepo || undefined,
      endpoint: endpoint || undefined,
    });
    $('telemetryTokenInput').value = '';
    updateTelemetryStatusUI();
    const statusEl = $('telemetrySyncStatus');
    statusEl.textContent = 'Syncing logged comparisons…';
    statusEl.classList.remove('hidden');
    const res = await syncAllPendingRuns();
    statusEl.textContent = res.failed
      ? `Synced ${res.synced}/${res.total} runs (${res.lastError || 'check token permissions'}).`
      : `✓ Connected (${res.synced} queued comparison${res.synced === 1 ? '' : 's'} synced).`;
    if (state.currentRunId) updateActiveRunSyncBadge(await getRunRecord(state.currentRunId));
    await renderRecentRunsList();
  });

  $('syncPendingBtn')?.addEventListener('click', async () => {
    const statusEl = $('telemetrySyncStatus');
    statusEl.textContent = 'Syncing pending runs…';
    statusEl.classList.remove('hidden');
    const res = await syncAllPendingRuns();
    statusEl.textContent = res.failed
      ? `Synced ${res.synced}/${res.total} (${res.lastError || 'sync error'}).`
      : (res.total === 0 ? '✓ All comparisons already synced.' : `✓ Synced ${res.synced} comparison${res.synced === 1 ? '' : 's'}.`);
    if (state.currentRunId) updateActiveRunSyncBadge(await getRunRecord(state.currentRunId));
    await renderRecentRunsList();
  });

  $('telemetryClearBtn')?.addEventListener('click', () => {
    setTelemetryConfig({ ghToken: '', ghRepo: '', endpoint: '' });
    $('telemetrySyncStatus').classList.add('hidden');
    updateTelemetryStatusUI();
  });

  onTelemetryChange(async () => {
    updateTelemetryStatusUI();
    if (!$('flagSheet').classList.contains('hidden')) {
      if (state.currentRunId) updateActiveRunSyncBadge(await getRunRecord(state.currentRunId));
      await renderRecentRunsList();
    }
  });

  renderFlagReasonChips();
  updateTelemetryStatusUI();
  // Quietly flush any offline-queued comparisons from prior sessions if a cloud sink is active.
  if (hasCloudTelemetrySink()) setTimeout(() => { syncAllPendingRuns().catch(() => {}); }, 1800);
}

// MARK: - Helpers

function openSheet(id) { $(id).classList.remove('hidden'); }
function closeSheet(id) { $(id).classList.add('hidden'); }
function getClip(slot) { return slot === 'a' ? state.clipA : state.clipB; }
function setClip(slot, clip) { if (slot === 'a') state.clipA = clip; else state.clipB = clip; }
function signed(v) { return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}s`; }

// Exposed for automated verification only
window.__rc = {
  state,
  clock,
  getClip,
  aspectFitRect,
  roiFor,
  computePanes,
  compositeLayout,
  renderComposite,
  reorient,
  applyLayout,
  telemetry: {
    listRecentRuns,
    getRunRecord,
    flagComparisonRun,
    syncAllPendingRuns,
    getTelemetryConfig,
    setTelemetryConfig,
    buildEvalBundleBlob,
  },
};

initSetup();
initCompare();
initLoadCard();
initFlagAndTelemetry();
