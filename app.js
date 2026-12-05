import {
  ALIGNMENT_MODES,
  getRepAnchors,
  buildTimeline,
  compareMetrics,
  primaryRepIndex,
  interpolatePoint,
  analyzeVideoAuto,
  autoCalibratePlate,
  seekVideoOnce,
  estimateOneRepMax,
} from './engine.js?v=9';
import {
  decodeFrameWindow,
  releaseFrameWindow,
  drawClipFrame,
  drawBarPath,
  MasterClock,
  aspectFitRect,
} from './player.js?v=9';
import {
  getApiKey,
  setApiKey,
  readLoadWithGemini,
  grabJpegBase64,
  toKg,
  fromKg,
} from './load.js?v=9';

// MARK: - State

const COLOR = { a: '#38BDF8', b: '#F59E0B' };
const SPEEDS = [0.5, 1, 0.25];
const SPEED_LABEL = { 0.5: '½×', 1: '1×', 0.25: '¼×' };
const LAYOUTS = ['side', 'stack', 'ghost'];
const MODE_TITLE = {
  concentricOnset: ['Drive sync', 'Real time · best for RPE'],
  repStart: ['Start sync', 'Real time · tempo'],
  lockout: ['Lockout sync', 'Real time · who drove first'],
  phaseNormalized: ['Phase sync', 'Time-warped · form & path'],
};

const state = {
  clipA: null,
  clipB: null,
  mode: 'concentricOnset',
  layout: 'side',
  showPath: true,
  anchorRPE: null,
  preAnchorOffset: undefined,
  timeline: null,
  jobs: { a: 0, b: 0 },
  exportBlob: null,
  exportExt: 'mp4',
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
  $('fileInputA').addEventListener('change', (e) => onFilePicked(e, 'a'));
  $('fileInputB').addEventListener('change', (e) => onFilePicked(e, 'b'));
  $('sameVideoBtn').addEventListener('click', compareRepsWithinA);
  $('resumeBtn').addEventListener('click', () => { if (state.clipA && state.clipB) enterCompare(); });

  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
  const standalone = window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
  if (isIOS && !standalone && !localStorage.getItem('rc_pwa_dismissed')) $('pwaHint').classList.remove('hidden');
  $('dismissPwaHint').addEventListener('click', () => {
    $('pwaHint').classList.add('hidden');
    localStorage.setItem('rc_pwa_dismissed', '1');
  });
}

function onFilePicked(event, slot) {
  const file = event.target.files?.[0];
  event.target.value = '';
  if (!file) return;
  ingest(slot, { file });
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
  $('setupError').classList.add('hidden');
  const old = getClip(slot);
  setClip(slot, null);
  if (old) disposeClip(old);
  updateSameVideoButton();
  setTileStatus(slot, 'Waiting…', 0.03);
  const run = workQueue.then(() => (token === state.jobs[slot] ? ingestNow(slot, opts, token) : null));
  workQueue = run.catch(() => {});
  return run;
}

async function ingestNow(slot, { file = null, fromClip = null, repIndex = null }, token) {

  try {
    let clip;
    const tStart = performance.now();
    const timings = {};
    const video = createHelperVideo();
    if (fromClip) {
      setTileStatus(slot, 'Preparing rep…', 0.05);
      await loadVideo(video, fromClip.objectUrl);
      clip = {
        ...fromClip,
        slot,
        cache: null,
        ownsUrl: false,
        points: fromClip.points.map((p) => ({ ...p })),
        detectedReps: fromClip.detectedReps.map((r) => ({ ...r, markers: { ...r.markers } })),
      };
      clip.selectedRepIndex = repIndex ?? clip.selectedRepIndex;
      clip.markers = { ...clip.detectedReps[clip.selectedRepIndex].markers };
    } else {
      setTileStatus(slot, 'Reading video…', 0.03);
      const objectUrl = URL.createObjectURL(file);
      await loadVideo(video, objectUrl);
      if (token !== state.jobs[slot]) return;
      const analysis = await analyzeVideoAuto(video, (f) => {
        if (token === state.jobs[slot]) setTileStatus(slot, 'Finding the rep…', 0.03 + f * 0.55);
      });
      if (token !== state.jobs[slot]) return;
      const idx = analysis.selectedRepIndex;
      clip = {
        slot,
        objectUrl,
        ownsUrl: true,
        duration: Math.max(0.2, video.duration || 1),
        videoWidth: video.videoWidth || 1080,
        videoHeight: video.videoHeight || 1920,
        motionPattern: analysis.motionPattern,
        points: analysis.points,
        hasReliableBarTrack: analysis.hasReliableBarTrack,
        detectedReps: analysis.detectedReps,
        selectedRepIndex: idx,
        markers: { ...analysis.markers },
        plateCalibration: null,
        cache: null,
        debugSignal: { source: analysis.repSignalSource, flow: analysis.flowPoints, rep: analysis.repSignal },
      };

      timings.analyze = Math.round(performance.now() - tStart);
      setTileStatus(slot, 'Measuring bar speed…', 0.6);
      const cal = await autoCalibratePlate(video, {
        bottomTime: clip.markers.concentricOnset,
        topTime: clip.markers.lockout,
        trackPoints: clip.points,
      });
      if (token !== state.jobs[slot]) return;
      if (cal && !cal.failed) {
        const { debug, ...clean } = cal;
        clip.plateCalibration = clean;
      }
      clip.plateFailReason = cal?.failed ? cal.reason : null;
      console.info(`[RepCompare] Clip ${slot.toUpperCase()}`, JSON.stringify({
        pattern: clip.motionPattern,
        markers: clip.markers,
        barTrack: clip.hasReliableBarTrack,
        plate: clip.plateCalibration ? { romMeters: clip.plateCalibration.romMeters, metersPerNormY: clip.plateCalibration.metersPerNormY } : `none (${cal?.reason})`,
        plateDebug: cal?.debug?.measurements?.map((x) => [x.frac, +x.ratio.toFixed(3), +x.coverage.toFixed(2)]),
      }));
    }

    await seekVideoOnce(video, clip.markers.concentricOnset);
    clip.thumbnailUrl = captureThumb(video);
    if (!fromClip) {
      // Two stills for reading the plates: drive start and lockout (plates in clear view at both).
      try {
        const frames = [grabJpegBase64(video)];
        await seekVideoOnce(video, clip.markers.lockout);
        frames.push(grabJpegBase64(video));
        clip.loadFrames = frames;
      } catch { clip.loadFrames = null; }
    }

    timings.plate = Math.round(performance.now() - tStart);
    setTileStatus(slot, 'Preparing playback…', 0.66);
    const [w0, w1] = repWindow(clip);
    clip.cache = await decodeFrameWindow(video, w0, w1, {
      fps: 30,
      onProgress: (f) => { if (token === state.jobs[slot]) setTileStatus(slot, null, 0.66 + f * 0.34); },
    });
    // Free the decoder — playback never needs the <video> again.
    video.removeAttribute('src');
    video.load();
    if (token !== state.jobs[slot]) { releaseFrameWindow(clip.cache); return; }

    timings.total = Math.round(performance.now() - tStart);
    clip.timings = timings;
    setClip(slot, clip);
    if (fromClip) shareLoad(clip, fromClip);
    else startLoadRead(clip);
    setTileDone(slot, clip);
    updateSameVideoButton();
    if (state.clipA && state.clipB) enterCompare();
  } catch (err) {
    console.error(err);
    if (token !== state.jobs[slot]) return;
    setTileDone(slot, null);
    $('setupError').textContent = err?.message || 'Could not read this video.';
    $('setupError').classList.remove('hidden');
  }
}

function captureThumb(video) {
  const c = document.createElement('canvas');
  const s = Math.min(1, 360 / Math.max(1, video.videoWidth || 360));
  c.width = Math.max(60, Math.round((video.videoWidth || 270) * s));
  c.height = Math.max(60, Math.round((video.videoHeight || 480) * s));
  c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.8);
}

function disposeClip(clip) {
  releaseFrameWindow(clip.cache);
  clip.loadReq = (clip.loadReq || 0) + 1; // ignore any in-flight load reading
  const other = getClip(clip.slot === 'a' ? 'b' : 'a');
  if (clip.ownsUrl && clip.objectUrl && clip.objectUrl !== other?.objectUrl) URL.revokeObjectURL(clip.objectUrl);
}

// MARK: - Load & estimated max

/** Kick off (or redo) the AI plate reading for a clip. Never blocks the UI. */
function startLoadRead(clip, { force = false } = {}) {
  if (!clip) return;
  if (!force && clip.load?.source === 'manual') return;
  const req = (clip.loadReq = (clip.loadReq || 0) + 1);
  if (!clip.loadFrames?.length) { clip.load = { status: 'none' }; return; }
  const key = getApiKey();
  if (!key) { clip.load = { status: 'nokey' }; return; }
  clip.load = { status: 'pending' };
  clip.loadPromise = readLoadWithGemini(clip.loadFrames, key)
    .then((r) => {
      if (clip.loadReq !== req) return;
      clip.load = { status: 'done', source: 'ai', kg: r.kg, unit: r.unit, confidence: r.confidence, summary: r.summary, model: r.model };
      console.info(`[RepCompare] Load ${clip.slot.toUpperCase()}`, JSON.stringify(clip.load));
    })
    .catch((err) => {
      if (clip.loadReq !== req) return;
      console.warn('[RepCompare] Load reading failed', err);
      clip.load = { status: 'error', message: err?.message || 'Couldn\u2019t read the load.', fatal: Boolean(err?.fatal) };
    })
    .finally(onLoadChanged);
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
}

function updatePrivacyNote() {
  $('setupFoot').textContent = getApiKey()
    ? 'Videos are analyzed on your phone. Two still frames per video go to Google Gemini to read the plates.'
    : 'Everything runs on your phone. Nothing is uploaded.';
}

function updateSameVideoButton() {
  const btn = $('sameVideoBtn');
  const a = state.clipA;
  const show = Boolean(a && !state.clipB && a.detectedReps.length > 1 && state.jobs.b >= 0);
  btn.classList.toggle('hidden', !show);
  $('resumeBtn').classList.toggle('hidden', !(state.clipA && state.clipB));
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
  const portrait = state.clipA.videoHeight > state.clipA.videoWidth && state.clipB.videoHeight > state.clipB.videoWidth;
  setLayout(portrait ? 'side' : 'stack');
  state.mode = 'concentricOnset';
  state.anchorRPE = null;
  state.preAnchorOffset = undefined;
  $('anchorToggle').checked = false;
  $('anchorRow').classList.add('hidden');
  renderModeBar();
  rebuildTimeline();
  updateRepPickers();
  updateStats();
  clock.seek(0);
  clock.play(); // canvas playback: no autoplay restrictions, starts instantly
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
    setLayout(LAYOUTS[(LAYOUTS.indexOf(state.layout) + 1) % LAYOUTS.length]);
  });
  $('shareBtn').addEventListener('click', () => { clock.pause(); openSheet('shareSheet'); resetExportUI(); });
  $('statsRow').addEventListener('click', () => { openSheet('insightsSheet'); refreshInsights(); });
  $('stage').addEventListener('click', (e) => {
    if (e.target.closest('.rep-pick')) return;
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
  });
  $('anchorSlider').addEventListener('input', (e) => {
    if (!state.clipA || !state.clipB) return;
    state.anchorRPE = parseFloat(e.target.value);
    $('anchorValue').textContent = state.anchorRPE.toFixed(1);
    const cmp = currentComparison(state.anchorRPE);
    saveSavedOffset(cmp.profile.id, cmp.appliedOffset);
    updateStats();
    refreshInsights();
  });
  $('resetCalBtn').addEventListener('click', () => {
    if (!state.clipA || !state.clipB) return;
    const cmp = currentComparison(null);
    saveSavedOffset(cmp.profile.id, null);
    state.anchorRPE = null;
    state.preAnchorOffset = undefined;
    $('anchorToggle').checked = false;
    $('anchorRow').classList.add('hidden');
    updateStats();
    refreshInsights();
  });

  $('exportVideoBtn').addEventListener('click', onExportVideoClick);
  $('exportImageBtn').addEventListener('click', exportImage);

  window.addEventListener('resize', () => render(clock.time, clock.playing));
  document.addEventListener('visibilitychange', () => { if (document.hidden) clock.pause(); });
}

function setLayout(layout) {
  state.layout = layout;
  $('stage').className = `stage ${layout}`;
  $('paneB').classList.toggle('hidden', layout === 'ghost');
  render(clock.time, clock.playing);
}

function renderModeBar() {
  const bar = $('modeBar');
  bar.innerHTML = '';
  ALIGNMENT_MODES.forEach((m) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.role = 'tab';
    b.className = `seg${state.mode === m.id ? ' active' : ''}`;
    b.textContent = m.shortTitle;
    b.setAttribute('aria-selected', String(state.mode === m.id));
    b.addEventListener('click', () => {
      if (state.mode === m.id) return;
      state.mode = m.id;
      renderModeBar();
      rebuildTimeline();
      clock.seek(0);
      clock.play();
    });
    bar.appendChild(b);
  });
  const [title, sub] = MODE_TITLE[state.mode];
  $('topTitle').textContent = title;
  $('topSub').textContent = sub;
}

function rebuildTimeline() {
  if (!state.clipA || !state.clipB) return;
  state.timeline = buildTimeline(state.clipA, state.clipB, state.mode);
  clock.setDuration(state.timeline.duration);
  const tickPct = (state.timeline.syncAnchorMasterTime / state.timeline.duration) * 100;
  $('scrubTick').style.left = `${tickPct}%`;
  $('scrubTick').classList.toggle('hidden', state.mode === 'phaseNormalized');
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
  const fitA = drawClipFrame(ctxA, state.clipA.cache, s.timeA, full, 1, viewFor(state.clipA));
  if (state.layout === 'ghost') {
    const fitB = drawClipFrame(ctxA, state.clipB.cache, s.timeB, full, 0.5, viewFor(state.clipB));
    if (state.showPath) {
      drawBarPath(ctxA, state.clipA, s.timeA, fitA, COLOR.a, dprA);
      drawBarPath(ctxA, state.clipB, s.timeB, fitB, COLOR.b, dprA);
    }
  } else {
    if (state.showPath) drawBarPath(ctxA, state.clipA, s.timeA, fitA, COLOR.a, dprA);
    const cB = $('canvasB');
    const dprB = sizeCanvas(cB);
    const ctxB = cB.getContext('2d');
    ctxB.fillStyle = '#000';
    ctxB.fillRect(0, 0, cB.width, cB.height);
    const fitB = drawClipFrame(ctxB, state.clipB.cache, s.timeB, { x: 0, y: 0, w: cB.width, h: cB.height }, 1, viewFor(state.clipB));
    if (state.showPath) drawBarPath(ctxB, state.clipB, s.timeB, fitB, COLOR.b, dprB);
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

/** Framing focus: where the bar travels during the rep (falls back to frame centre). */
function viewFor(clip) {
  if (!clip) return null;
  if (!clip.view || clip.view.repIndex !== clip.selectedRepIndex) {
    let fx = 0.5;
    let fy = 0.5;
    const m = clip.markers;
    const pts = (clip.points || []).filter((p) => p.time >= m.repStart && p.time <= m.lockout);
    if (clip.hasReliableBarTrack && pts.length > 3) {
      const xs = pts.map((p) => p.x);
      const ys = pts.map((p) => 1 - p.y);
      // The tracked point is often a plate at one end of the bar: lean halfway back toward the
      // frame centre so the lifter stays in shot.
      fx = 0.5 * ((Math.min(...xs) + Math.max(...xs)) / 2) + 0.25;
      fy = 0.5 * ((Math.min(...ys) + Math.max(...ys)) / 2) + 0.25;
    }
    clip.view = { repIndex: clip.selectedRepIndex, fx, fy, maxZoom: 1.4 };
  }
  return clip.view;
}

// MARK: - Speed & RPE (always on screen)

function speedText(m) {
  return m.meanConcentricVelocity != null ? `${m.meanConcentricVelocity.toFixed(2)} m/s` : `${m.concentricDuration.toFixed(2)} s drive`;
}

function updateStats() {
  if (!state.clipA || !state.clipB) return;
  const cmp = currentComparison();
  const { metricsA: mA, metricsB: mB } = cmp;
  $('rpeA').textContent = cmp.resolvedRPEA.toFixed(1);
  $('rpeB').textContent = cmp.resolvedRPEB.toFixed(1);
  // Only show m/s when BOTH clips were measured, so the two numbers are comparable.
  $('speedA').textContent = cmp.bothMetric ? speedText(mA) : `${mA.concentricDuration.toFixed(2)} s drive`;
  $('speedB').textContent = cmp.bothMetric ? speedText(mB) : `${mB.concentricDuration.toFixed(2)} s drive`;

  const d = cmp.deltaRPE;
  $('deltaMain').textContent = Math.abs(d) < 0.25 ? '≈ same' : `B ${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(1)}`;
  const pct = cmp.bothMetric
    ? ((mB.meanConcentricVelocity / Math.max(1e-3, mA.meanConcentricVelocity)) - 1) * 100
    : cmp.durationSpeedChangePct;
  $('deltaSub').textContent = Math.abs(pct) < 2 ? 'same speed' : `B ${Math.abs(pct).toFixed(0)}% ${pct > 0 ? 'faster' : 'slower'}`;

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
  if (cmp.bothMetric) {
    notes.push(`Bar speed measured from the 450 mm plate, found automatically (bar travel A ${Math.round(mA.displacementMeters * 100)} cm · B ${Math.round(mB.displacementMeters * 100)} cm).`);
  } else {
    notes.push('A full 450 mm plate wasn\u2019t visible in both clips, so speed is estimated from rep timing.');
  }
  const calSuffix = cmp.isAnchored
    ? ', calibrated to your Rep A RPE'
    : (cmp.isPersonalized ? ', personalized to you' : '');
  notes.push(`RPE is estimated from mean drive speed with a trained ${cmp.profile.label} velocity profile${calSuffix}.`);
  $('insightNote').textContent = notes.join(' ');
  $('chartTitle').textContent = cmp.bothMetric ? 'Bar speed through the drive (m/s)' : 'Relative bar speed through the drive';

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
  const rows = [
    ['RPE (est.)', cmp.resolvedRPEA.toFixed(1), cmp.resolvedRPEB.toFixed(1)],
    ['Load', loadCell(state.clipA), loadCell(state.clipB)],
    ['Est. max', maxCell(state.clipA, cmp.resolvedRPEA), maxCell(state.clipB, cmp.resolvedRPEB)],
    ['Drive time', `${mA.concentricDuration.toFixed(2)} s`, `${mB.concentricDuration.toFixed(2)} s`],
  ];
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
  requestAnimationFrame(() => drawChart($('chart'), cmp.bothMetric));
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
    if (l?.status === 'done') lines[slot] = `${l.summary || 'read from the plates'} · ${confidenceWord(l.confidence)}`;
    else if (l?.status === 'manual') lines[slot] = 'entered by you';
    else if (l?.status === 'pending') lines[slot] = 'reading the plates…';
    else if (l?.status === 'error') lines[slot] = l.message;
  });
  const statusLines = [];
  if (sameVideo() && lines.a && lines.a === lines.b) statusLines.push(`A & B: ${lines.a}`);
  else ['a', 'b'].forEach((s) => { if (lines[s]) statusLines.push(`${s.toUpperCase()}: ${lines[s]}`); });
  const key = getApiKey();
  if (!key) statusLines.unshift('Type the weight, or add a free Gemini key below and the plates are read automatically.');
  $('loadStatus').textContent = statusLines.join('\n');
  const canReread = Boolean(key && (state.clipA?.loadFrames || state.clipB?.loadFrames));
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
  $('keySaveBtn').addEventListener('click', () => {
    const k = $('keyInput').value.trim();
    if (!k) return;
    setApiKey(k);
    $('keyInput').value = '';
    // Read any clip that doesn't have a load yet.
    const needs = (c) => c && !hasLoad(c) && c.load?.status !== 'pending';
    if (needs(state.clipA)) startLoadRead(state.clipA);
    if (needs(state.clipB)) {
      if (sameVideo() && state.clipA.load?.status === 'pending') shareLoad(state.clipB, state.clipA);
      else startLoadRead(state.clipB);
    }
    onLoadChanged();
  });
  $('keyRemoveBtn').addEventListener('click', () => {
    setApiKey('');
    [state.clipA, state.clipB].forEach((c) => { if (c && !hasLoad(c)) { c.loadReq = (c.loadReq || 0) + 1; c.load = { status: 'nokey' }; } });
    onLoadChanged();
  });
  updatePrivacyNote();
}

function drawChart(canvas, metric) {
  const dpr = sizeCanvas(canvas);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const series = (clip) => {
    const anc = getRepAnchors(clip);
    const scale = metric ? clip.plateCalibration.metersPerNormY : 1;
    const out = [];
    for (let i = 0; i <= 48; i++) {
      const tt = (i / 48) * anc.conDuration;
      const p = interpolatePoint(clip.points, anc.bottom + tt);
      out.push({ t: tt, v: Math.max(0, (p?.velocityNormY ?? 0) * scale) });
    }
    return out;
  };
  const sA = series(state.clipA);
  const sB = series(state.clipB);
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
  const cache = await decodeFrameWindow(video, w0, w1, { fps: 30 });
  video.removeAttribute('src');
  video.load();
  releaseFrameWindow(clip.cache);
  clip.cache = cache;
  updateRepPickers();
  if (state.clipA && state.clipB && !$('compareView').classList.contains('hidden')) {
    rebuildTimeline();
    updateStats();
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

function compositeSize() {
  return state.layout === 'side' ? [1080, 1350] : [720, 1280];
}

function renderComposite(ctx, W, H, t) {
  const s = state.timeline.sample(t);
  const cmp = currentComparison();
  ctx.fillStyle = '#0B0D11';
  ctx.fillRect(0, 0, W, H);
  const unit = displayUnit();
  const maxA = e1rmValue(state.clipA, cmp.resolvedRPEA, unit);
  const maxB = e1rmValue(state.clipB, cmp.resolvedRPEB, unit);
  const footer = maxA != null || maxB != null ? 186 : 150;
  const area = { x: 0, y: 0, w: W, h: H - footer };
  const panes = [];
  if (state.layout === 'side') {
    panes.push({ slot: 'a', rect: { x: 0, y: 0, w: W / 2 - 3, h: area.h } });
    panes.push({ slot: 'b', rect: { x: W / 2 + 3, y: 0, w: W / 2 - 3, h: area.h } });
  } else if (state.layout === 'stack') {
    panes.push({ slot: 'a', rect: { x: 0, y: 0, w: W, h: area.h / 2 - 3 } });
    panes.push({ slot: 'b', rect: { x: 0, y: area.h / 2 + 3, w: W, h: area.h / 2 - 3 } });
  } else {
    panes.push({ slot: 'a', rect: area });
    panes.push({ slot: 'b', rect: area, alpha: 0.5 });
  }
  panes.forEach(({ slot, rect, alpha }) => {
    const clip = getClip(slot);
    const time = slot === 'a' ? s.timeA : s.timeB;
    if (!alpha) {
      ctx.fillStyle = '#000';
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    }
    const fit = drawClipFrame(ctx, clip.cache, time, rect, alpha ?? 1, viewFor(clip));
    if (state.showPath) drawBarPath(ctx, clip, time, fit, COLOR[slot], 2);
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
    ctx.fillText(cmp.bothMetric ? speedText(m) : `${m.concentricDuration.toFixed(2)} s drive`, x, y0 + 130);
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
  const [W, H] = compositeSize();
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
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
      renderComposite(ctx, W, H, t);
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
  const [W, H] = compositeSize();
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  renderComposite(canvas.getContext('2d'), W, H, clock.time);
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

// MARK: - Helpers

function openSheet(id) { $(id).classList.remove('hidden'); }
function closeSheet(id) { $(id).classList.add('hidden'); }
function getClip(slot) { return slot === 'a' ? state.clipA : state.clipB; }
function setClip(slot, clip) { if (slot === 'a') state.clipA = clip; else state.clipB = clip; }
function signed(v) { return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}s`; }

// Exposed for automated verification only
window.__rc = { state, clock, getClip, aspectFitRect };

initSetup();
initCompare();
initLoadCard();
