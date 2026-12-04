import {
  LIFT_TYPES,
  ALIGNMENT_MODES,
  getRepAnchors,
  buildTimeline,
  compareMetrics,
  clampMarkers,
  detectReps,
  primaryRepIndex,
  interpolatePoint,
  seekVideoOnce,
  analyzeVideoAuto,
  trackPlateZNCC,
} from './engine.js';

// MARK: - Application State

const state = {
  liftType: 'squat',
  alignmentMode: 'concentricOnset',
  layout: 'stacked',
  playbackSpeed: 1.0,
  isLooping: true,
  showBarPath: true,
  ghostOpacity: 0.5,
  manualOffsetB: 0,
  useAnchoredRPE: false,
  anchorClipARPE: 7.5,

  clipA: null,
  clipB: null,
  timeline: null,
  masterTime: 0,
  isPlaying: false,

  // Sheet sub-state
  markerSlot: 'a',
  activeMarkerKey: 'concentricOnset',
  plateSlot: 'a',
  plateFrameTime: 0,
  plateCenterX: 0.5,
  plateCenterY: 0.5,
  plateRadiusFrac: 0.13,
  plateDiameterMM: 450,
  exportedBlob: null,
  exportedExt: 'mp4',
};

const SPEEDS = [1.0, 0.5, 0.25];
let rafId = null;
let lastRafWall = 0;
let lastRateA = 0;
let lastRateB = 0;
let playbackToken = 0;
let videosUnlocked = false;

// Hidden decoder videos so background analysis / previewing never disturbs live playback
const helperVideoA = createHelperVideo();
const helperVideoB = createHelperVideo();

function createHelperVideo() {
  const v = document.createElement('video');
  v.muted = true;
  v.playsInline = true;
  v.setAttribute('playsinline', '');
  v.setAttribute('webkit-playsinline', '');
  v.preload = 'auto';
  return v;
}

// MARK: - DOM References

const $ = (id) => document.getElementById(id);

const els = {
  setupView: $('setupView'),
  workspaceView: $('workspaceView'),
  pwaHintBanner: $('pwaHintBanner'),
  dismissPwaHint: $('dismissPwaHint'),
  liftPills: $('liftPills'),
  workspaceLiftSelect: $('workspaceLiftSelect'),
  duplicateAToBBtn: $('duplicateAToBBtn'),
  duplicateSubtext: $('duplicateSubtext'),
  openWorkspaceBtn: $('openWorkspaceBtn'),
  backToClipsBtn: $('backToClipsBtn'),
  openExportBtn: $('openExportBtn'),

  videoStage: $('videoStage'),
  paneA: $('paneA'),
  paneB: $('paneB'),
  videoA: $('videoA'),
  videoB: $('videoB'),
  pathCanvasA: $('pathCanvasA'),
  pathCanvasB: $('pathCanvasB'),
  hudLabelA: $('hudLabelA'),
  hudLabelB: $('hudLabelB'),
  stopwatchA: $('stopwatchA'),
  stopwatchB: $('stopwatchB'),
  barLegendA: $('barLegendA'),
  barLegendB: $('barLegendB'),
  velBadgeA: $('velBadgeA'),
  velBadgeB: $('velBadgeB'),

  ghostSliderRow: $('ghostSliderRow'),
  ghostSlider: $('ghostSlider'),
  ghostPctLabel: $('ghostPctLabel'),

  alignmentPills: $('alignmentPills'),
  modeHint: $('modeHint'),
  manualOffsetRow: $('manualOffsetRow'),
  manualMinusFrame: $('manualMinusFrame'),
  manualOffsetSlider: $('manualOffsetSlider'),
  manualPlusFrame: $('manualPlusFrame'),
  manualOffsetValue: $('manualOffsetValue'),

  anchorJumpBtn: $('anchorJumpBtn'),
  deltaPillBtn: $('deltaPillBtn'),
  scrubberTrack: $('scrubberTrack'),
  scrubberFill: $('scrubberFill'),
  scrubberAnchorTick: $('scrubberAnchorTick'),
  scrubberThumb: $('scrubberThumb'),

  speedBtn: $('speedBtn'),
  stepBackBtn: $('stepBackBtn'),
  playPauseBtn: $('playPauseBtn'),
  stepFwdBtn: $('stepFwdBtn'),
  loopBtn: $('loopBtn'),

  dockMarkersBtn: $('dockMarkersBtn'),
  dockPlateBtn: $('dockPlateBtn'),
  dockMetricsBtn: $('dockMetricsBtn'),
  dockPathBtn: $('dockPathBtn'),
};

// MARK: - Initialization

function init() {
  initPwaHint();
  renderLiftControls();
  renderAlignmentPills();
  wireSetupEvents();
  wireWorkspaceEvents();
  wireMarkersSheet();
  wirePlateSheet();
  wireMetricsSheet();
  wireExportSheet();
}

function initPwaHint() {
  const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);
  const isStandalone = window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
  if (isIOS && !isStandalone && !localStorage.getItem('rc_pwa_dismissed')) {
    els.pwaHintBanner.classList.remove('hidden');
  }
  els.dismissPwaHint.addEventListener('click', () => {
    els.pwaHintBanner.classList.add('hidden');
    localStorage.setItem('rc_pwa_dismissed', '1');
  });
}

function renderLiftControls() {
  els.liftPills.innerHTML = '';
  els.workspaceLiftSelect.innerHTML = '';

  Object.values(LIFT_TYPES).forEach((lift) => {
    const btn = document.createElement('button');
    btn.className = `pill-btn${state.liftType === lift.id ? ' active' : ''}`;
    btn.textContent = lift.label;
    btn.addEventListener('click', () => setLiftType(lift.id));
    els.liftPills.appendChild(btn);

    const opt = document.createElement('option');
    opt.value = lift.id;
    opt.textContent = lift.label;
    if (state.liftType === lift.id) opt.selected = true;
    els.workspaceLiftSelect.appendChild(opt);
  });
}

function setLiftType(id) {
  if (!LIFT_TYPES[id] || state.liftType === id) return;
  state.liftType = id;
  renderLiftControls();

  ['a', 'b'].forEach((slot) => {
    const clip = getClip(slot);
    if (!clip) return;
    const reps = detectReps(clip.points, state.liftType, clip.duration);
    const idx = primaryRepIndex(reps);
    clip.detectedReps = reps;
    clip.selectedRepIndex = idx;
    clip.markers = reps[idx].markers;
    updateSetupCard(slot);
  });

  if (state.clipA && state.clipB) {
    rebuildTimeline(true);
  }
}

function renderAlignmentPills() {
  els.alignmentPills.innerHTML = '';
  ALIGNMENT_MODES.forEach((mode) => {
    const btn = document.createElement('button');
    btn.className = `pill-btn${state.alignmentMode === mode.id ? ' active' : ''}`;
    btn.textContent = mode.shortTitle;
    btn.addEventListener('click', () => {
      state.alignmentMode = mode.id;
      renderAlignmentPills();
      els.manualOffsetRow.classList.toggle('hidden', mode.id !== 'manual');
      rebuildTimeline(true);
    });
    els.alignmentPills.appendChild(btn);
  });
  const active = ALIGNMENT_MODES.find((m) => m.id === state.alignmentMode);
  els.modeHint.textContent = active ? active.subtitle : '';
}

// MARK: - Setup View & File Upload

function wireSetupEvents() {
  $('fileInputA').addEventListener('change', (e) => handleFileSelect(e, 'a'));
  $('fileInputB').addEventListener('change', (e) => handleFileSelect(e, 'b'));
  $('clearBtnA').addEventListener('click', () => clearClip('a'));
  $('clearBtnB').addEventListener('click', () => clearClip('b'));

  ['a', 'b'].forEach((slot) => {
    const up = slot.toUpperCase();
    $(`labelInput${up}`).addEventListener('input', (e) => {
      const clip = getClip(slot);
      if (clip) {
        clip.label = e.target.value.trim() || `Rep ${up}`;
        updateHudLabels();
      }
    });
    $(`loadInput${up}`).addEventListener('input', (e) => {
      const clip = getClip(slot);
      if (clip) {
        clip.loadText = e.target.value.trim();
        updateHudLabels();
      }
    });
  });

  els.duplicateAToBBtn.addEventListener('click', duplicateClipAToB);
  els.openWorkspaceBtn.addEventListener('click', openWorkspace);
}

async function handleFileSelect(event, slot) {
  const file = event.target.files?.[0];
  event.target.value = '';
  if (!file) return;

  const up = slot.toUpperCase();
  const progWrap = $(`progWrap${up}`);
  const progFill = $(`progFill${up}`);
  const metaEl = $(`meta${up}`);

  progWrap.classList.remove('hidden');
  progFill.style.width = '8%';
  metaEl.textContent = 'Analyzing video on-device…';

  try {
    const objectUrl = URL.createObjectURL(file);
    const helper = slot === 'a' ? helperVideoA : helperVideoB;
    await loadVideoMetadata(helper, objectUrl);

    const analysis = await analyzeVideoAuto(helper, state.liftType, (frac) => {
      progFill.style.width = `${Math.round(10 + frac * 85)}%`;
    });

    await seekVideoOnce(helper, analysis.markers.concentricOnset);
    const thumbUrl = captureVideoThumbnail(helper);

    const oldClip = getClip(slot);
    if (oldClip?.objectUrl && oldClip.objectUrl !== getClip(slot === 'a' ? 'b' : 'a')?.objectUrl) {
      URL.revokeObjectURL(oldClip.objectUrl);
    }

    const clip = {
      slot,
      label: oldClip?.label || `Rep ${up}`,
      loadText: oldClip?.loadText || '',
      objectUrl,
      duration: Math.max(0.2, helper.duration || 1),
      videoWidth: helper.videoWidth || 1080,
      videoHeight: helper.videoHeight || 1920,
      fps: 30,
      thumbnailUrl: thumbUrl,
      trackingSource: analysis.trackingSource,
      hasReliableBarTrack: Boolean(analysis.hasReliableBarTrack),
      points: analysis.points,
      detectedReps: analysis.detectedReps,
      selectedRepIndex: analysis.selectedRepIndex,
      markers: analysis.markers,
      plateCalibration: null,
    };

    console.info(`[RepCompare] Analyzed Clip ${up}:`, {
      trackingSource: clip.trackingSource,
      hasReliableBarTrack: clip.hasReliableBarTrack,
      anchors: getRepAnchors(clip),
    });

    setClip(slot, clip);
    await attachClipToPlayer(slot, clip);
    progFill.style.width = '100%';
    setTimeout(() => progWrap.classList.add('hidden'), 250);
    updateSetupCard(slot);
    updateSetupShortcuts();

    if (state.clipA && state.clipB) {
      rebuildTimeline(true);
      openWorkspace();
    }
  } catch (err) {
    progWrap.classList.add('hidden');
    metaEl.textContent = err?.message || 'Could not decode this video. Try another clip from Photos.';
  }
}

function loadVideoMetadata(videoEl, url) {
  return new Promise((resolve, reject) => {
    const onLoaded = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error('Unsupported video format or unreadable clip.'));
    };
    const cleanup = () => {
      videoEl.removeEventListener('loadeddata', onLoaded);
      videoEl.removeEventListener('error', onErr);
    };
    videoEl.addEventListener('loadeddata', onLoaded, { once: true });
    videoEl.addEventListener('error', onErr, { once: true });
    videoEl.src = url;
    videoEl.load();
  });
}

async function attachClipToPlayer(slot, clip) {
  const player = slot === 'a' ? els.videoA : els.videoB;
  await loadVideoMetadata(player, clip.objectUrl);
}

function captureVideoThumbnail(videoEl) {
  const c = document.createElement('canvas');
  const scale = Math.min(1, 240 / Math.max(1, videoEl.videoWidth || 240));
  c.width = Math.max(60, Math.round((videoEl.videoWidth || 180) * scale));
  c.height = Math.max(60, Math.round((videoEl.videoHeight || 240) * scale));
  const ctx = c.getContext('2d');
  ctx.drawImage(videoEl, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.78);
}

async function duplicateClipAToB() {
  const a = state.clipA;
  if (!a) return;
  const lastIdx = Math.max(0, a.detectedReps.length - 1);
  if (a.detectedReps.length > 1) {
    a.label = 'Rep 1';
    a.selectedRepIndex = 0;
    a.markers = { ...a.detectedReps[0].markers };
    updateSetupCard('a');
  }
  const cloned = {
    ...a,
    slot: 'b',
    label: a.detectedReps.length > 1 ? `Rep ${lastIdx + 1}` : 'Rep B',
    points: a.points.map((p) => ({ ...p })),
    detectedReps: a.detectedReps.map((r) => ({ ...r, markers: { ...r.markers } })),
    selectedRepIndex: lastIdx,
    markers: { ...a.detectedReps[lastIdx].markers },
    plateCalibration: a.plateCalibration ? { ...a.plateCalibration } : null,
  };
  setClip('b', cloned);
  await loadVideoMetadata(helperVideoB, cloned.objectUrl);
  await attachClipToPlayer('b', cloned);
  updateSetupCard('b');
  updateSetupShortcuts();
  rebuildTimeline(true);
  openWorkspace();
}

function clearClip(slot) {
  pausePlayback();
  const clip = getClip(slot);
  const other = getClip(slot === 'a' ? 'b' : 'a');
  if (clip?.objectUrl && clip.objectUrl !== other?.objectUrl) {
    URL.revokeObjectURL(clip.objectUrl);
  }
  setClip(slot, null);
  const player = slot === 'a' ? els.videoA : els.videoB;
  player.removeAttribute('src');
  player.load();
  state.timeline = null;
  updateSetupCard(slot);
  updateSetupShortcuts();
}

function updateSetupCard(slot) {
  const up = slot.toUpperCase();
  const clip = getClip(slot);
  const card = $(`card${up}`);
  const thumb = $(`thumb${up}`);
  const placeholder = $(`placeholder${up}`);
  const title = $(`title${up}`);
  const tag = $(`sourceTag${up}`);
  const meta = $(`meta${up}`);
  const uploadBtn = $(`uploadBtn${up}`);
  const clearBtn = $(`clearBtn${up}`);
  const inputs = $(`inputs${up}`);

  card.classList.toggle(`loaded-${slot}`, Boolean(clip));

  if (clip) {
    const anc = getRepAnchors(clip);
    thumb.src = clip.thumbnailUrl;
    thumb.classList.remove('hidden');
    placeholder.classList.add('hidden');
    title.textContent = clip.label;
    tag.textContent = clip.plateCalibration
      ? '450mm Plate'
      : clip.hasReliableBarTrack
        ? 'Auto Bar'
        : 'Auto Sync';
    tag.classList.remove('hidden');
    const repInfo = clip.detectedReps.length > 1 ? ` · ${clip.detectedReps.length} reps` : '';
    meta.textContent = `${clip.duration.toFixed(1)}s · Con ${anc.conDuration.toFixed(2)}s${repInfo}`;
    uploadBtn.textContent = 'Replace';
    uploadBtn.className = 'upload-label subtle';
    clearBtn.classList.remove('hidden');
    inputs.classList.remove('hidden');
    $(`labelInput${up}`).value = clip.label;
    $(`loadInput${up}`).value = clip.loadText;
  } else {
    thumb.classList.add('hidden');
    placeholder.classList.remove('hidden');
    title.textContent = `Rep ${up}`;
    tag.classList.add('hidden');
    meta.textContent = slot === 'a' ? 'Choose a lift video from your Photos library' : 'Choose a second video to compare';
    uploadBtn.textContent = `Choose Video ${up}`;
    uploadBtn.className = `upload-label ${slot}`;
    clearBtn.classList.add('hidden');
    inputs.classList.add('hidden');
  }
}

function updateSetupShortcuts() {
  const showDup = Boolean(state.clipA && !state.clipB);
  els.duplicateAToBBtn.classList.toggle('hidden', !showDup);
  if (showDup && state.clipA.detectedReps.length > 1) {
    els.duplicateSubtext.textContent = `Detected ${state.clipA.detectedReps.length} reps — auto-compares Rep 1 vs. Rep ${state.clipA.detectedReps.length}`;
  } else {
    els.duplicateSubtext.textContent = 'Loads Clip A into Slot B so you can pick two separate rep windows';
  }
  els.openWorkspaceBtn.classList.toggle('hidden', !(state.clipA && state.clipB));
}

function openWorkspace() {
  if (!state.clipA || !state.clipB) return;
  els.setupView.classList.add('hidden');
  els.workspaceView.classList.remove('hidden');
  updateHudLabels();
  updateDockStates();
  renderCurrentFrameUI();
}

// MARK: - Workspace Events & Synchronized Dual Playback

function wireWorkspaceEvents() {
  els.backToClipsBtn.addEventListener('click', () => {
    pausePlayback();
    els.workspaceView.classList.add('hidden');
    els.setupView.classList.remove('hidden');
    updateSetupCard('a');
    updateSetupCard('b');
    updateSetupShortcuts();
  });

  els.workspaceLiftSelect.addEventListener('change', (e) => setLiftType(e.target.value));

  document.querySelectorAll('.seg-btn[data-layout]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.layout = btn.dataset.layout;
      document.querySelectorAll('.seg-btn[data-layout]').forEach((b) => b.classList.toggle('active', b === btn));
      els.videoStage.className = `video-stage ${state.layout}`;
      els.ghostSliderRow.classList.toggle('hidden', state.layout !== 'overlay');
      els.paneB.style.opacity = state.layout === 'overlay' ? String(state.ghostOpacity) : '1';
      renderCurrentFrameUI();
    });
  });

  els.ghostSlider.addEventListener('input', (e) => {
    state.ghostOpacity = parseFloat(e.target.value);
    els.ghostPctLabel.textContent = `B ${Math.round(state.ghostOpacity * 100)}%`;
    if (state.layout === 'overlay') {
      els.paneB.style.opacity = String(state.ghostOpacity);
    }
  });

  els.videoStage.addEventListener('click', (e) => {
    if (e.target.closest('.bar-legend-pill.actionable')) return;
    togglePlayPause();
  });

  // Tapping "Tap Plate 450 to track bar" opens Plate Calibration straight on that clip
  els.barLegendA.addEventListener('click', (e) => {
    if (!state.clipA?.hasReliableBarTrack) {
      e.stopPropagation();
      pausePlayback();
      state.plateSlot = 'a';
      openPlateSheet();
    }
  });
  els.barLegendB.addEventListener('click', (e) => {
    if (!state.clipB?.hasReliableBarTrack) {
      e.stopPropagation();
      pausePlayback();
      state.plateSlot = 'b';
      openPlateSheet();
    }
  });

  els.manualOffsetSlider.addEventListener('input', (e) => {
    state.manualOffsetB = parseFloat(e.target.value);
    els.manualOffsetValue.textContent = formatSigned(state.manualOffsetB);
    rebuildTimeline(false);
  });

  els.manualMinusFrame.addEventListener('click', () => nudgeManualOffset(-1 / 30));
  els.manualPlusFrame.addEventListener('click', () => nudgeManualOffset(1 / 30));

  els.anchorJumpBtn.addEventListener('click', () => {
    if (!state.timeline) return;
    pausePlayback();
    scrubTo(state.timeline.syncAnchorMasterTime);
  });

  els.deltaPillBtn.addEventListener('click', () => {
    pausePlayback();
    openMetricsSheet();
  });

  let scrubbing = false;
  const scrubFromClientX = (clientX) => {
    if (!state.timeline) return;
    const rect = els.scrubberTrack.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    scrubTo(frac * state.timeline.duration);
  };
  els.scrubberTrack.addEventListener('pointerdown', (e) => {
    scrubbing = true;
    pausePlayback();
    els.scrubberTrack.setPointerCapture(e.pointerId);
    scrubFromClientX(e.clientX);
  });
  els.scrubberTrack.addEventListener('pointermove', (e) => {
    if (scrubbing) scrubFromClientX(e.clientX);
  });
  els.scrubberTrack.addEventListener('pointerup', () => { scrubbing = false; });
  els.scrubberTrack.addEventListener('pointercancel', () => { scrubbing = false; });

  els.playPauseBtn.addEventListener('click', () => togglePlayPause());
  els.stepBackBtn.addEventListener('click', () => stepMasterFrames(-1));
  els.stepFwdBtn.addEventListener('click', () => stepMasterFrames(1));

  els.speedBtn.addEventListener('click', () => {
    const idx = SPEEDS.indexOf(state.playbackSpeed);
    state.playbackSpeed = SPEEDS[(idx + 1) % SPEEDS.length];
    els.speedBtn.textContent = `${state.playbackSpeed}×`;
    if (state.isPlaying) {
      startPlayback();
    }
  });

  els.loopBtn.addEventListener('click', () => {
    state.isLooping = !state.isLooping;
    els.loopBtn.classList.toggle('active', state.isLooping);
  });

  els.dockMarkersBtn.addEventListener('click', () => {
    pausePlayback();
    openMarkersSheet();
  });
  els.dockPlateBtn.addEventListener('click', () => {
    pausePlayback();
    openPlateSheet();
  });
  els.dockMetricsBtn.addEventListener('click', () => {
    pausePlayback();
    openMetricsSheet();
  });
  els.dockPathBtn.addEventListener('click', () => {
    state.showBarPath = !state.showBarPath;
    updateDockStates();
    renderCurrentFrameUI();
  });
  els.openExportBtn.addEventListener('click', () => {
    pausePlayback();
    openExportSheet();
  });

  document.querySelectorAll('[data-close-sheet]').forEach((btn) => {
    btn.addEventListener('click', () => closeSheet(btn.dataset.closeSheet));
  });
  document.querySelectorAll('.sheet-backdrop').forEach((bg) => {
    bg.addEventListener('click', (e) => {
      if (e.target === bg) closeSheet(bg.id);
    });
  });
}

function nudgeManualOffset(delta) {
  state.manualOffsetB = Math.max(-2.5, Math.min(2.5, state.manualOffsetB + delta));
  els.manualOffsetSlider.value = String(state.manualOffsetB);
  els.manualOffsetValue.textContent = formatSigned(state.manualOffsetB);
  rebuildTimeline(false);
}

function rebuildTimeline(resetPosition) {
  if (!state.clipA || !state.clipB) return;
  const wasPlaying = state.isPlaying;
  if (wasPlaying) pausePlayback();

  state.timeline = buildTimeline(
    state.clipA,
    state.clipB,
    state.alignmentMode,
    state.liftType,
    state.manualOffsetB
  );

  if (resetPosition) {
    state.masterTime = 0;
  } else {
    state.masterTime = Math.max(0, Math.min(state.timeline.duration, state.masterTime));
  }

  console.info('[RepCompare] Timeline rebuilt:', {
    mode: state.alignmentMode,
    duration: state.timeline.duration.toFixed(3),
    syncAnchorMasterTime: state.timeline.syncAnchorMasterTime.toFixed(3),
    anchorsA: state.timeline.anchorsA,
    anchorsB: state.timeline.anchorsB,
  });

  seekVideosPaused();
  updateDeltaPill();
  renderCurrentFrameUI();
  if (wasPlaying) startPlayback();
}

function togglePlayPause() {
  if (state.isPlaying) pausePlayback();
  else startPlayback();
}

/**
 * Unlocks muted <video> playback synchronously inside the user gesture for iOS Safari,
 * awaits frame-accurate seek completion on BOTH clips, then launches both decoders together.
 */
function startPlayback() {
  if (!state.timeline) return;
  if (state.masterTime >= state.timeline.duration - 0.02) {
    state.masterTime = 0;
  }

  const token = ++playbackToken;
  state.isPlaying = true;
  els.playPauseBtn.textContent = '❚❚';
  cancelAnimationFrame(rafId);

  // Unlock iOS Safari autoplay policy synchronously inside the user tap gesture
  if (!videosUnlocked) {
    videosUnlocked = true;
    [els.videoA, els.videoB].forEach((v) => {
      const p = v.play();
      if (p && typeof p.then === 'function') {
        p.then(() => { if (token !== playbackToken) v.pause(); }).catch(() => {});
      }
    });
  }

  launchSyncedFromCurrentTime(token);
}

async function launchSyncedFromCurrentTime(token) {
  if (!state.timeline || !state.isPlaying || token !== playbackToken) return;
  els.videoA.pause();
  els.videoB.pause();

  const sample = state.timeline.sample(state.masterTime);
  // Wait for BOTH decoders to land on their exact aligned frames before starting the clock!
  await Promise.all([
    seekVideoOnce(els.videoA, sample.timeA, 500),
    seekVideoOnce(els.videoB, sample.timeB, 500),
  ]);

  if (!state.isPlaying || token !== playbackToken) return;

  const rA = sample.relativeRateA * state.playbackSpeed;
  const rB = sample.relativeRateB * state.playbackSpeed;
  lastRateA = rA;
  lastRateB = rB;

  if (rA > 0.02) {
    els.videoA.playbackRate = Math.max(0.2, Math.min(4.0, rA));
    const pA = els.videoA.play();
    if (pA && typeof pA.catch === 'function') pA.catch(() => {});
  }
  if (rB > 0.02) {
    els.videoB.playbackRate = Math.max(0.2, Math.min(4.0, rB));
    const pB = els.videoB.play();
    if (pB && typeof pB.catch === 'function') pB.catch(() => {});
  }

  lastRafWall = performance.now();
  renderCurrentFrameUI();
  rafId = requestAnimationFrame(onAnimationTick);
}

function pausePlayback() {
  playbackToken++;
  state.isPlaying = false;
  els.playPauseBtn.textContent = '▶';
  cancelAnimationFrame(rafId);
  els.videoA.pause();
  els.videoB.pause();
  lastRateA = 0;
  lastRateB = 0;
}

function scrubTo(newMasterTime) {
  if (!state.timeline) return;
  state.masterTime = Math.max(0, Math.min(state.timeline.duration, newMasterTime));
  seekVideosPaused();
  renderCurrentFrameUI();
}

function stepMasterFrames(delta) {
  if (!state.timeline) return;
  pausePlayback();
  scrubTo(state.masterTime + delta / 30);
}

function seekVideosPaused() {
  if (!state.timeline) return;
  const sample = state.timeline.sample(state.masterTime);
  els.videoA.pause();
  els.videoB.pause();
  els.videoA.currentTime = clampVideoTime(els.videoA, sample.timeA);
  els.videoB.currentTime = clampVideoTime(els.videoB, sample.timeB);
}

function clampVideoTime(videoEl, t) {
  const dur = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : t + 1;
  return Math.max(0, Math.min(Math.max(0, dur - 0.01), t));
}

function onAnimationTick(now) {
  if (!state.isPlaying || !state.timeline) return;
  const dt = Math.min(0.08, Math.max(0, (now - lastRafWall) / 1000));
  lastRafWall = now;

  const next = state.masterTime + dt * state.playbackSpeed;
  if (next >= state.timeline.duration) {
    if (state.isLooping) {
      state.masterTime = 0;
      const token = ++playbackToken;
      launchSyncedFromCurrentTime(token);
      return;
    } else {
      state.masterTime = state.timeline.duration;
      pausePlayback();
      seekVideosPaused();
      renderCurrentFrameUI();
      return;
    }
  }

  state.masterTime = next;
  const sample = state.timeline.sample(state.masterTime);
  const rA = sample.relativeRateA * state.playbackSpeed;
  const rB = sample.relativeRateB * state.playbackSpeed;

  syncPlayingVideo(els.videoA, sample.timeA, rA, lastRateA);
  syncPlayingVideo(els.videoB, sample.timeB, rB, lastRateB);
  lastRateA = rA;
  lastRateB = rB;

  renderCurrentFrameUI();
  rafId = requestAnimationFrame(onAnimationTick);
}

/**
 * Keeps a playing HTMLVideoElement tightly locked to `targetTime` without triggering
 * decode-stalling hard seeks on iOS Safari: uses gentle ±6% playbackRate nudging
 * for small drift (30-180ms) and hard-seeks only on state transitions or >180ms drift.
 */
function syncPlayingVideo(videoEl, targetTime, desiredRate, prevRate) {
  const clamped = clampVideoTime(videoEl, targetTime);

  if (desiredRate <= 0.02) {
    if (!videoEl.paused) videoEl.pause();
    if (Math.abs(videoEl.currentTime - clamped) > 0.025) {
      videoEl.currentTime = clamped;
    }
    return;
  }

  const baseRate = Math.max(0.2, Math.min(4.0, desiredRate));
  const rateJumped = prevRate <= 0.02 || Math.abs(desiredRate - prevRate) > 0.08;
  const err = clamped - videoEl.currentTime; // positive => video is behind target

  if (rateJumped || Math.abs(err) > 0.18) {
    videoEl.currentTime = clamped;
    videoEl.playbackRate = baseRate;
  } else if (Math.abs(err) > 0.028) {
    // Gentle micro-nudge eliminates drift smoothly without interrupting HEVC decoding
    const factor = 1 + Math.max(-0.07, Math.min(0.07, err * 0.6));
    videoEl.playbackRate = Math.max(0.2, Math.min(4.0, baseRate * factor));
  } else if (Math.abs(videoEl.playbackRate - baseRate) > 0.015) {
    videoEl.playbackRate = baseRate;
  }

  if (videoEl.paused) {
    const p = videoEl.play();
    if (p && typeof p.catch === 'function') p.catch(() => {});
  }
}

function renderCurrentFrameUI() {
  if (!state.timeline || !state.clipA || !state.clipB) return;
  const sample = state.timeline.sample(state.masterTime);
  const dur = Math.max(0.05, state.timeline.duration);
  const pct = (state.masterTime / dur) * 100;
  const anchorPct = (state.timeline.syncAnchorMasterTime / dur) * 100;

  els.scrubberFill.style.width = `${pct}%`;
  els.scrubberThumb.style.left = `${pct}%`;
  els.scrubberAnchorTick.style.left = `${anchorPct}%`;

  if (sample.phaseProgress != null) {
    els.anchorJumpBtn.textContent = `◎ Phase ${Math.round(sample.phaseProgress * 100)}%`;
  } else {
    const rel = state.masterTime - state.timeline.syncAnchorMasterTime;
    els.anchorJumpBtn.textContent = `◎ ${formatSigned(rel)}`;
  }

  // Always-visible, high-contrast per-pane timestamp chips
  updateStopwatch(els.stopwatchA, els.paneA, sample.relToOnsetA, sample.concentricElapsedA, sample.isAFinished, 'a');
  updateStopwatch(els.stopwatchB, els.paneB, sample.relToOnsetB, sample.concentricElapsedB, sample.isBFinished, 'b');

  // Instantaneous velocity badges (when plate calibrated)
  updateVelocityBadge(els.velBadgeA, state.clipA, sample.timeA);
  updateVelocityBadge(els.velBadgeB, state.clipB, sample.timeB);

  // Bar Path overlays & legends (never draws fake torso dot; never vanishes on loop restart!)
  updateBarLegend(els.barLegendA, state.clipA, 'a');
  updateBarLegend(els.barLegendB, state.clipB, 'b');
  drawPathOverlay(els.pathCanvasA, els.videoA, state.clipA, sample.timeA, '#38BDF8');
  drawPathOverlay(els.pathCanvasB, els.videoB, state.clipB, sample.timeB, '#F59E0B');
}

function updateStopwatch(el, paneEl, relToOnset, concentricElapsed, isFinished, slot) {
  paneEl.classList.toggle(`finished-${slot}`, isFinished);
  el.classList.remove('hidden');

  if (isFinished && concentricElapsed != null) {
    el.textContent = `${concentricElapsed.toFixed(2)}s ✓`;
    el.className = `stopwatch-pill mono done-${slot}`;
  } else if (concentricElapsed != null) {
    el.textContent = `${concentricElapsed.toFixed(2)}s`;
    el.className = 'stopwatch-pill mono';
  } else {
    // Pre-onset (during descent or pre-roll): clearly show countdown to bottom/onset
    const val = Math.min(-0.01, relToOnset);
    el.textContent = `${val.toFixed(2)}s`;
    el.className = 'stopwatch-pill mono pre-onset';
  }
}

function updateBarLegend(el, clip, slot) {
  if (!state.showBarPath || !clip) {
    el.classList.add('hidden');
    return;
  }
  el.classList.remove('hidden');
  if (clip.hasReliableBarTrack) {
    el.className = 'bar-legend-pill';
    el.innerHTML = `<span class="bar-legend-dot ${slot}"></span><span>Bar Path</span>`;
  } else {
    el.className = 'bar-legend-pill actionable';
    el.textContent = 'Tap Plate 450 to lock bar';
  }
}

function updateVelocityBadge(el, clip, time) {
  const anc = getRepAnchors(clip);
  if (!clip.plateCalibration || time < anc.bottom - 0.05 || time > anc.lockout + 0.05) {
    el.classList.add('hidden');
    return;
  }
  const pt = interpolatePoint(clip.points, time);
  if (!pt) {
    el.classList.add('hidden');
    return;
  }
  const v = pt.velocityNormY * clip.plateCalibration.metersPerNormY;
  el.textContent = `${v >= 0 ? '+' : ''}${v.toFixed(2)} m/s`;
  el.classList.remove('hidden');
}

/**
 * Draws the barbell dot and path ONLY when a verified barbell lock exists (`clip.hasReliableBarTrack`).
 * Always renders the barbell dot at `currentTime` (never hidden on loop restart or Phase 0%!).
 */
function drawPathOverlay(canvas, videoEl, clip, currentTime, color) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.max(1, Math.round(rect.width * dpr));
  const targetH = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Strict guard: never draw a misleading dot if reliable barbell tracking isn't locked
  if (!state.showBarPath || !clip.hasReliableBarTrack || !clip.points?.length) return;

  const vidRect = aspectFitRect(
    videoEl.videoWidth || clip.videoWidth,
    videoEl.videoHeight || clip.videoHeight,
    canvas.width,
    canvas.height
  );

  const anc = getRepAnchors(clip);
  const startT = Math.min(anc.start, currentTime);
  const trail = clip.points.filter((p) => p.time >= startT && p.time <= currentTime);
  const cur = interpolatePoint(clip.points, currentTime);

  ctx.save();
  // Draw trail polyline whenever >= 2 points exist
  if (trail.length >= 2) {
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.88;
    ctx.lineWidth = 2.6 * dpr;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    trail.forEach((p, idx) => {
      const x = vidRect.x + p.x * vidRect.w;
      const y = vidRect.y + (1 - p.y) * vidRect.h;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (cur) {
      ctx.lineTo(vidRect.x + cur.x * vidRect.w, vidRect.y + (1 - cur.y) * vidRect.h);
    }
    ctx.stroke();
  }

  // ALWAYS draw current barbell dot (even on frame 0 / Phase 0% / loop restart!)
  if (cur) {
    const cx = vidRect.x + cur.x * vidRect.w;
    const cy = vidRect.y + (1 - cur.y) * vidRect.h;
    ctx.globalAlpha = 1;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(cx, cy, 5.5 * dpr, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.8 * dpr;
    ctx.stroke();
  }
  ctx.restore();
}

function updateHudLabels() {
  if (state.clipA) {
    els.hudLabelA.textContent = state.clipA.loadText ? `${state.clipA.label} · ${state.clipA.loadText}` : state.clipA.label;
  }
  if (state.clipB) {
    els.hudLabelB.textContent = state.clipB.loadText ? `${state.clipB.label} · ${state.clipB.loadText}` : state.clipB.label;
  }
}

function updateDeltaPill() {
  if (!state.clipA || !state.clipB) return;
  const cmp = compareMetrics(state.clipA, state.clipB, state.liftType, state.useAnchoredRPE ? state.anchorClipARPE : null);
  if (cmp.meanVelocityDelta != null && cmp.deltaRPE != null) {
    els.deltaPillBtn.textContent = `Δ ${formatSigned(cmp.meanVelocityDelta, ' m/s')} · ${cmp.deltaRPE >= 0 ? '+' : ''}${cmp.deltaRPE.toFixed(1)} RPE`;
  } else {
    els.deltaPillBtn.textContent = `A ${cmp.metricsA.concentricDuration.toFixed(2)}s · B ${cmp.metricsB.concentricDuration.toFixed(2)}s (${formatSigned(cmp.concentricDurationDelta)})`;
  }
}

function updateDockStates() {
  els.dockPathBtn.classList.toggle('active', state.showBarPath);
  els.dockPlateBtn.classList.toggle('active', Boolean(state.clipA?.plateCalibration || state.clipB?.plateCalibration));
}

// MARK: - Markers Sheet

function wireMarkersSheet() {
  $('markerSlotA').addEventListener('click', () => { state.markerSlot = 'a'; refreshMarkersSheet(); });
  $('markerSlotB').addEventListener('click', () => { state.markerSlot = 'b'; refreshMarkersSheet(); });

  document.querySelectorAll('.marker-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.activeMarkerKey = btn.dataset.marker;
      refreshMarkersSheet();
    });
  });

  $('markerSlider').addEventListener('input', (e) => {
    setMarkerTime(parseFloat(e.target.value));
  });

  document.querySelectorAll('.nudge-btn[data-nudge]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const frames = parseInt(btn.dataset.nudge, 10);
      const clip = getClip(state.markerSlot);
      if (!clip) return;
      setMarkerTime(clip.markers[state.activeMarkerKey] + frames / 30);
    });
  });

  $('markerResetAutoBtn').addEventListener('click', () => {
    const clip = getClip(state.markerSlot);
    if (!clip) return;
    const reps = detectReps(clip.points, state.liftType, clip.duration);
    const idx = primaryRepIndex(reps);
    clip.detectedReps = reps;
    clip.selectedRepIndex = idx;
    clip.markers = { ...reps[idx].markers };
    rebuildTimeline(false);
    refreshMarkersSheet();
  });
}

function openMarkersSheet() {
  $('markersSheet').classList.remove('hidden');
  refreshMarkersSheet();
}

async function refreshMarkersSheet() {
  const clip = getClip(state.markerSlot);
  if (!clip) return;

  $('markerSlotA').className = state.markerSlot === 'a' ? 'active-a' : '';
  $('markerSlotB').className = state.markerSlot === 'b' ? 'active-b' : '';
  $('markerOnsetTitle').textContent = LIFT_TYPES[state.liftType].onsetLabel;

  const repsRow = $('detectedRepsRow');
  if (clip.detectedReps.length > 1) {
    repsRow.classList.remove('hidden');
    repsRow.innerHTML = '';
    clip.detectedReps.forEach((rep) => {
      const b = document.createElement('button');
      b.className = `pill-btn${clip.selectedRepIndex === rep.index ? ' active' : ''}`;
      b.textContent = rep.title;
      b.addEventListener('click', () => {
        clip.selectedRepIndex = rep.index;
        clip.markers = { ...rep.markers };
        rebuildTimeline(false);
        refreshMarkersSheet();
      });
      repsRow.appendChild(b);
    });
  } else {
    repsRow.classList.add('hidden');
  }

  $('markerValStart').textContent = `${clip.markers.repStart.toFixed(2)}s`;
  $('markerValOnset').textContent = `${clip.markers.concentricOnset.toFixed(2)}s`;
  $('markerValLockout').textContent = `${clip.markers.lockout.toFixed(2)}s`;

  document.querySelectorAll('.marker-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.marker === state.activeMarkerKey);
  });

  const activeT = clip.markers[state.activeMarkerKey];
  const slider = $('markerSlider');
  slider.max = String(clip.duration);
  slider.value = String(activeT);

  const helper = state.markerSlot === 'a' ? helperVideoA : helperVideoB;
  await seekVideoOnce(helper, activeT);
  drawVideoIntoCanvas($('markerPreviewCanvas'), helper, state.markerSlot === 'a' ? '#38BDF8' : '#F59E0B', `${activeT.toFixed(3)}s`);
}

function setMarkerTime(newT) {
  const clip = getClip(state.markerSlot);
  if (!clip) return;
  const next = { ...clip.markers, [state.activeMarkerKey]: newT };
  clip.markers = clampMarkers(next, clip.duration);
  if (clip.detectedReps[clip.selectedRepIndex]) {
    clip.detectedReps[clip.selectedRepIndex].markers = { ...clip.markers };
  }
  rebuildTimeline(false);
  refreshMarkersSheet();
}

// MARK: - 450mm Plate Calibration Sheet

function wirePlateSheet() {
  $('plateSlotA').addEventListener('click', () => { state.plateSlot = 'a'; seedPlateSheet(); });
  $('plateSlotB').addEventListener('click', () => { state.plateSlot = 'b'; seedPlateSheet(); });

  $('plateRadiusSlider').addEventListener('input', (e) => {
    state.plateRadiusFrac = parseFloat(e.target.value);
    redrawPlateCanvas();
  });

  $('plateFrameSlider').addEventListener('input', async (e) => {
    state.plateFrameTime = parseFloat(e.target.value);
    $('plateFrameTimeLabel').textContent = `${state.plateFrameTime.toFixed(2)}s`;
    const helper = state.plateSlot === 'a' ? helperVideoA : helperVideoB;
    await seekVideoOnce(helper, state.plateFrameTime);
    redrawPlateCanvas();
  });

  document.querySelectorAll('#plateDiameterPills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.plateDiameterMM = parseFloat(btn.dataset.mm);
      document.querySelectorAll('#plateDiameterPills .pill-btn').forEach((b) => b.classList.toggle('active', b === btn));
      redrawPlateCanvas();
    });
  });

  const stage = $('platePreviewStage');
  let dragging = false;
  const updateCenterFromPointer = (clientX, clientY) => {
    const canvas = $('plateCanvas');
    const rect = canvas.getBoundingClientRect();
    const helper = state.plateSlot === 'a' ? helperVideoA : helperVideoB;
    const vidRect = aspectFitRect(helper.videoWidth || 1080, helper.videoHeight || 1920, rect.width, rect.height);
    const x = (clientX - rect.left - vidRect.x) / Math.max(1, vidRect.w);
    const y = (clientY - rect.top - vidRect.y) / Math.max(1, vidRect.h);
    state.plateCenterX = Math.max(0.04, Math.min(0.96, x));
    state.plateCenterY = Math.max(0.04, Math.min(0.96, y));
    redrawPlateCanvas();
  };

  stage.addEventListener('pointerdown', (e) => {
    dragging = true;
    stage.setPointerCapture(e.pointerId);
    updateCenterFromPointer(e.clientX, e.clientY);
  });
  stage.addEventListener('pointermove', (e) => {
    if (dragging) updateCenterFromPointer(e.clientX, e.clientY);
  });
  stage.addEventListener('pointerup', () => { dragging = false; });
  stage.addEventListener('pointercancel', () => { dragging = false; });

  $('runPlateTrackBtn').addEventListener('click', runPlateTracking);
}

function openPlateSheet() {
  $('plateSheet').classList.remove('hidden');
  seedPlateSheet();
}

async function seedPlateSheet() {
  const clip = getClip(state.plateSlot);
  if (!clip) return;
  $('plateSlotA').className = state.plateSlot === 'a' ? 'active-a' : '';
  $('plateSlotB').className = state.plateSlot === 'b' ? 'active-b' : '';
  $('plateSlotA').textContent = state.clipA?.plateCalibration ? 'Clip A ✓' : 'Clip A';
  $('plateSlotB').textContent = state.clipB?.plateCalibration ? 'Clip B ✓' : 'Clip B';

  if (clip.plateCalibration) {
    state.plateFrameTime = clip.plateCalibration.frameTime;
    state.plateCenterX = clip.plateCalibration.centerX;
    state.plateCenterY = 1.0 - clip.plateCalibration.centerY;
    state.plateDiameterMM = clip.plateCalibration.plateDiameterMeters * 1000;
  } else {
    state.plateFrameTime = clip.markers.concentricOnset;
    if (clip.hasReliableBarTrack) {
      const pt = interpolatePoint(clip.points, state.plateFrameTime);
      state.plateCenterX = pt ? pt.x : 0.5;
      state.plateCenterY = pt ? 1.0 - pt.y : 0.45;
    } else {
      state.plateCenterX = 0.5;
      state.plateCenterY = 0.45;
    }
    state.plateRadiusFrac = 0.13;
  }

  $('plateRadiusSlider').value = String(state.plateRadiusFrac);
  const fSlider = $('plateFrameSlider');
  fSlider.max = String(clip.duration);
  fSlider.value = String(state.plateFrameTime);
  $('plateFrameTimeLabel').textContent = `${state.plateFrameTime.toFixed(2)}s`;

  const helper = state.plateSlot === 'a' ? helperVideoA : helperVideoB;
  await seekVideoOnce(helper, state.plateFrameTime);
  redrawPlateCanvas();
}

function redrawPlateCanvas() {
  const canvas = $('plateCanvas');
  const helper = state.plateSlot === 'a' ? helperVideoA : helperVideoB;
  const accent = state.plateSlot === 'a' ? '#38BDF8' : '#F59E0B';
  const vidRect = drawVideoIntoCanvas(canvas, helper, accent, null);
  const ctx = canvas.getContext('2d');
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const minSide = Math.min(vidRect.w, vidRect.h);
  const r = Math.max(12 * dpr, state.plateRadiusFrac * minSide);
  const cx = vidRect.x + state.plateCenterX * vidRect.w;
  const cy = vidRect.y + state.plateCenterY * vidRect.h;

  ctx.save();
  ctx.fillStyle = state.plateSlot === 'a' ? 'rgba(56,189,248,0.16)' : 'rgba(245,158,11,0.16)';
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.4 * dpr;
  ctx.setLineDash([6 * dpr, 4 * dpr]);
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();

  ctx.setLineDash([]);
  ctx.fillStyle = accent;
  ctx.beginPath();
  ctx.arc(cx, cy, 4 * dpr, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = `700 ${11 * dpr}px "JetBrains Mono", monospace`;
  ctx.textAlign = 'center';
  ctx.fillStyle = accent;
  ctx.fillText(`${Math.round(state.plateDiameterMM)}mm`, cx, cy - r - 8 * dpr);
  ctx.restore();
}

async function runPlateTracking() {
  const clip = getClip(state.plateSlot);
  if (!clip) return;
  const helper = state.plateSlot === 'a' ? helperVideoA : helperVideoB;
  const btn = $('runPlateTrackBtn');
  const progWrap = $('plateProgressWrap');
  const progFill = $('plateProgressFill');

  btn.disabled = true;
  btn.textContent = 'Tracking Plate…';
  progWrap.classList.remove('hidden');
  progFill.className = `progress-fill ${state.plateSlot}`;
  progFill.style.width = '8%';

  const vw = helper.videoWidth || clip.videoWidth;
  const vh = helper.videoHeight || clip.videoHeight;
  const minSide = Math.min(vw, vh);
  const diamPx = state.plateRadiusFrac * 2 * minSide;
  const normWidth = diamPx / Math.max(1, vw);
  const normHeight = diamPx / Math.max(1, vh);
  const plateDiameterMeters = state.plateDiameterMM / 1000;

  const calibration = {
    frameTime: state.plateFrameTime,
    centerX: state.plateCenterX,
    centerY: 1.0 - state.plateCenterY,
    normWidth,
    normHeight,
    plateDiameterMeters,
    metersPerNormY: plateDiameterMeters / Math.max(1e-5, normHeight),
  };

  try {
    const tracked = await trackPlateZNCC(helper, calibration, state.liftType, (frac) => {
      progFill.style.width = `${Math.round(frac * 100)}%`;
    });

    clip.points = tracked.points;
    clip.detectedReps = tracked.detectedReps;
    clip.selectedRepIndex = tracked.selectedRepIndex;
    clip.markers = tracked.markers;
    clip.trackingSource = 'plateTracked';
    clip.hasReliableBarTrack = true;
    clip.plateCalibration = calibration;

    rebuildTimeline(false);
    updateDockStates();
    $('plateSlotA').textContent = state.clipA?.plateCalibration ? 'Clip A ✓' : 'Clip A';
    $('plateSlotB').textContent = state.clipB?.plateCalibration ? 'Clip B ✓' : 'Clip B';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Track Barbell Plate';
    progWrap.classList.add('hidden');
  }
}

// MARK: - Metrics & RPE Sheet

function wireMetricsSheet() {
  $('anchorRpeToggle').addEventListener('change', (e) => {
    state.useAnchoredRPE = e.target.checked;
    $('anchorRpeRow').classList.toggle('hidden', !state.useAnchoredRPE);
    refreshMetricsSheet();
    updateDeltaPill();
  });

  $('anchorRpeSlider').addEventListener('input', (e) => {
    state.anchorClipARPE = parseFloat(e.target.value);
    $('anchorRpeValue').textContent = state.anchorClipARPE.toFixed(1);
    refreshMetricsSheet();
    updateDeltaPill();
  });
}

function openMetricsSheet() {
  $('metricsSheet').classList.remove('hidden');
  refreshMetricsSheet();
}

function refreshMetricsSheet() {
  if (!state.clipA || !state.clipB) return;
  const cmp = compareMetrics(
    state.clipA,
    state.clipB,
    state.liftType,
    state.useAnchoredRPE ? state.anchorClipARPE : null
  );

  const dt = cmp.concentricDurationDelta;
  if (Math.abs(dt) < 0.03) {
    $('metricsHeadline').textContent = `Nearly identical concentric speed (Δ ${Math.abs(dt).toFixed(2)}s)`;
  } else if (cmp.meanVelocityDelta != null && cmp.deltaRPE != null) {
    const dir = cmp.meanVelocityDelta >= 0 ? 'faster' : 'slower';
    $('metricsHeadline').textContent = `${state.clipB.label} moved ${Math.abs(cmp.meanVelocityDelta).toFixed(2)} m/s ${dir} (Δ ${cmp.deltaRPE >= 0 ? '+' : ''}${cmp.deltaRPE.toFixed(1)} RPE)`;
  } else {
    const faster = dt < 0 ? state.clipB.label : state.clipA.label;
    $('metricsHeadline').textContent = `${faster} finished ${Math.abs(dt).toFixed(2)}s faster (${Math.abs(cmp.durationSpeedChangePct).toFixed(0)}% speed diff)`;
  }

  const bothMetric = cmp.metricsA.isMetricCalibrated && cmp.metricsB.isMetricCalibrated;
  $('metricsSubnote').textContent = bothMetric
    ? 'Both clips calibrated via 450mm plate — showing true metric m/s velocity.'
    : 'Tip: Calibrate the 450mm plate on both clips (Plate 450) for true m/s & sticking-point velocity.';

  $('thClipA').textContent = state.clipA.label;
  $('thClipB').textContent = state.clipB.label;

  const rows = [
    [
      'Concentric Time',
      `${cmp.metricsA.concentricDuration.toFixed(2)}s`,
      `${cmp.metricsB.concentricDuration.toFixed(2)}s`,
      formatSigned(cmp.concentricDurationDelta),
    ],
  ];
  if (!LIFT_TYPES[state.liftType].isConcentricFirst) {
    rows.push([
      'Eccentric Time',
      `${cmp.metricsA.eccentricDuration.toFixed(2)}s`,
      `${cmp.metricsB.eccentricDuration.toFixed(2)}s`,
      formatSigned(cmp.metricsB.eccentricDuration - cmp.metricsA.eccentricDuration),
    ]);
  }
  rows.push([
    'Mean Velocity',
    cmp.metricsA.meanConcentricVelocity != null ? `${cmp.metricsA.meanConcentricVelocity.toFixed(2)} m/s` : '—',
    cmp.metricsB.meanConcentricVelocity != null ? `${cmp.metricsB.meanConcentricVelocity.toFixed(2)} m/s` : '—',
    cmp.meanVelocityDelta != null
      ? formatSigned(cmp.meanVelocityDelta, '')
      : `${cmp.durationSpeedChangePct >= 0 ? '+' : ''}${cmp.durationSpeedChangePct.toFixed(0)}%*`,
  ]);
  rows.push([
    'Sticking Min Vel',
    cmp.metricsA.minStickingVelocity != null ? `${cmp.metricsA.minStickingVelocity.toFixed(2)} m/s` : '—',
    cmp.metricsB.minStickingVelocity != null ? `${cmp.metricsB.minStickingVelocity.toFixed(2)} m/s` : '—',
    cmp.metricsA.minStickingVelocity != null && cmp.metricsB.minStickingVelocity != null
      ? formatSigned(cmp.metricsB.minStickingVelocity - cmp.metricsA.minStickingVelocity, '')
      : '—',
  ]);
  if (cmp.metricsA.displacementMeters != null && cmp.metricsB.displacementMeters != null) {
    rows.push([
      'Vertical ROM',
      `${Math.round(cmp.metricsA.displacementMeters * 100)} cm`,
      `${Math.round(cmp.metricsB.displacementMeters * 100)} cm`,
      `${Math.round((cmp.metricsB.displacementMeters - cmp.metricsA.displacementMeters) * 100) >= 0 ? '+' : ''}${Math.round((cmp.metricsB.displacementMeters - cmp.metricsA.displacementMeters) * 100)} cm`,
    ]);
  }

  $('metricsTableBody').innerHTML = rows
    .map(
      ([k, a, b, d]) =>
        `<tr><td>${escapeHtml(k)}</td><td class="text-cyan">${escapeHtml(a)}</td><td class="text-amber">${escapeHtml(b)}</td><td>${escapeHtml(d)}</td></tr>`
    )
    .join('');

  $('rpeValA').textContent = cmp.resolvedRPEA != null ? cmp.resolvedRPEA.toFixed(1) : '—';
  $('rpeValB').textContent = cmp.resolvedRPEB != null ? cmp.resolvedRPEB.toFixed(1) : '—';
  $('rpeValDelta').textContent = cmp.deltaRPE != null ? `${cmp.deltaRPE >= 0 ? '+' : ''}${cmp.deltaRPE.toFixed(1)}` : '—';

  $('velocityChartTitle').textContent = bothMetric
    ? 'Concentric Velocity (m/s · Aligned at t = 0)'
    : 'Relative Upward Speed (Aligned at t = 0)';
  drawVelocityChart($('velocityChartCanvas'), state.clipA, state.clipB, bothMetric);
}

function drawVelocityChart(canvas, clipA, clipB, bothMetric) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(200, Math.round(rect.width * dpr));
  canvas.height = Math.max(120, Math.round(rect.height * dpr));
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const sampleSeries = (clip) => {
    const anc = getRepAnchors(clip);
    const scale = bothMetric ? clip.plateCalibration.metersPerNormY : 1.0;
    const pts = [];
    for (let i = 0; i <= 40; i++) {
      const tOff = (i / 40) * anc.conDuration;
      const pt = interpolatePoint(clip.points, anc.bottom + tOff);
      pts.push({ t: tOff, v: Math.max(0, (pt?.velocityNormY ?? 0) * scale) });
    }
    return pts;
  };

  const sA = sampleSeries(clipA);
  const sB = sampleSeries(clipB);
  const maxT = Math.max(0.5, sA[sA.length - 1].t, sB[sB.length - 1].t);
  const maxV = Math.max(0.1, ...sA.map((p) => p.v), ...sB.map((p) => p.v)) * 1.15;

  const pad = { l: 38 * dpr, r: 14 * dpr, t: 14 * dpr, b: 24 * dpr };
  const plotW = canvas.width - pad.l - pad.r;
  const plotH = canvas.height - pad.t - pad.b;

  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.lineWidth = 1 * dpr;
  ctx.font = `600 ${10 * dpr}px "JetBrains Mono", monospace`;
  ctx.fillStyle = '#667085';
  for (let i = 0; i <= 3; i++) {
    const y = pad.t + (i / 3) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(canvas.width - pad.r, y);
    ctx.stroke();
    if (bothMetric) {
      const val = maxV * (1 - i / 3);
      ctx.textAlign = 'right';
      ctx.fillText(val.toFixed(1), pad.l - 6 * dpr, y + 3 * dpr);
    }
  }

  ctx.textAlign = 'center';
  for (let i = 0; i <= 3; i++) {
    const tVal = (i / 3) * maxT;
    const x = pad.l + (i / 3) * plotW;
    ctx.fillText(`${tVal.toFixed(1)}s`, x, canvas.height - 7 * dpr);
  }

  const drawCurve = (pts, color) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5 * dpr;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = pad.l + (p.t / maxT) * plotW;
      const y = pad.t + (1 - p.v / maxV) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawCurve(sB, '#F59E0B');
  drawCurve(sA, '#38BDF8');
}

// MARK: - Export Sheet (Synced Video + Snapshot PNG)

function wireExportSheet() {
  $('exportVideoBtn').addEventListener('click', renderSyncedExportVideo);
  $('exportSnapshotBtn').addEventListener('click', saveComparisonSnapshot);
  $('shareExportedBtn').addEventListener('click', shareOrDownloadExported);
}

function openExportSheet() {
  $('exportSheet').classList.remove('hidden');
  $('exportProgressWrap').classList.add('hidden');
  $('exportStatusText').classList.add('hidden');
  $('shareExportedBtn').classList.add('hidden');
  state.exportedBlob = null;
}

function renderCompositeFrame(ctx, w, h, vidA, vidB, sample) {
  ctx.fillStyle = '#0B0D11';
  ctx.fillRect(0, 0, w, h);

  const pad = 16;
  const topH = 54;
  const botH = 74;
  const area = { x: pad, y: topH, w: w - pad * 2, h: h - topH - botH };

  const drawSlot = (vid, clip, time, relToOnset, elapsed, finished, rect, accent) => {
    ctx.save();
    ctx.fillStyle = '#050608';
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    const fit = aspectFitRect(vid.videoWidth || clip.videoWidth, vid.videoHeight || clip.videoHeight, rect.w, rect.h);
    ctx.drawImage(vid, rect.x + fit.x, rect.y + fit.y, fit.w, fit.h);

    if (state.showBarPath && clip.hasReliableBarTrack && clip.points?.length) {
      const anc = getRepAnchors(clip);
      const startT = Math.min(anc.start, time);
      const trail = clip.points.filter((p) => p.time >= startT && p.time <= time);
      const cur = interpolatePoint(clip.points, time);
      if (trail.length >= 2) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 3;
        ctx.beginPath();
        trail.forEach((p, idx) => {
          const px = rect.x + fit.x + p.x * fit.w;
          const py = rect.y + fit.y + (1 - p.y) * fit.h;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      if (cur) {
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.arc(rect.x + fit.x + cur.x * fit.w, rect.y + fit.y + (1 - cur.y) * fit.h, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }

    // Label pill
    ctx.fillStyle = 'rgba(9,11,15,0.92)';
    ctx.fillRect(rect.x + 10, rect.y + 10, 180, 28);
    ctx.fillStyle = accent;
    ctx.font = '700 15px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`${clip.slot.toUpperCase()} · ${clip.label}`, rect.x + 18, rect.y + 29);

    // Always-visible timestamp chip
    const txt = finished && elapsed != null
      ? `${elapsed.toFixed(2)}s ✓`
      : elapsed != null
        ? `${elapsed.toFixed(2)}s`
        : `${Math.min(-0.01, relToOnset).toFixed(2)}s`;
    ctx.fillStyle = finished ? accent : 'rgba(9,11,15,0.92)';
    ctx.fillRect(rect.x + rect.w - 104, rect.y + 10, 94, 28);
    ctx.fillStyle = finished ? '#090B0F' : '#FFFFFF';
    ctx.font = '700 15px "JetBrains Mono", monospace';
    ctx.fillText(txt, rect.x + rect.w - 94, rect.y + 29);
    ctx.restore();
  };

  if (state.layout === 'sideBySide') {
    const slotW = (area.w - 10) / 2;
    drawSlot(vidA, state.clipA, sample.timeA, sample.relToOnsetA, sample.concentricElapsedA, sample.isAFinished, { x: area.x, y: area.y, w: slotW, h: area.h }, '#38BDF8');
    drawSlot(vidB, state.clipB, sample.timeB, sample.relToOnsetB, sample.concentricElapsedB, sample.isBFinished, { x: area.x + slotW + 10, y: area.y, w: slotW, h: area.h }, '#F59E0B');
  } else if (state.layout === 'overlay') {
    drawSlot(vidA, state.clipA, sample.timeA, sample.relToOnsetA, sample.concentricElapsedA, sample.isAFinished, area, '#38BDF8');
    ctx.save();
    ctx.globalAlpha = state.ghostOpacity;
    const fitB = aspectFitRect(vidB.videoWidth || state.clipB.videoWidth, vidB.videoHeight || state.clipB.videoHeight, area.w, area.h);
    ctx.drawImage(vidB, area.x + fitB.x, area.y + fitB.y, fitB.w, fitB.h);
    ctx.restore();
  } else {
    const slotH = (area.h - 10) / 2;
    drawSlot(vidA, state.clipA, sample.timeA, sample.relToOnsetA, sample.concentricElapsedA, sample.isAFinished, { x: area.x, y: area.y, w: area.w, h: slotH }, '#38BDF8');
    drawSlot(vidB, state.clipB, sample.timeB, sample.relToOnsetB, sample.concentricElapsedB, sample.isBFinished, { x: area.x, y: area.y + slotH + 10, w: area.w, h: slotH }, '#F59E0B');
  }

  ctx.fillStyle = '#939CAD';
  ctx.font = '700 14px "Plus Jakarta Sans", sans-serif';
  const modeInfo = ALIGNMENT_MODES.find((m) => m.id === state.alignmentMode);
  ctx.fillText(`REPCOMPARE · ${LIFT_TYPES[state.liftType].label.toUpperCase()} · ${(modeInfo?.shortTitle || '').toUpperCase()}`, pad, 34);

  const rel = sample.masterTime - state.timeline.syncAnchorMasterTime;
  const clock = sample.phaseProgress != null ? `Phase ${Math.round(sample.phaseProgress * 100)}%` : formatSigned(rel);
  ctx.fillStyle = '#FFFFFF';
  ctx.font = '700 20px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.fillText(clock, w - pad, 35);
  ctx.textAlign = 'left';

  const cmp = compareMetrics(state.clipA, state.clipB, state.liftType, state.useAnchoredRPE ? state.anchorClipARPE : null);
  ctx.font = '700 16px "JetBrains Mono", monospace';
  ctx.fillStyle = '#38BDF8';
  ctx.fillText(`A ${cmp.metricsA.concentricDuration.toFixed(2)}s${cmp.metricsA.meanConcentricVelocity != null ? ` · ${cmp.metricsA.meanConcentricVelocity.toFixed(2)} m/s` : ''}`, pad, h - 42);
  ctx.fillStyle = '#F59E0B';
  ctx.fillText(`B ${cmp.metricsB.concentricDuration.toFixed(2)}s${cmp.metricsB.meanConcentricVelocity != null ? ` · ${cmp.metricsB.meanConcentricVelocity.toFixed(2)} m/s` : ''}`, pad, h - 18);
}

async function renderSyncedExportVideo() {
  if (!state.timeline || !state.clipA || !state.clipB) return;
  const statusEl = $('exportStatusText');
  const progWrap = $('exportProgressWrap');
  const progFill = $('exportProgressFill');

  if (typeof MediaRecorder === 'undefined') {
    statusEl.textContent = 'Video recording is not supported in this browser — use Snapshot PNG below.';
    statusEl.classList.remove('hidden');
    return;
  }

  const mimeCandidates = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];
  const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';
  state.exportedExt = mimeType.includes('mp4') ? 'mp4' : 'webm';

  const w = state.layout === 'sideBySide' ? 1280 : 720;
  const h = state.layout === 'sideBySide' ? 720 : 1280;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');

  progWrap.classList.remove('hidden');
  statusEl.classList.remove('hidden');
  statusEl.textContent = 'Rendering synchronized clip…';
  $('exportVideoBtn').disabled = true;

  const stream = canvas.captureStream(30);
  const recorder = mimeType ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6_000_000 }) : new MediaRecorder(stream);
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };

  const donePromise = new Promise((resolve) => {
    recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType || 'video/mp4' }));
  });

  recorder.start();
  const fps = 24;
  const totalOutDur = state.timeline.duration / state.playbackSpeed;
  const totalFrames = Math.max(12, Math.round(totalOutDur * fps));

  for (let i = 0; i < totalFrames; i++) {
    const outT = i / fps;
    const masterT = Math.min(state.timeline.duration, outT * state.playbackSpeed);
    const sample = state.timeline.sample(masterT);
    await Promise.all([
      seekVideoOnce(helperVideoA, sample.timeA, 500),
      seekVideoOnce(helperVideoB, sample.timeB, 500),
    ]);
    renderCompositeFrame(ctx, w, h, helperVideoA, helperVideoB, sample);
    progFill.style.width = `${Math.round(((i + 1) / totalFrames) * 100)}%`;
    statusEl.textContent = `Rendering frame ${i + 1} / ${totalFrames}…`;
    await new Promise((r) => setTimeout(r, 1000 / fps));
  }

  recorder.stop();
  state.exportedBlob = await donePromise;
  $('exportVideoBtn').disabled = false;
  statusEl.textContent = `Ready (${(state.exportedBlob.size / (1024 * 1024)).toFixed(1)} MB ${state.exportedExt.toUpperCase()})`;
  $('shareExportedBtn').classList.remove('hidden');
}

async function shareOrDownloadExported() {
  if (!state.exportedBlob) return;
  const filename = `RepCompare_${Date.now()}.${state.exportedExt}`;
  const file = new File([state.exportedBlob], filename, { type: state.exportedBlob.type || 'video/mp4' });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: 'RepCompare' });
      return;
    } catch {
      // Fallback download
    }
  }
  const url = URL.createObjectURL(state.exportedBlob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

async function saveComparisonSnapshot() {
  if (!state.timeline || !state.clipA || !state.clipB) return;
  const sample = state.timeline.sample(state.masterTime);
  const w = state.layout === 'sideBySide' ? 1280 : 720;
  const h = state.layout === 'sideBySide' ? 720 : 1280;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  renderCompositeFrame(ctx, w, h, els.videoA, els.videoB, sample);

  canvas.toBlob(async (blob) => {
    if (!blob) return;
    const file = new File([blob], `RepCompare_${Date.now()}.png`, { type: 'image/png' });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: 'RepCompare Snapshot' });
        return;
      } catch {
        // Fallback download
      }
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = file.name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, 'image/png');
}

// MARK: - Helpers

function closeSheet(id) {
  $(id).classList.add('hidden');
}

function getClip(slot) {
  return slot === 'a' ? state.clipA : state.clipB;
}

function setClip(slot, clip) {
  if (slot === 'a') state.clipA = clip;
  else state.clipB = clip;
}

function formatSigned(val, unit = 's') {
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}${unit}`;
}

function aspectFitRect(srcW, srcH, dstW, dstH) {
  const sw = Math.max(1, srcW);
  const sh = Math.max(1, srcH);
  const scale = Math.min(dstW / sw, dstH / sh);
  const w = sw * scale;
  const h = sh * scale;
  return { x: (dstW - w) / 2, y: (dstH - h) / 2, w, h };
}

function drawVideoIntoCanvas(canvas, videoEl, accent, badgeText) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(100, Math.round(rect.width * dpr));
  canvas.height = Math.max(100, Math.round(rect.height * dpr));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#050608';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const fit = aspectFitRect(videoEl.videoWidth || 1080, videoEl.videoHeight || 1920, canvas.width, canvas.height);
  if (videoEl.readyState >= 2) {
    ctx.drawImage(videoEl, fit.x, fit.y, fit.w, fit.h);
  }

  if (badgeText) {
    ctx.fillStyle = 'rgba(9,11,15,0.92)';
    ctx.fillRect(10 * dpr, 10 * dpr, 92 * dpr, 24 * dpr);
    ctx.fillStyle = accent;
    ctx.font = `700 ${12 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillText(badgeText, 18 * dpr, 26 * dpr);
  }
  return fit;
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

init();
