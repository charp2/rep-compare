#!/usr/bin/env node
/**
 * RepCompare Autonomous Telemetry Inspector & Deduplicated Evals Engine
 *
 * Commands:
 *   node scripts/evals.mjs pull [--repo charp2/rep-compare-telemetry] [--days 14]
 *   node scripts/evals.mjs list
 *   node scripts/evals.mjs inspect <runId | bundlePath | latest-flagged | latest>
 *   node scripts/evals.mjs promote <runId | bundlePath> --id <caseId> [options]
 *   node scripts/evals.mjs dedup-check
 *   node scripts/evals.mjs run [--gate] [--update-baseline] [--json]
 *
 * Strict Dataset Invariant:
 *   Max ONE appearance per physical video across the entire eval dataset (checked across both
 *   clipA and clipB of every case using cryptographic SHA-256 + 320-bit upright spatio-temporal
 *   perceptual hash `vph1`).
 */

import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  classifyMotionPattern,
  enrichTrackPoints,
  detectReps,
  primaryRepIndex,
  refineFloorStartReps,
  applyPoseToAnalysis,
  applyCloudVisionToAnalysis,
  buildMovingEdgeMap,
  findPlateEllipse,
  compareMetrics,
  interpolatePoint,
  rotateGray,
  orientedSize,
  computeVideoPerceptualHash,
  videoHashDistance,
  isSameVideoFingerprint,
} from '../engine.js';
import {
  computePoseBiomechanicsFromLandmarks,
} from '../pose.js';
import {
  rectifySleeveGeometry,
  decodeConsensusLoad,
} from '../localLoad.js';
import {
  DEFAULT_TELEMETRY_REPO,
  unpackPoints,
} from '../telemetry.js';

const __filename = fileURLToPath(import.meta.url);
const ROOT_DIR = path.resolve(path.dirname(__filename), '..');
const EVALS_DIR = path.join(ROOT_DIR, 'evals');
const CASES_DIR = path.join(EVALS_DIR, 'cases');
const DATASET_PATH = path.join(EVALS_DIR, 'dataset.json');
const SCORECARD_PATH = path.join(EVALS_DIR, 'scorecard.json');
const CACHE_DIR = path.join(ROOT_DIR, '.eval-cache', 'telemetry');

const r3 = (v) => (Number.isFinite(v) ? Math.round(v * 1e3) / 1e3 : null);
const r4 = (v) => (Number.isFinite(v) ? Math.round(v * 1e4) / 1e4 : null);

// MARK: - CLI Argument Parsing

function parseArgs(argv) {
  const positional = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const eq = a.indexOf('=');
      if (eq !== -1) {
        flags[a.slice(2, eq)] = a.slice(eq + 1);
      } else {
        const key = a.slice(2);
        const next = argv[i + 1];
        if (next !== undefined && !next.startsWith('--')) {
          flags[key] = next;
          i++;
        } else {
          flags[key] = true;
        }
      }
    } else {
      positional.push(a);
    }
  }
  return { cmd: positional[0] || 'run', positional: positional.slice(1), flags };
}

function ensureDirs() {
  fs.mkdirSync(CASES_DIR, { recursive: true });
  fs.mkdirSync(CACHE_DIR, { recursive: true });
}

function loadDataset() {
  if (!fs.existsSync(DATASET_PATH)) {
    return {
      schemaVersion: 1,
      description: 'RepCompare deduplicated eval dataset. Strict invariant: max 1 appearance per physical video.',
      updatedAt: new Date().toISOString(),
      minCasesForRegressionGate: 2,
      cases: [],
    };
  }
  return JSON.parse(fs.readFileSync(DATASET_PATH, 'utf8'));
}

function saveDataset(ds) {
  ensureDirs();
  ds.updatedAt = new Date().toISOString();
  const uniqueVideos = ds.cases.reduce((sum, c) => sum + (c.sameVideo ? 1 : 2), 0);
  ds.uniqueVideoCount = uniqueVideos;
  fs.writeFileSync(DATASET_PATH, `${JSON.stringify(ds, null, 2)}\n`, 'utf8');
}

function loadAllEvalCases(ds = loadDataset()) {
  return (ds.cases || []).map((entry) => {
    const fullPath = path.join(EVALS_DIR, entry.file);
    if (!fs.existsSync(fullPath)) {
      throw new Error(`Missing eval case file referenced in dataset.json: ${entry.file}`);
    }
    return JSON.parse(fs.readFileSync(fullPath, 'utf8'));
  });
}

// MARK: - Strict Per-Video Deduplication (Max 1 Appearance Per Physical Video)

function extractCaseVideos(evalCase) {
  const list = [];
  if (evalCase.clipA?.fingerprint) {
    list.push({ caseId: evalCase.id, slot: 'a', fp: evalCase.clipA.fingerprint });
  }
  if (!evalCase.sameVideo && evalCase.clipB?.fingerprint) {
    list.push({ caseId: evalCase.id, slot: 'b', fp: evalCase.clipB.fingerprint });
  }
  return list;
}

/**
 * Checks a candidate trace's physical video(s) against all existing eval cases.
 * Enforces max 1 appearance per individual video across the entire eval set.
 */
export function checkCandidateVideoDedup(trace, existingCases, { allowReplaceCaseId = null } = {}) {
  const fpA = trace.clipA?.fingerprint;
  const fpB = trace.clipB?.fingerprint;
  if (!fpA || !fpB) {
    return { ok: false, collisions: [{ reason: 'missing_fingerprint', message: 'Trace is missing clip fingerprints.' }] };
  }
  if (!fpA.sha256 && !fpA.pHash) {
    return { ok: false, collisions: [{ reason: 'empty_fingerprint_a', message: 'Clip A has neither sha256 nor pHash.' }] };
  }
  if (!trace.sameVideo && !fpB.sha256 && !fpB.pHash) {
    return { ok: false, collisions: [{ reason: 'empty_fingerprint_b', message: 'Clip B has neither sha256 nor pHash.' }] };
  }

  // Internal check: a 2-video comparison cannot use the same physical video in both A and B.
  if (!trace.sameVideo) {
    const selfCmp = isSameVideoFingerprint(fpA, fpB);
    if (selfCmp.match) {
      return {
        ok: false,
        collisions: [{
          candidateSlot: 'a_vs_b',
          existingCaseId: '(self)',
          existingSlot: 'a/b',
          reason: selfCmp.reason,
          distance: selfCmp.distance,
          message: `Clip A and Clip B are the same physical video (${selfCmp.reason}) inside a non-sameVideo comparison.`,
        }],
      };
    }
  }

  const candidateVideos = trace.sameVideo
    ? [{ slot: 'a', fp: fpA }]
    : [{ slot: 'a', fp: fpA }, { slot: 'b', fp: fpB }];

  const collisions = [];
  for (const existing of existingCases) {
    if (allowReplaceCaseId && existing.id === allowReplaceCaseId) continue;
    for (const exVid of extractCaseVideos(existing)) {
      for (const cand of candidateVideos) {
        const res = isSameVideoFingerprint(cand.fp, exVid.fp);
        if (res.match) {
          const distStr = res.distance
            ? ` (vph1 bits=${res.distance.totalBits}/320, spatial=${res.distance.spatialBits}/192, motion=${res.distance.motionBits}/128)`
            : '';
          collisions.push({
            candidateSlot: cand.slot,
            existingCaseId: exVid.caseId,
            existingSlot: exVid.slot,
            reason: res.reason,
            distance: res.distance,
            message: `Candidate clip${cand.slot.toUpperCase()} already appears in eval case "${exVid.caseId}" (clip${exVid.slot.toUpperCase()}) via ${res.reason}${distStr}`,
          });
        }
      }
    }
  }
  return { ok: collisions.length === 0, collisions };
}

/**
 * Hard dataset audit: verifies pairwise across ALL individual videos in `evals/cases/*.json`
 * that no physical video appears more than once anywhere in the eval set.
 */
export function verifyDatasetUniqueVideos(cases = loadAllEvalCases()) {
  const allVideos = [];
  const violations = [];

  for (const c of cases) {
    if (!c.sameVideo && c.clipA?.fingerprint && c.clipB?.fingerprint) {
      const internal = isSameVideoFingerprint(c.clipA.fingerprint, c.clipB.fingerprint);
      if (internal.match) {
        violations.push(`Case "${c.id}" has duplicate physical video across its own clipA and clipB (${internal.reason}).`);
      }
    }
    allVideos.push(...extractCaseVideos(c));
  }

  let nearestNonMatch = null;
  for (let i = 0; i < allVideos.length; i++) {
    for (let j = i + 1; j < allVideos.length; j++) {
      const u = allVideos[i];
      const v = allVideos[j];
      const res = isSameVideoFingerprint(u.fp, v.fp);
      if (res.match) {
        violations.push(
          `Duplicate video across eval dataset: "${u.caseId}".clip${u.slot.toUpperCase()} == "${v.caseId}".clip${v.slot.toUpperCase()} (${res.reason})`
        );
      } else if (res.distance) {
        if (!nearestNonMatch || res.distance.totalBits < nearestNonMatch.totalBits) {
          nearestNonMatch = {
            pair: `${u.caseId}.clip${u.slot.toUpperCase()} vs ${v.caseId}.clip${v.slot.toUpperCase()}`,
            ...res.distance,
          };
        }
      }
    }
  }

  return {
    ok: violations.length === 0,
    totalCases: cases.length,
    uniqueVideos: allVideos.length,
    violations,
    nearestNonMatch,
  };
}

// MARK: - GitHub Private Telemetry Pull (`gh api`)

function ghApiJson(endpoint) {
  try {
    const out = execFileSync('gh', ['api', endpoint], {
      cwd: ROOT_DIR,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    return JSON.parse(out);
  } catch (err) {
    const stderr = String(err?.stderr || '');
    if (stderr.includes('404') || stderr.includes('Not Found')) return null;
    throw new Error(`gh api ${endpoint} failed: ${stderr.trim() || err.message}`);
  }
}

function downloadGitHubFileBuffer(repo, itemMeta) {
  if (!itemMeta) return null;
  if (itemMeta.content && itemMeta.encoding === 'base64') {
    return Buffer.from(itemMeta.content.replace(/\s+/g, ''), 'base64');
  }
  const detail = ghApiJson(`repos/${repo}/contents/${itemMeta.path}`);
  if (detail?.content && detail.encoding === 'base64') {
    return Buffer.from(detail.content.replace(/\s+/g, ''), 'base64');
  }
  if (itemMeta.sha || detail?.sha) {
    const blob = ghApiJson(`repos/${repo}/git/blobs/${itemMeta.sha || detail.sha}`);
    if (blob?.content && blob.encoding === 'base64') {
      return Buffer.from(blob.content.replace(/\s+/g, ''), 'base64');
    }
  }
  return null;
}

function pullSingleRunFiles(repo, dateKey, runId, dirListing = null) {
  const runDir = path.join(CACHE_DIR, runId);
  fs.mkdirSync(runDir, { recursive: true });
  const items = dirListing || ghApiJson(`repos/${repo}/contents/runs/${dateKey}`) || [];
  const byName = new Map((Array.isArray(items) ? items : []).map((x) => [x.name, x]));

  const tracePath = path.join(runDir, 'trace.json');
  const traceMeta = byName.get(`${runId}.json`);
  if (traceMeta) {
    const buf = downloadGitHubFileBuffer(repo, traceMeta);
    if (buf) fs.writeFileSync(tracePath, buf);
  } else if (!fs.existsSync(tracePath)) {
    const direct = ghApiJson(`repos/${repo}/contents/runs/${dateKey}/${runId}.json`);
    const buf = downloadGitHubFileBuffer(repo, direct);
    if (buf) fs.writeFileSync(tracePath, buf);
  }

  for (const slot of ['A', 'B']) {
    const sbLocal = path.join(runDir, `storyboard_${slot}.jpg`);
    if (!fs.existsSync(sbLocal)) {
      const sbMeta = byName.get(`${runId}_${slot}.jpg`)
        || ghApiJson(`repos/${repo}/contents/runs/${dateKey}/${runId}_${slot}.jpg`);
      if (sbMeta) {
        const buf = downloadGitHubFileBuffer(repo, sbMeta);
        if (buf) fs.writeFileSync(sbLocal, buf);
      }
    }
  }
  return fs.existsSync(tracePath) ? JSON.parse(fs.readFileSync(tracePath, 'utf8')) : null;
}

function cmdPull(flags) {
  ensureDirs();
  const repo = flags.repo || DEFAULT_TELEMETRY_REPO;
  const maxDays = Math.max(1, parseInt(flags.days || '14', 10));
  console.log(`Pulling telemetry from private repo ${repo}...`);

  const existingCases = loadAllEvalCases();
  let pulledRuns = 0;
  let pulledFlags = 0;

  // 1. Pull flagged index files first (`flags/<runId>.json`)
  const flagEntries = ghApiJson(`repos/${repo}/contents/flags`);
  if (Array.isArray(flagEntries)) {
    for (const item of flagEntries) {
      if (!item.name?.endsWith('.json')) continue;
      const buf = downloadGitHubFileBuffer(repo, item);
      if (!buf) continue;
      const flagDoc = JSON.parse(buf.toString('utf8'));
      const runId = flagDoc.runId || item.name.replace(/\.json$/, '');
      const runDir = path.join(CACHE_DIR, runId);
      fs.mkdirSync(runDir, { recursive: true });
      fs.writeFileSync(path.join(runDir, 'flag.json'), buf);
      pulledFlags++;
      const dateKey = flagDoc.dateKey || (flagDoc.runPath?.split('/')[1]) || runId.slice(3, 11).replace(/(\d{4})(\d{2})(\d{2})/, '$1-$2-$3');
      if (pullSingleRunFiles(repo, dateKey, runId)) pulledRuns++;
    }
  }

  // 2. Pull recent daily run directories (`runs/YYYY-MM-DD/`)
  const runDateDirs = ghApiJson(`repos/${repo}/contents/runs`);
  if (Array.isArray(runDateDirs)) {
    const sortedDates = runDateDirs
      .filter((d) => d.type === 'dir' && /^\d{4}-\d{2}-\d{2}$/.test(d.name))
      .sort((a, b) => b.name.localeCompare(a.name))
      .slice(0, maxDays);

    for (const d of sortedDates) {
      const listing = ghApiJson(`repos/${repo}/contents/runs/${d.name}`);
      if (!Array.isArray(listing)) continue;
      for (const file of listing) {
        if (!file.name.endsWith('.json')) continue;
        const runId = file.name.replace(/\.json$/, '');
        const trace = pullSingleRunFiles(repo, d.name, runId, listing);
        if (trace) pulledRuns++;
      }
    }
  }

  const cached = listCachedTraces();
  console.log(`Pulled/refreshed ${pulledRuns} trace(s) (${pulledFlags} flagged) -> ${CACHE_DIR}`);
  printCachedRunsTable(cached, existingCases);
}

// MARK: - Local Telemetry Cache & Bundle Resolution

function listCachedTraces() {
  ensureDirs();
  const entries = [];
  for (const name of fs.readdirSync(CACHE_DIR)) {
    const traceFile = path.join(CACHE_DIR, name, 'trace.json');
    if (!fs.existsSync(traceFile)) continue;
    try {
      const trace = JSON.parse(fs.readFileSync(traceFile, 'utf8'));
      const flagFile = path.join(CACHE_DIR, name, 'flag.json');
      if (!trace.flag && fs.existsSync(flagFile)) {
        const fdoc = JSON.parse(fs.readFileSync(flagFile, 'utf8'));
        if (fdoc.flag) trace.flag = fdoc.flag;
      }
      entries.push({
        runId: trace.runId || name,
        dir: path.join(CACHE_DIR, name),
        trace,
        sbA: fs.existsSync(path.join(CACHE_DIR, name, 'storyboard_A.jpg')) ? path.join(CACHE_DIR, name, 'storyboard_A.jpg') : null,
        sbB: fs.existsSync(path.join(CACHE_DIR, name, 'storyboard_B.jpg')) ? path.join(CACHE_DIR, name, 'storyboard_B.jpg') : null,
      });
    } catch { /* skip corrupt */ }
  }
  entries.sort((a, b) => String(b.trace.createdAt || '').localeCompare(String(a.trace.createdAt || '')));
  return entries;
}

function resolveTraceTarget(target, flags = {}) {
  ensureDirs();
  if (!target || target === 'latest-flagged') {
    const flagged = listCachedTraces().find((e) => Boolean(e.trace.flag));
    if (!flagged) throw new Error('No flagged runs in local cache. Run `node scripts/evals.mjs pull` or pass a bundle path.');
    return flagged;
  }
  if (target === 'latest') {
    const latest = listCachedTraces()[0];
    if (!latest) throw new Error('No runs in local cache. Run `node scripts/evals.mjs pull` or pass a bundle path.');
    return latest;
  }

  // Direct JSON file path (either a `.repcompare-eval.json` bundle or raw `trace.json`)
  const resolvedPath = path.resolve(target);
  if (fs.existsSync(resolvedPath) && fs.statSync(resolvedPath).isFile()) {
    const raw = JSON.parse(fs.readFileSync(resolvedPath, 'utf8'));
    const trace = raw.bundleType === 'repcompare-eval-bundle' && raw.trace ? raw.trace : raw;
    const runId = trace.runId || path.basename(resolvedPath).replace(/\..*$/, '');
    const runDir = path.join(CACHE_DIR, runId);
    fs.mkdirSync(runDir, { recursive: true });
    fs.writeFileSync(path.join(runDir, 'trace.json'), `${JSON.stringify(trace, null, 2)}\n`);
    let sbA = path.join(runDir, 'storyboard_A.jpg');
    let sbB = path.join(runDir, 'storyboard_B.jpg');
    if (raw.storyboards?.a) fs.writeFileSync(sbA, Buffer.from(raw.storyboards.a, 'base64'));
    if (raw.storyboards?.b) fs.writeFileSync(sbB, Buffer.from(raw.storyboards.b, 'base64'));
    return {
      runId,
      dir: runDir,
      trace,
      sbA: fs.existsSync(sbA) ? sbA : null,
      sbB: fs.existsSync(sbB) ? sbB : null,
    };
  }

  // Look up by runId in `.eval-cache/telemetry/<runId>`
  const localDir = path.join(CACHE_DIR, target);
  if (fs.existsSync(path.join(localDir, 'trace.json'))) {
    const trace = JSON.parse(fs.readFileSync(path.join(localDir, 'trace.json'), 'utf8'));
    const sbA = path.join(localDir, 'storyboard_A.jpg');
    const sbB = path.join(localDir, 'storyboard_B.jpg');
    return {
      runId: trace.runId || target,
      dir: localDir,
      trace,
      sbA: fs.existsSync(sbA) ? sbA : null,
      sbB: fs.existsSync(sbB) ? sbB : null,
    };
  }

  // Fallback: pull on demand from private GitHub telemetry repo if `rc_YYYYMMDD_...`
  const m = /^rc_(\d{4})(\d{2})(\d{2})_/.exec(target);
  if (m) {
    const repo = flags.repo || DEFAULT_TELEMETRY_REPO;
    const dateKey = `${m[1]}-${m[2]}-${m[3]}`;
    const pulled = pullSingleRunFiles(repo, dateKey, target);
    if (pulled) return resolveTraceTarget(target, flags);
  }
  throw new Error(`Could not find run or bundle "${target}".`);
}

function printCachedRunsTable(cached, existingCases) {
  if (cached.length === 0) {
    console.log('  (no cached telemetry runs yet)');
    return;
  }
  for (const item of cached) {
    const t = item.trace;
    const flagTag = t.flag ? `⚑ FLAGGED [${(t.flag.reasons || []).join(',')}] "${t.flag.note || ''}"` : 'unflagged';
    const dedup = checkCandidateVideoDedup(t, existingCases);
    const dedupTag = dedup.ok
      ? 'ELIGIBLE (new videos)'
      : `DEDUP-COLLISION (${dedup.collisions.map((c) => `${c.existingCaseId}.${c.existingSlot}`).join(', ')})`;
    const cmp = t.comparison || {};
    console.log(`  - ${item.runId} | ${t.createdAt || ''} | RPE ${cmp.resolvedRPEA ?? '?'} vs ${cmp.resolvedRPEB ?? '?'} | ${flagTag} | ${dedupTag}`);
  }
}

// MARK: - Engine Replay from Telemetry / Eval Case

function hydrateClipFromData(clipData, sameVideoKey = null) {
  const sig = clipData.input ? clipData.input.signals : clipData.signals;
  const meta = clipData.input ? clipData.input : clipData.analysis;
  const duration = Number(meta?.duration ?? clipData.fingerprint?.duration ?? 5);
  const sampleFPS = Number(sig?.sampleFPS ?? meta?.sampleFPS ?? 20);

  const unpackedFlow = unpackPoints(sig?.flowPoints || []);
  const unpackedPts = sig?.points === 'same_as_flow'
    ? unpackedFlow
    : unpackPoints(sig?.points || []);

  // Re-run enrichTrackPoints from raw (time, y) so smoothing & velocity changes in engine.js are tested live!
  const flowPoints = enrichTrackPoints(
    unpackedFlow.map((p) => ({ ...p, smoothY: p.y, velocityNormY: 0 })),
    sampleFPS
  );
  const points = sig?.points === 'same_as_flow'
    ? flowPoints
    : enrichTrackPoints(
        unpackedPts.map((p) => ({ ...p, smoothY: p.y, velocityNormY: 0 })),
        sampleFPS
      );

  const hasReliableBarTrack = Boolean(meta?.hasReliableBarTrack);
  const meanZNCC = meta?.rigidDiagnostics?.meanZNCC ?? (hasReliableBarTrack ? 0.85 : 0);
  const useRigidForReps = Boolean(hasReliableBarTrack && meanZNCC >= 0.78);
  const repSignal = useRigidForReps ? points : flowPoints;

  let motionPattern = classifyMotionPattern(repSignal);
  let reps = detectReps(repSignal, motionPattern, duration);
  if (motionPattern === 'concentricFirst') {
    reps = refineFloorStartReps(reps, points, duration);
  }
  let selectedRepIndex = primaryRepIndex(reps);

  let analysis = {
    rotation: clipData.fingerprint?.rotation ?? 0,
    orientation: meta?.orientation || null,
    perceptualHash: clipData.fingerprint?.pHash || null,
    motionPattern,
    flowPoints,
    rigidDiagnostics: meta?.rigidDiagnostics || null,
    points,
    repSignalSource: useRigidForReps ? 'rigid' : 'flow',
    repSignal,
    detectedReps: reps,
    selectedRepIndex,
    markers: reps[selectedRepIndex].markers,
    trackingSource: meta?.trackingSource || (hasReliableBarTrack ? 'autoBar' : 'autoFlow'),
    hasReliableBarTrack,
    _internal: null,
  };

  const visionReading = clipData.input ? clipData.input.visionReading : clipData.visionReading;
  if (visionReading && (meta?.visionApplied || clipData.input?.useVisionReplay)) {
    analysis = applyCloudVisionToAnalysis(analysis, { ...visionReading, rotationToUpright: 0 });
  }

  const forcedIdx = clipData.expected?.selectedRepIndex ?? meta?.selectedRepIndex;
  const idx = Number.isInteger(forcedIdx) && forcedIdx >= 0 && forcedIdx < analysis.detectedReps.length
    ? forcedIdx
    : analysis.selectedRepIndex;

  return {
    sameVideoKey,
    duration,
    motionPattern: analysis.motionPattern,
    hasReliableBarTrack: analysis.hasReliableBarTrack,
    points: analysis.points,
    flowPoints: analysis.flowPoints,
    detectedReps: analysis.detectedReps,
    selectedRepIndex: idx,
    markers: { ...analysis.detectedReps[idx].markers },
    plateCalibration: meta?.plateCalibration || null,
  };
}

function sampleWindowAround(points, centerTime, span = 0.45, step = 0.09) {
  const rows = [];
  for (let dt = -span; dt <= span + 1e-6; dt += step) {
    const t = Math.max(0, centerTime + dt);
    const p = interpolatePoint(points, t);
    if (p) {
      rows.push(`${t.toFixed(2)}s: y=${p.smoothY.toFixed(4)} v=${(p.velocityNormY >= 0 ? '+' : '')}${p.velocityNormY.toFixed(3)}/s`);
    }
  }
  return rows.join(' | ');
}

// MARK: - `list` & `inspect` Commands

function cmdList() {
  const ds = loadDataset();
  const cases = loadAllEvalCases(ds);
  const audit = verifyDatasetUniqueVideos(cases);
  console.log(`=== Eval Dataset (${cases.length} case(s), ${audit.uniqueVideos} unique physical video(s), 2+ gate: ${cases.length >= 2 ? 'ACTIVE' : 'WARMING UP'}) ===`);
  for (const c of cases) {
    const mA = c.clipA.expected.markers;
    const mB = c.clipB.expected.markers;
    console.log(`  * ${c.id} (from ${c.sourceRunId || 'manual'}, sameVideo=${c.sameVideo})`);
    console.log(`      A [${c.clipA.expected.motionPattern}]: start=${mA.repStart}s onset=${mA.concentricOnset}s lock=${mA.lockout}s`);
    console.log(`      B [${c.clipB.expected.motionPattern}]: start=${mB.repStart}s onset=${mB.concentricOnset}s lock=${mB.lockout}s | faster=${c.expectedComparison?.fasterRep}`);
  }
  console.log('\n=== Local Cached Telemetry Runs ===');
  printCachedRunsTable(listCachedTraces(), cases);
}

function cmdInspect(target, flags) {
  const resolved = resolveTraceTarget(target, flags);
  const { trace, sbA, sbB } = resolved;
  const existingCases = loadAllEvalCases();
  const dedup = checkCandidateVideoDedup(trace, existingCases);

  console.log(`\n==================== INSPECT ${resolved.runId} ====================`);
  console.log(`Created: ${trace.createdAt} | Updated: ${trace.updatedAt} | App: ${trace.appVersion} | sameVideo: ${trace.sameVideo}`);
  console.log(`UI: mode=${trace.ui?.mode} layout=${trace.ui?.layout} panes=${trace.ui?.panesKind} anchorRPE=${trace.ui?.anchorRPE}`);
  if (trace.flag) {
    console.log(`FLAGGED AT ${trace.flag.flaggedAt}:`);
    console.log(`  Reasons: ${(trace.flag.reasons || []).join(', ')}`);
    console.log(`  Note:    "${trace.flag.note || ''}"`);
    console.log(`  Playhead: master=${trace.flag.playheadMasterTime}s (clipA=${trace.flag.clipTimeA}s, clipB=${trace.flag.clipTimeB}s)`);
  } else {
    console.log('Flag: (not flagged)');
  }

  console.log(`Eval Dataset Dedup Status: ${dedup.ok ? 'ELIGIBLE (0 video collisions)' : 'COLLISION DETECTED'}`);
  if (!dedup.ok) {
    for (const c of dedup.collisions) console.log(`  ! ${c.message}`);
  }

  const sameKey = trace.sameVideo ? 'shared' : null;
  const replayA = hydrateClipFromData(trace.clipA, sameKey);
  const replayB = hydrateClipFromData(trace.clipB, sameKey);
  const replayCmp = compareMetrics(replayA, replayB);

  for (const [label, clipT, replayed, sbPath] of [
    ['CLIP A', trace.clipA, replayA, sbA],
    ['CLIP B', trace.clipB, replayB, sbB],
  ]) {
    const fp = clipT.fingerprint || {};
    const an = clipT.analysis || {};
    console.log(`\n--- ${label} ---`);
    console.log(`  Fingerprint: sha256=${fp.sha256 || 'n/a'}`);
    console.log(`               pHash =${fp.pHash || 'n/a'}`);
    console.log(`               dur=${fp.duration}s size=${fp.uprightWidth}x${fp.uprightHeight} rot=${fp.rotation}° (${fp.rotationSource})`);
    console.log(`  Tracking:    pattern=${an.motionPattern} liftType=${an.liftType} visionApplied=${an.visionApplied} source=${an.trackingSource} reliableBar=${an.hasReliableBarTrack}`);
    if (an.rigidDiagnostics) {
      const rd = an.rigidDiagnostics;
      console.log(`  RigidDiag:   ZNCC=${r3(rd.meanZNCC)} flowCorr=${r3(rd.flowCorr)} vertROM=${r3(rd.vertROM)} residual=${r3(rd.maxResidualRatio)}`);
    }
    const pc = an.plateCalibration;
    console.log(`  PlateScale:  ${pc ? `source=${pc.source} normH=${r4(pc.normHeight)} unitsPerNormY=${r3(pc.plateUnitsPerNormY)} rom=${r3(pc.romMeters)}m conf=${r3(pc.confidence)}` : `FAILED (${an.plateFailReason || 'none'})`}`);
    console.log(`  Load:        ${clipT.load ? JSON.stringify(clipT.load) : 'none'}`);
    if (clipT.visionReading) {
      console.log(`  CloudVision: ${JSON.stringify(clipT.visionReading)}`);
    }
    console.log(`  Logged Reps (${an.detectedReps?.length || 0}), selected=#${an.selectedRepIndex}: ${JSON.stringify(an.markers)}`);
    console.log(`  Live Engine Replay Markers:                       ${JSON.stringify({ repStart: r4(replayed.markers.repStart), concentricOnset: r4(replayed.markers.concentricOnset), lockout: r4(replayed.markers.lockout) })}`);
    console.log(`  Kinematics @ onset (${replayed.markers.concentricOnset.toFixed(2)}s): ${sampleWindowAround(replayed.points, replayed.markers.concentricOnset)}`);
    console.log(`  Kinematics @ lock  (${replayed.markers.lockout.toFixed(2)}s): ${sampleWindowAround(replayed.points, replayed.markers.lockout)}`);
    console.log(`  Storyboard:  ${sbPath || '(not available)'}`);
  }

  console.log('\n--- COMPARISON ---');
  console.log(`  Logged:   RPE ${trace.comparison?.resolvedRPEA} vs ${trace.comparison?.resolvedRPEB} | ratio=${trace.comparison?.relativeSpeedRatio} (${trace.comparison?.relativeSpeedBasis})`);
  console.log(`  Replayed: RPE ${replayCmp.resolvedRPEA} vs ${replayCmp.resolvedRPEB} | ratio=${r4(replayCmp.relativeSpeedRatio)} (${replayCmp.relativeSpeedBasis})`);
}

// MARK: - `promote` Command (Automatic Eval Promotion + Strict Per-Video Dedup)

function parseMarkerTriple(str, label) {
  const parts = String(str).split(',').map((s) => Number(s.trim()));
  if (parts.length !== 3 || parts.some((x) => !Number.isFinite(x))) {
    throw new Error(`Invalid ${label} "${str}". Expected "repStart,concentricOnset,lockout" in seconds (e.g. "0.86,2.31,3.83").`);
  }
  const [repStart, concentricOnset, lockout] = parts;
  if (!(repStart >= 0 && concentricOnset >= repStart - 1e-3 && lockout > concentricOnset + 0.1)) {
    throw new Error(`Invalid marker ordering in ${label}: repStart <= concentricOnset < lockout required.`);
  }
  return { repStart: r4(repStart), concentricOnset: r4(concentricOnset), lockout: r4(lockout) };
}

function sanitizeFingerprintForPublicEval(fp) {
  return {
    sha256: fp?.sha256 || null,
    pHash: fp?.pHash || null,
    duration: r4(fp?.duration),
    uprightWidth: fp?.uprightWidth || null,
    uprightHeight: fp?.uprightHeight || null,
    rotation: fp?.rotation ?? 0,
    rotationSource: fp?.rotationSource || 'auto',
  };
}

function buildEvalClipSection(clipTrace, gtMarkers, expectedPattern, tolerances, useVisionReplay) {
  const an = clipTrace.analysis || {};
  return {
    fingerprint: sanitizeFingerprintForPublicEval(clipTrace.fingerprint),
    input: {
      duration: r4(clipTrace.fingerprint?.duration),
      sampleFPS: an.sampleFPS,
      hasReliableBarTrack: Boolean(an.hasReliableBarTrack),
      trackingSource: an.trackingSource || 'autoFlow',
      repSignalSource: an.repSignalSource || 'flow',
      orientation: an.orientation || null,
      rigidDiagnostics: an.rigidDiagnostics || null,
      plateCalibration: an.plateCalibration || null,
      useVisionReplay: Boolean(useVisionReplay && clipTrace.visionReading),
      visionReading: clipTrace.visionReading || null,
      signals: clipTrace.signals,
    },
    expected: {
      motionPattern: expectedPattern,
      selectedRepIndex: an.selectedRepIndex ?? 0,
      markers: gtMarkers,
      tolerances,
    },
  };
}

function cmdPromote(target, flags) {
  if (!target) {
    throw new Error('Usage: node scripts/evals.mjs promote <runId|bundlePath> --id <caseId> [--gt-a s,o,l] [--gt-b s,o,l]');
  }
  const resolved = resolveTraceTarget(target, flags);
  const { trace } = resolved;

  const rawId = flags.id || `case-${resolved.runId.replace(/^rc_/, '').replace(/_/g, '-')}`;
  const caseId = String(rawId).toLowerCase().replace(/[^a-z0-9_-]/g, '-');
  const replaceExisting = Boolean(flags['replace-existing']);

  // Safety guardrail: never silently bake unverified markers from a user-flagged issue into GT!
  if (trace.flag && !flags['gt-a'] && !flags['gt-b'] && !flags['accept-trace-gt']) {
    throw new Error(
      `Run ${resolved.runId} was FLAGGED by the user (${(trace.flag.reasons || []).join(', ')}: "${trace.flag.note || ''}"). `
      + 'Inspect storyboards first and supply verified ground truth via `--gt-a start,onset,lockout --gt-b start,onset,lockout` '
      + '(or pass `--accept-trace-gt` if you verified the logged markers are accurate).'
    );
  }

  const ds = loadDataset();
  const existingCases = loadAllEvalCases(ds);
  const alreadyId = ds.cases.find((c) => c.id === caseId);
  if (alreadyId && !replaceExisting) {
    throw new Error(`Eval case ID "${caseId}" already exists. Choose a new --id or pass --replace-existing.`);
  }

  // Enforce STRICT 1-appearance-per-physical-video rule across the entire eval dataset!
  const dedup = checkCandidateVideoDedup(trace, existingCases, {
    allowReplaceCaseId: replaceExisting ? caseId : null,
  });
  if (!dedup.ok) {
    console.error('\n[DEDUP BLOCKED] Cannot promote to eval dataset — max 1 appearance per physical video:');
    for (const c of dedup.collisions) console.error(`  - ${c.message}`);
    process.exit(2);
  }

  const gtA = flags['gt-a']
    ? parseMarkerTriple(flags['gt-a'], '--gt-a')
    : { ...trace.clipA.analysis.markers };
  const gtB = flags['gt-b']
    ? parseMarkerTriple(flags['gt-b'], '--gt-b')
    : { ...trace.clipB.analysis.markers };

  const patternA = flags['pattern-a'] || trace.clipA.analysis.motionPattern;
  const patternB = flags['pattern-b'] || trace.clipB.analysis.motionPattern;
  const baseTol = flags.tol ? Number(flags.tol) : null;
  const tolerances = {
    repStart: Number(flags['tol-start'] ?? baseTol ?? 0.14),
    concentricOnset: Number(flags['tol-onset'] ?? baseTol ?? 0.12),
    lockout: Number(flags['tol-lockout'] ?? baseTol ?? 0.14),
  };

  // Compute expected comparison ranking under GT markers so fasterRep reflects verified GT!
  const sameKey = trace.sameVideo ? 'shared' : null;
  const tmpA = { ...hydrateClipFromData(trace.clipA, sameKey), motionPattern: patternA, markers: gtA };
  const tmpB = { ...hydrateClipFromData(trace.clipB, sameKey), motionPattern: patternB, markers: gtB };
  const gtCmp = compareMetrics(tmpA, tmpB);
  const inferredFaster = gtCmp.relativeSpeedRatio > 1.02 ? 'b' : (gtCmp.relativeSpeedRatio < 0.98 ? 'a' : 'tie');
  const fasterRep = flags.faster || inferredFaster;

  const useVisionReplay = flags['use-vision'] !== undefined
    ? flags['use-vision'] !== 'false'
    : Boolean(trace.clipA?.analysis?.visionApplied || trace.clipB?.analysis?.visionApplied);

  const evalCase = {
    schemaVersion: 1,
    id: caseId,
    sourceRunId: resolved.runId,
    createdAt: new Date().toISOString(),
    notes: flags.notes || trace.flag?.note || '',
    flagContext: trace.flag ? {
      reasons: trace.flag.reasons || [],
      note: trace.flag.note || '',
      flaggedAt: trace.flag.flaggedAt || null,
    } : null,
    sameVideo: Boolean(trace.sameVideo),
    clipA: buildEvalClipSection(trace.clipA, gtA, patternA, tolerances, useVisionReplay),
    clipB: buildEvalClipSection(trace.clipB, gtB, patternB, tolerances, useVisionReplay),
    expectedComparison: {
      fasterRep,
      relativeSpeedBasis: gtCmp.relativeSpeedBasis,
      relativeSpeedRatio: r4(gtCmp.relativeSpeedRatio),
      ratioTolerance: 0.10,
    },
  };

  ensureDirs();
  const relFile = `cases/${caseId}.json`;
  fs.writeFileSync(path.join(EVALS_DIR, relFile), `${JSON.stringify(evalCase, null, 2)}\n`, 'utf8');

  const tags = flags.tags
    ? String(flags.tags).split(',').map((s) => s.trim()).filter(Boolean)
    : [...new Set([patternA, patternB, gtCmp.relativeSpeedBasis].filter(Boolean))];

  const summaryEntry = {
    id: caseId,
    file: relFile,
    sourceRunId: resolved.runId,
    addedAt: evalCase.createdAt,
    sameVideo: evalCase.sameVideo,
    videos: evalCase.sameVideo
      ? [{ slot: 'a', ...evalCase.clipA.fingerprint }]
      : [
          { slot: 'a', ...evalCase.clipA.fingerprint },
          { slot: 'b', ...evalCase.clipB.fingerprint },
        ],
    tags,
  };

  ds.cases = ds.cases.filter((c) => c.id !== caseId);
  ds.cases.push(summaryEntry);
  ds.cases.sort((a, b) => a.id.localeCompare(b.id));
  saveDataset(ds);

  const postAudit = verifyDatasetUniqueVideos(loadAllEvalCases(ds));
  if (!postAudit.ok) {
    throw new Error(`Post-promote dataset audit failed: ${postAudit.violations.join('; ')}`);
  }

  console.log(`Promoted "${caseId}" -> evals/${relFile}`);
  console.log(`Dataset now has ${ds.cases.length} eval case(s) (${postAudit.uniqueVideos} unique physical video(s); 2+ regression gate: ${ds.cases.length >= 2 ? 'ACTIVE' : 'activates at 2 cases'}).`);
}

// MARK: - Core Biomechanics, Same-Plate & Dedup Synthetic Invariant Suite

function makeSynthPoints(duration, fps, fnY) {
  const n = Math.round(duration * fps) + 1;
  const raw = [];
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * duration;
    const y = fnY(t);
    raw.push({ time: t, x: 0.5, y, smoothY: y, velocityNormY: 0, confidence: 0.95 });
  }
  return enrichTrackPoints(raw, fps);
}

function smoothRamp(t, t0, t1) {
  if (t <= t0) return 0;
  if (t >= t1) return 1;
  const u = (t - t0) / (t1 - t0);
  return u * u * (3 - 2 * u);
}

function runCoreInvariants() {
  const checks = [];
  const assert = (name, ok, detail = '') => checks.push({ name, ok: Boolean(ok), detail });

  // 1. Deadlift with pre-pull slack blip + 0.6s floor rest -> onset must ignore slack blip & land at true lift-off (2.40s), excluding hold!
  {
    const pts = makeSynthPoints(5.2, 20, (t) => {
      const base = 0.22;
      const slack = t >= 1.1 && t <= 1.7 ? 0.032 * Math.sin(((t - 1.1) / 0.6) * Math.PI) : 0;
      const pull = 0.34 * smoothRamp(t, 2.40, 4.10);
      return base + slack + pull;
    });
    const pat = classifyMotionPattern(pts);
    let reps = detectReps(pts, pat, 5.2);
    reps = refineFloorStartReps(reps, pts, 5.2);
    const m = reps[primaryRepIndex(reps)].markers;
    assert(
      'deadlift_slack_and_lockout',
      pat === 'concentricFirst' && Math.abs(m.concentricOnset - 2.40) <= 0.14 && Math.abs(m.lockout - 4.10) <= 0.14,
      `pat=${pat} onset=${m.concentricOnset.toFixed(2)}s (exp 2.40) lock=${m.lockout.toFixed(2)}s (exp 4.10)`
    );
  }

  // 2. Squat with unrack jitter + top brace + mid-ascent sticking point -> 1 rep (not split), accurate start/bottom/lockout!
  {
    const pts = makeSynthPoints(5.8, 20, (t) => {
      const top = 0.62;
      const walkout = t < 0.9 ? 0.018 * Math.sin(t * 7) * (1 - t / 0.9) : 0;
      const down = -0.32 * smoothRamp(t, 1.50, 2.90);
      const up1 = 0.15 * smoothRamp(t, 3.00, 3.65);
      const up2 = 0.17 * smoothRamp(t, 3.85, 4.60);
      return top + walkout + down + up1 + up2;
    });
    const pat = classifyMotionPattern(pts);
    const reps = detectReps(pts, pat, 5.8);
    const m = reps[primaryRepIndex(reps)].markers;
    assert(
      'squat_brace_and_sticking_point',
      pat === 'eccentricFirst' && reps.length === 1 && Math.abs(m.repStart - 1.50) <= 0.16 && Math.abs(m.concentricOnset - 2.95) <= 0.15 && Math.abs(m.lockout - 4.60) <= 0.14,
      `pat=${pat} reps=${reps.length} start=${m.repStart.toFixed(2)}s onset=${m.concentricOnset.toFixed(2)}s lock=${m.lockout.toFixed(2)}s`
    );
  }

  // 3. Same-plate mathematical relative speed invariance across different camera zooms & non-450mm plates
  {
    const mkClip = (zoomNormDiam, romPlates, conDur) => {
      const romNorm = romPlates * zoomNormDiam;
      const pts = makeSynthPoints(conDur + 1.0, 20, (t) => 0.2 + romNorm * smoothRamp(t, 0.5, 0.5 + conDur));
      return {
        duration: conDur + 1.0,
        motionPattern: 'concentricFirst',
        hasReliableBarTrack: true,
        points: pts,
        markers: { repStart: 0.5, concentricOnset: 0.5, lockout: 0.5 + conDur },
        plateCalibration: {
          source: 'auto',
          normHeight: zoomNormDiam,
          plateUnitsPerNormY: 1 / zoomNormDiam,
          romPlates,
          plateDiameterMeters: 0.45,
          metersPerNormY: 0.45 / zoomNormDiam,
          romMeters: romPlates * 0.45,
          confidence: 0.9,
        },
      };
    };
    // Clip A: distant camera (plate = 12% of frame), 1.10 plate-diameters travel in 1.50s -> 0.7333 plates/s
    // Clip B: close-up camera (plate = 38% of frame), 1.21 plate-diameters travel in 1.10s -> 1.1000 plates/s
    // Exact mathematical ratio vB / vA = (1.21 / 1.10) / (1.10 / 1.50) = 1.10 / 0.733333 = 1.5000!
    const cmp = compareMetrics(mkClip(0.12, 1.10, 1.50), mkClip(0.38, 1.21, 1.10));
    assert(
      'same_plate_relative_speed_math',
      cmp.relativeSpeedBasis === 'samePlate' && Math.abs(cmp.relativeSpeedRatio - 1.5) <= 0.015,
      `basis=${cmp.relativeSpeedBasis} ratio=${cmp.relativeSpeedRatio.toFixed(4)} (expected 1.5000)`
    );
  }

  // 4. Upright perceptual video hash (`vph1`) rotation invariance & tripod-set separation
  {
    const w = 96, h = 128, n = 20;
    const buildFrames = (barShift) => Array.from({ length: n }, (_, i) => {
      const f = new Float32Array(w * h);
      const frac = i / (n - 1);
      const barY = Math.round(h * (0.72 - 0.36 * Math.sin(Math.min(1, Math.max(0, (frac - barShift) * 1.4)) * Math.PI * 0.5)));
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          // Static gym rack background + moving lifter/plate blob
          let v = ((x * 17 + y * 9) % 40) + (x > 18 && x < 23 ? 90 : 20);
          if (Math.hypot(x - 48, y - barY) < 15) v = 225;
          f[y * w + x] = v;
        }
      }
      return f;
    });
    const orig = buildFrames(0.10);
    // Simulate sideways 270°-recorded clip turned back upright via 90° CW + slight compression noise
    const sideways = orig.map((fr) => rotateGray(fr, w, h, 270));
    const [sw, sh] = [sideways[0].w, sideways[0].h];
    const uprightAgain = sideways.map((r, idx) => {
      const u = rotateGray(r.data, sw, sh, 90).data;
      for (let k = 0; k < u.length; k++) u[k] = Math.max(0, Math.min(255, u[k] + ((k + idx) % 5) - 2));
      return u;
    });
    const [uw, uh] = orientedSize(sw, sh, 90);
    const differentTimingOnSameTripod = buildFrames(0.52);

    const hOrig = computeVideoPerceptualHash(orig, w, h);
    const hRot = computeVideoPerceptualHash(uprightAgain, uw, uh);
    const hOtherSet = computeVideoPerceptualHash(differentTimingOnSameTripod, w, h);

    const sameMatch = isSameVideoFingerprint(
      { sha256: 'aaa', pHash: hOrig, duration: 4.2, uprightWidth: w, uprightHeight: h },
      { sha256: 'bbb', pHash: hRot, duration: 4.21, uprightWidth: uw, uprightHeight: uh }
    );
    const diffMatch = isSameVideoFingerprint(
      { sha256: 'aaa', pHash: hOrig, duration: 4.2, uprightWidth: w, uprightHeight: h },
      { sha256: 'ccc', pHash: hOtherSet, duration: 4.2, uprightWidth: w, uprightHeight: h }
    );
    assert(
      'perceptual_dedup_hash_invariance',
      sameMatch.match === true && sameMatch.reason === 'perceptual_vph1' && diffMatch.match === false,
      `rotatedCopyMatch=${sameMatch.match}(bits=${sameMatch.distance?.totalBits}) diffSetMatch=${diffMatch.match}(motionBits=${diffMatch.distance?.motionBits})`
    );
  }

  // 5. Sumo deadlift with exaggerated lean-back vs Conventional deadlift: stops before lean-back, uses interior frames, and rates faster Sumo rep lower RPE!
  {
    const fps = 24;
    const sumoPtsRaw = [];
    for (let i = 0; i <= Math.round(2.8 * fps); i++) {
      const t = i / fps;
      // Sumo: 0.40 m (= 0.889 plates -> 0.249 normY at plateNorm=0.28) pulled cleanly in 0.78s (0.80->1.58s),
      // followed by 0.50s exaggerated backward torso lean (1.58->2.08s) creeping +8.5% vertically & +0.055 horizontally.
      const mainPull = 0.249 * smoothRamp(t, 0.80, 1.58);
      const leanCreep = 0.021 * smoothRamp(t, 1.58, 2.08);
      const horizLean = 0.055 * smoothRamp(t, 1.56, 2.08);
      sumoPtsRaw.push({ time: t, x: 0.48 + horizLean, y: 0.22 + mainPull + leanCreep, confidence: 0.95 });
    }
    const sumoPts = enrichTrackPoints(sumoPtsRaw, fps);
    const sumoReps = refineFloorStartReps(detectReps(sumoPts, 'concentricFirst', 2.8), sumoPts, 2.8);
    const sumoM = sumoReps[primaryRepIndex(sumoReps)].markers;

    // Conventional B: 0.54 m (= 1.20 plates -> 0.336 normY at plateNorm=0.28) pulled in 0.98s (0.80->1.78s).
    const convPts = makeSynthPoints(2.8, fps, (t) => 0.20 + 0.336 * smoothRamp(t, 0.80, 1.78));
    const convReps = refineFloorStartReps(detectReps(convPts, 'concentricFirst', 2.8), convPts, 2.8);
    const convM = convReps[primaryRepIndex(convReps)].markers;

    const mkCal = (romPlates) => ({
      source: 'auto',
      normHeight: 0.28,
      plateUnitsPerNormY: 1 / 0.28,
      romPlates,
      plateDiameterMeters: 0.45,
      metersPerNormY: 0.45 / 0.28,
      romMeters: romPlates * 0.45,
      confidence: 0.9,
    });
    const clipSumoA = {
      duration: 2.8,
      motionPattern: 'concentricFirst',
      hasReliableBarTrack: true,
      points: sumoPts,
      markers: sumoM,
      plateCalibration: mkCal(0.889),
    };
    const clipConvB = {
      duration: 2.8,
      motionPattern: 'concentricFirst',
      hasReliableBarTrack: true,
      points: convPts,
      markers: convM,
      plateCalibration: mkCal(1.20),
    };
    const cmp = compareMetrics(clipSumoA, clipConvB);
    assert(
      'sumo_leanback_and_rom_fairness',
      Math.abs(sumoM.lockout - 1.58) <= 0.11
        && cmp.rawRPEA < cmp.rawRPEB
        && cmp.effortSpeedChangePct < -4,
      `sumoLock=${sumoM.lockout.toFixed(2)}s (exp ~1.58s, not 2.08s) rawRPE=${cmp.rawRPEA.toFixed(2)} vs ${cmp.rawRPEB.toFixed(2)} effortDelta=${cmp.effortSpeedChangePct.toFixed(1)}%`
    );
  }

  // 6. SOTA 3D Pose + Projective Bar-Center + Outer-Rim RGB Calibration (210 kg oblique conventional vs 190 kg sumo w/ green 10 kg inner ring)
  {
    // Part A: RGB moving-edge outer-rim dominance — iso-luminant dark-red 450mm plate (R=138,G=38,B=38, gray≈68)
    // against dark gym wall (gray=68) with a bright green 305mm 10kg change plate (R=55,G=175,B=70) in front!
    const w = 180, h = 260;
    const mkFrame = (cy) => {
      const r = new Float32Array(w * h).fill(68);
      const g = new Float32Array(w * h).fill(68);
      const b = new Float32Array(w * h).fill(68);
      const gray = new Float32Array(w * h).fill(68);
      for (let y = 2; y < h - 2; y++) {
        for (let x = 2; x < w - 2; x++) {
          const dOuter = Math.hypot((x - 118) / 11, (y - cy) / 36); // oblique a/b = 0.305, true b = 36 px (450 mm)!
          const dInner = Math.hypot((x - 118) / 7.5, (y - cy) / 24.4); // 305 mm green 10 kg plate (b = 24.4 px)!
          if (dInner <= 1.0) {
            r[y * w + x] = 52; g[y * w + x] = 176; b[y * w + x] = 72;
          } else if (dOuter <= 1.0) {
            r[y * w + x] = 138; g[y * w + x] = 38; b[y * w + x] = 38;
          }
          const k = y * w + x;
          gray[k] = r[k] * 0.299 + g[k] * 0.587 + b[k] * 0.114;
        }
      }
      return { r, g, b, gray, w, h };
    };
    const eDet = findPlateEllipse(buildMovingEdgeMap(mkFrame(112), mkFrame(172)), { minNormDiam: 0.08, maxNormDiam: 0.36 });

    // Part B: 3D Pose sensor fusion rejecting rogue 21 cm single-sleeve reading on A & 60 cm green-ring reading on B
    const fps = 20;
    const times = Array.from({ length: 65 }, (_, i) => i / fps);
    // Clip A: 0.49 m conventional pull in 1.80s (0.50->2.30s) + 0.60s top-hold tremor (2.30->2.90s), camera scale = 3.25 m/normY
    const poseSamplesA = times.map((t) => {
      const p = smoothRamp(t, 0.50, 2.30);
      const tremor = t > 2.30 ? 0.006 * smoothRamp(t, 2.30, 2.90) : 0;
      const barNormY = 0.34 + (0.49 / 3.25) * p + tremor;
      const hipY2 = 1 - (barNormY + 0.03);
      const shY2 = hipY2 - (0.515 / 3.25) * (0.60 + 0.40 * p);
      const knY2 = hipY2 + (0.425 / 3.25);
      const anY2 = knY2 + (0.420 / 3.25);
      const L = Array.from({ length: 33 }, () => ({ x: 0.45, y: 0.5, z: 0, visibility: 0.92 }));
      const W = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.92 }));
      L[11] = { x: 0.41, y: shY2, visibility: 0.95 }; L[12] = { x: 0.49, y: shY2, visibility: 0.95 };
      L[23] = { x: 0.42, y: hipY2, visibility: 0.95 }; L[24] = { x: 0.48, y: hipY2, visibility: 0.95 };
      L[25] = { x: 0.42, y: knY2, visibility: 0.95 }; L[26] = { x: 0.48, y: knY2, visibility: 0.95 };
      L[27] = { x: 0.42, y: anY2, visibility: 0.95 }; L[28] = { x: 0.48, y: anY2, visibility: 0.95 };
      L[15] = { x: 0.40, y: 1 - barNormY, visibility: 0.94 }; L[16] = { x: 0.50, y: 1 - barNormY, visibility: 0.94 };
      L[17] = L[19] = L[15]; L[18] = L[20] = L[16];
      // 3D world landmarks: hip extends from 85° -> 174° at t = 2.30s
      const hipRad = ((85 + 89 * p) * Math.PI) / 180;
      W[23] = { x: -0.10, y: 0, z: 0 }; W[24] = { x: 0.10, y: 0, z: 0 };
      W[11] = { x: -0.14, y: -0.515 * Math.sin(hipRad * 0.5), z: -0.515 * Math.cos(hipRad * 0.5) };
      W[12] = { x: 0.14, y: W[11].y, z: W[11].z };
      if (p >= 0.96) { W[11] = { x: -0.14, y: -0.512, z: -0.04 }; W[12] = { x: 0.14, y: -0.512, z: -0.04 }; }
      W[25] = { x: -0.10, y: 0.425, z: 0.03 * (1 - p) }; W[26] = { x: 0.10, y: 0.425, z: 0.03 * (1 - p) };
      W[27] = { x: -0.10, y: 0.845, z: 0 }; W[28] = { x: 0.10, y: 0.845, z: 0 };
      W[15] = { x: -0.18, y: 0.45 - 0.49 * p, z: 0 }; W[16] = { x: 0.18, y: 0.45 - 0.49 * p, z: 0 };
      return { time: t, landmarks: L, worldLandmarks: W };
    });
    const poseA = computePoseBiomechanicsFromLandmarks(poseSamplesA, times, 720, 1280, fps);
    // Single-sleeve rigid track on far right sleeve (x = 0.68, foreshortened to 0.78x of center travel!)
    const farSleevePts = enrichTrackPoints(times.map((t) => {
      const p = smoothRamp(t, 0.50, 2.30);
      const tremor = t > 2.30 ? 0.006 * smoothRamp(t, 2.30, 2.90) : 0;
      return { time: t, x: 0.68, y: 0.28 + 0.78 * (0.49 / 3.25) * p + tremor, confidence: 0.94 };
    }), fps);
    const baseRepsA = refineFloorStartReps(detectReps(farSleevePts, 'concentricFirst', 3.2), farSleevePts, 3.2);
    const fusedA = applyPoseToAnalysis({
      sampleFPS: fps,
      motionPattern: 'concentricFirst',
      points: farSleevePts,
      hasReliableBarTrack: true,
      trackingSource: 'autoBar',
      rigidDiagnostics: { isDualSleeveCenter: false },
      detectedReps: baseRepsA,
      selectedRepIndex: 0,
      markers: baseRepsA[0].markers,
    }, poseA);
    // Attach a deliberately broken 21 cm single-plate calibration (`metersPerNormY = 1.40`) -> Pose 3D must rescue it to ~49 cm!
    const clipA = {
      ...fusedA,
      duration: 3.2,
      plateCalibration: { source: 'auto', metersPerNormY: 1.40, plateUnitsPerNormY: 1.40 / 0.45, plateDiameterMeters: 0.45, dualSleeve: false },
    };
    const cmpCheck = compareMetrics(clipA, clipA);
    const romCmA = Math.round((cmpCheck.metricsA.displacementMeters || 0) * 100);
    const lockA = clipA.markers.lockout;

    assert(
      'pose3d_and_oblique_green_plate_fusion',
      Boolean(eDet && Math.abs(eDet.b - 36) <= 3)
        && Math.abs(lockA - 2.30) <= 0.12
        && romCmA >= 44 && romCmA <= 54,
      `outerRedRimB=${eDet?.b?.toFixed(1)}px (exp 36, NOT 24.4 green!) lockA=${lockA.toFixed(2)}s (exp ~2.30s, NOT 2.90s) romA=${romCmA}cm (exp ~49cm, NOT 21cm)`
    );
  }

  // 7. On-device ONNX sleeve rectification & 415 mm physical beam decoder (flush 3×25+1×20 = 210 kg disambiguation)
  {
    // Right-pointing sleeve vs horizontally mirrored Left-pointing sleeve must produce identical canonical geom!
    const kpRight = [[200, 300], [248, 294], [301, 287.5], [189, 212]];
    const kpLeft = kpRight.map(([x, y]) => [640 - x, y]);
    const gR = rectifySleeveGeometry(kpRight);
    const gL = rectifySleeveGeometry(kpLeft);
    const mirrorInv = gR.geom.every((v, i) => Math.abs(v - gL.geom[i]) < 1e-4);

    // Ambiguous flush-stack slot probabilities where slot #3 splits 44% KG_25_RED vs 56% KG_20_BLACK
    // (naive argmax without 415 mm sleeve-fill physics would pick 2×25+1×20 = 160 kg!),
    // while observed sleeveFill = 0.480 (199 mm / 415 mm = 3×25 + 1×20) and plateCount = 3.95 -> MUST decode 210 kg!
    const mkRow = (entries) => {
      const r = new Float64Array(17).fill(1e-4);
      for (const [idx, p] of entries) r[idx] = p;
      const s = r.reduce((a, b) => a + b, 0);
      return r.map((v) => v / s);
    };
    const slotProbs = [
      mkRow([[1, 0.94]]),                 // #1: KG_25_RED
      mkRow([[1, 0.91]]),                 // #2: KG_25_RED
      mkRow([[1, 0.44], [3, 0.54]]),      // #3: ambiguous 44% KG_25_RED vs 54% KG_20_BLACK!
      mkRow([[3, 0.52], [0, 0.46]]),      // #4: 52% KG_20_BLACK vs 46% EMPTY
      mkRow([[0, 0.97]]),
      mkRow([[0, 0.99]]),
      mkRow([[0, 0.99]]),
      mkRow([[0, 0.99]]),
    ];
    const decoded210 = decodeConsensusLoad([{
      obsWeight: 1.0,
      slotProbs,
      unitProbs: new Float64Array([0.96, 0.04]),
      styleProbs: new Float64Array([0.85, 0.10, 0.03, 0.01, 0.01, 0.0]),
      sleeveFill: 0.480,
      plateCount: 3.95,
    }]);

    assert(
      'local_onnx_sleeve_rectification_and_415mm_beam_decoder',
      mirrorInv && decoded210?.unit === 'kg' && Math.abs((decoded210?.total || 0) - 210) < 0.1,
      `mirrorInv=${mirrorInv} fSleeveKp=${gR.geom[4].toFixed(3)} decoded=${decoded210?.total}kg (${decoded210?.summary})`
    );
  }

  return checks;
}

// MARK: - `run` & `dedup-check` Commands (Scorecard & 2+ Eval Set Regression Gate)

function evaluateSingleCase(evalCase) {
  const sameKey = evalCase.sameVideo ? 'shared' : null;
  const predA = hydrateClipFromData(evalCase.clipA, sameKey);
  const predB = hydrateClipFromData(evalCase.clipB, sameKey);
  const cmp = compareMetrics(predA, predB);

  const evalClip = (slotLabel, pred, exp) => {
    const tol = exp.tolerances || { repStart: 0.14, concentricOnset: 0.12, lockout: 0.14 };
    const eStart = Math.abs(pred.markers.repStart - exp.markers.repStart);
    const eOnset = Math.abs(pred.markers.concentricOnset - exp.markers.concentricOnset);
    const eLock = Math.abs(pred.markers.lockout - exp.markers.lockout);
    const patOk = pred.motionPattern === exp.motionPattern;
    const startOk = eStart <= tol.repStart;
    const onsetOk = eOnset <= tol.concentricOnset;
    const lockOk = eLock <= tol.lockout;
    const failures = [];
    if (!patOk) failures.push(`${slotLabel}.pattern(${pred.motionPattern}!=${exp.motionPattern})`);
    if (!startOk) failures.push(`${slotLabel}.repStart(${pred.markers.repStart.toFixed(3)} vs ${exp.markers.repStart.toFixed(3)}, err=${Math.round(eStart * 1000)}ms)`);
    if (!onsetOk) failures.push(`${slotLabel}.onset(${pred.markers.concentricOnset.toFixed(3)} vs ${exp.markers.concentricOnset.toFixed(3)}, err=${Math.round(eOnset * 1000)}ms)`);
    if (!lockOk) failures.push(`${slotLabel}.lockout(${pred.markers.lockout.toFixed(3)} vs ${exp.markers.lockout.toFixed(3)}, err=${Math.round(eLock * 1000)}ms)`);
    return { patOk, eStart, eOnset, eLock, ok: failures.length === 0, failures };
  };

  const rA = evalClip('A', predA, evalCase.clipA.expected);
  const rB = evalClip('B', predB, evalCase.clipB.expected);

  const predFaster = cmp.relativeSpeedRatio > 1.02 ? 'b' : (cmp.relativeSpeedRatio < 0.98 ? 'a' : 'tie');
  const expFaster = evalCase.expectedComparison?.fasterRep || null;
  const fasterOk = !expFaster || predFaster === expFaster;
  const failures = [...rA.failures, ...rB.failures];
  if (!fasterOk) failures.push(`fasterRep(${predFaster}!=${expFaster}, ratio=${cmp.relativeSpeedRatio.toFixed(3)})`);

  return {
    id: evalCase.id,
    passed: failures.length === 0,
    failures,
    patternHits: Number(rA.patOk) + Number(rB.patOk),
    fasterOk,
    errorsSec: {
      start: [rA.eStart, rB.eStart],
      onset: [rA.eOnset, rB.eOnset],
      lockout: [rA.eLock, rB.eLock],
    },
    predicted: {
      A: { pattern: predA.motionPattern, markers: { repStart: r4(predA.markers.repStart), concentricOnset: r4(predA.markers.concentricOnset), lockout: r4(predA.markers.lockout) } },
      B: { pattern: predB.motionPattern, markers: { repStart: r4(predB.markers.repStart), concentricOnset: r4(predB.markers.concentricOnset), lockout: r4(predB.markers.lockout) } },
      relativeSpeedRatio: r4(cmp.relativeSpeedRatio),
      relativeSpeedBasis: cmp.relativeSpeedBasis,
      fasterRep: predFaster,
    },
  };
}

function meanMs(arr) {
  if (!arr.length) return 0;
  return Math.round((arr.reduce((a, b) => a + b, 0) / arr.length) * 1000 * 10) / 10;
}

function cmdDedupCheck() {
  const cases = loadAllEvalCases();
  const res = verifyDatasetUniqueVideos(cases);
  console.log(`Dataset Dedup Check: ${res.ok ? 'PASS' : 'FAIL'} (${res.totalCases} case(s), ${res.uniqueVideos} unique physical video(s))`);
  if (res.nearestNonMatch) {
    console.log(`Nearest distinct video pair: ${res.nearestNonMatch.pair} -> ${res.nearestNonMatch.totalBits}/320 bits (spatial ${res.nearestNonMatch.spatialBits}/192, motion ${res.nearestNonMatch.motionBits}/128)`);
  }
  if (!res.ok) {
    for (const v of res.violations) console.error(`  ! ${v}`);
    process.exit(1);
  }
}

function cmdRun(flags) {
  const ds = loadDataset();
  const cases = loadAllEvalCases(ds);
  const minGateCases = ds.minCasesForRegressionGate || 2;
  const dedupAudit = verifyDatasetUniqueVideos(cases);
  const invariants = runCoreInvariants();
  const caseResults = cases.map(evaluateSingleCase);

  const starts = caseResults.flatMap((r) => r.errorsSec.start);
  const onsets = caseResults.flatMap((r) => r.errorsSec.onset);
  const locks = caseResults.flatMap((r) => r.errorsSec.lockout);
  const allErrs = [...starts, ...onsets, ...locks];

  const metrics = {
    totalCases: cases.length,
    uniqueVideos: dedupAudit.uniqueVideos,
    passedCases: caseResults.filter((r) => r.passed).length,
    invariantsPassed: invariants.filter((c) => c.ok).length,
    invariantsTotal: invariants.length,
    patternAccuracyPct: cases.length
      ? Math.round((caseResults.reduce((s, r) => s + r.patternHits, 0) / (cases.length * 2)) * 1000) / 10
      : 100,
    fasterRepAccuracyPct: cases.length
      ? Math.round((caseResults.filter((r) => r.fasterOk).length / cases.length) * 1000) / 10
      : 100,
    repStartMAE_ms: meanMs(starts),
    concentricOnsetMAE_ms: meanMs(onsets),
    lockoutMAE_ms: meanMs(locks),
    overallMarkerMAE_ms: meanMs(allErrs),
    maxMarkerError_ms: allErrs.length ? Math.round(Math.max(...allErrs) * 1000 * 10) / 10 : 0,
  };

  const gateActive = cases.length >= minGateCases;
  const regressions = [];

  if (!dedupAudit.ok) {
    regressions.push(...dedupAudit.violations);
  }
  for (const inv of invariants) {
    if (!inv.ok) regressions.push(`Invariant failed: ${inv.name} (${inv.detail})`);
  }
  for (const cr of caseResults) {
    if (!cr.passed) regressions.push(`Eval case "${cr.id}" failed: ${cr.failures.join('; ')}`);
  }

  let baseline = null;
  if (fs.existsSync(SCORECARD_PATH)) {
    try { baseline = JSON.parse(fs.readFileSync(SCORECARD_PATH, 'utf8')); } catch { baseline = null; }
  }

  if (gateActive && baseline?.metrics && !flags['update-baseline']) {
    const bm = baseline.metrics;
    if (metrics.patternAccuracyPct < (bm.patternAccuracyPct ?? 100)) {
      regressions.push(`Pattern accuracy regressed: ${metrics.patternAccuracyPct}% < baseline ${bm.patternAccuracyPct}%`);
    }
    if (metrics.fasterRepAccuracyPct < (bm.fasterRepAccuracyPct ?? 100)) {
      regressions.push(`Faster-rep accuracy regressed: ${metrics.fasterRepAccuracyPct}% < baseline ${bm.fasterRepAccuracyPct}%`);
    }
    // Compare MAE on matching baseline case IDs or overall MAE (+15 ms tolerance for cross-set drift, +25 ms per-marker)
    if (bm.totalCases === metrics.totalCases) {
      if (metrics.overallMarkerMAE_ms > (bm.overallMarkerMAE_ms ?? 0) + 15) {
        regressions.push(`Overall marker MAE regressed: ${metrics.overallMarkerMAE_ms}ms > baseline ${bm.overallMarkerMAE_ms}ms + 15ms`);
      }
      if (metrics.concentricOnsetMAE_ms > (bm.concentricOnsetMAE_ms ?? 0) + 25) {
        regressions.push(`Drive onset MAE regressed: ${metrics.concentricOnsetMAE_ms}ms > baseline ${bm.concentricOnsetMAE_ms}ms + 25ms`);
      }
      if (metrics.lockoutMAE_ms > (bm.lockoutMAE_ms ?? 0) + 25) {
        regressions.push(`Lockout MAE regressed: ${metrics.lockoutMAE_ms}ms > baseline ${bm.lockoutMAE_ms}ms + 25ms`);
      }
    }
  }

  const scorecard = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    regressionGateActive: gateActive,
    minCasesForRegressionGate: minGateCases,
    dedupUniqueVideoAudit: dedupAudit.ok ? 'PASS' : 'FAIL',
    metrics,
    cases: Object.fromEntries(caseResults.map((r) => [r.id, { passed: r.passed, predicted: r.predicted }])),
  };

  if (flags['update-baseline'] || (!fs.existsSync(SCORECARD_PATH) && regressions.length === 0)) {
    ensureDirs();
    fs.writeFileSync(SCORECARD_PATH, `${JSON.stringify(scorecard, null, 2)}\n`, 'utf8');
  }

  if (flags.json) {
    console.log(JSON.stringify({ scorecard, regressions }, null, 2));
  } else {
    console.log('==================== REPCOMPARE EVAL SCORECARD ====================');
    console.log(`Unique-Video Dedup Audit : ${dedupAudit.ok ? 'PASS' : 'FAIL'} (${metrics.uniqueVideos} unique physical video(s) across ${metrics.totalCases} eval set(s))`);
    console.log(`Core Invariant Benchmark : ${metrics.invariantsPassed}/${metrics.invariantsTotal} passed`);
    console.log(`Real-Trace Eval Cases    : ${metrics.passedCases}/${metrics.totalCases} passed`);
    if (metrics.totalCases > 0) {
      console.log(`Marker MAE               : overall=${metrics.overallMarkerMAE_ms}ms (start=${metrics.repStartMAE_ms}ms, onset=${metrics.concentricOnsetMAE_ms}ms, lockout=${metrics.lockoutMAE_ms}ms, max=${metrics.maxMarkerError_ms}ms)`);
      console.log(`Classification & Speed   : pattern=${metrics.patternAccuracyPct}% | fasterRep=${metrics.fasterRepAccuracyPct}%`);
    }
    console.log(
      `2+ Regression Gate       : ${gateActive ? 'ACTIVE (enforcing non-regression vs evals/scorecard.json)' : `MONITORING (${metrics.totalCases}/${minGateCases} eval sets in place — activates automatically at ${minGateCases}+)`}`
    );
    for (const cr of caseResults) {
      console.log(`  [${cr.passed ? 'PASS' : 'FAIL'}] ${cr.id} -> A=${JSON.stringify(cr.predicted.A.markers)} B=${JSON.stringify(cr.predicted.B.markers)} faster=${cr.predicted.fasterRep} (${cr.predicted.relativeSpeedRatio}x)`);
    }
    if (regressions.length > 0) {
      console.error('\nREGRESSIONS / FAILURES:');
      for (const r of regressions) console.error(`  ! ${r}`);
    } else {
      console.log('\nALL EVALS & INVARIANTS PASSED');
    }
  }

  if (regressions.length > 0 && (flags.gate || !dedupAudit.ok)) {
    process.exit(1);
  }
}

// MARK: - Main Entrypoint

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const { cmd, positional, flags } = parseArgs(process.argv.slice(2));
  try {
    if (cmd === 'pull') cmdPull(flags);
    else if (cmd === 'list') cmdList();
    else if (cmd === 'inspect') cmdInspect(positional[0], flags);
    else if (cmd === 'promote') cmdPromote(positional[0], flags);
    else if (cmd === 'dedup-check') cmdDedupCheck();
    else if (cmd === 'run') cmdRun(flags);
    else {
      console.error(`Unknown command "${cmd}". Use: pull | list | inspect | promote | dedup-check | run`);
      process.exit(1);
    }
  } catch (err) {
    console.error(`ERROR: ${err?.message || err}`);
    process.exit(1);
  }
}
