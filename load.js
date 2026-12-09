/**
 * Cloud Multimodal Vision with Google Gemini (opt-in: the user pastes their own free API key).
 *
 * One single fast Gemini Flash request per clip analyzes TWO compact JPEG images:
 *   1. A 20-tile timestamped storyboard contact sheet (#01 0.00s … #20 T.TTs) for state-of-the-art
 *      semantic rep boundary localization (distinguishing setup, slack pull, unrack & walkout from
 *      true rep start, turnaround, and lockout) + upright orientation check.
 *   2. One high-resolution still frame for reading barbell plate loading (lb & colour-coded kg)
 *      and localizing the outer plate centre (x, y) to seed sub-pixel local tracking.
 *
 * The raw video file never leaves the device.
 */

import { orientedSize, drawVideoOriented } from './engine.js?v=16';

export const LB_PER_KG = 2.20462262;
const KEY_STORAGE = 'rc_gemini_key';
const ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models';
// Newest first; on "model not found"/quota/overload we fall through to the next one.
const MODELS = ['gemini-flash-latest', 'gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-2.5-flash', 'gemini-3.5-flash-lite'];
const TIMEOUT_MS = 30000;

export function getApiKey() {
  try { return (localStorage.getItem(KEY_STORAGE) || '').trim(); } catch { return ''; }
}

export function setApiKey(key) {
  try {
    const k = (key || '').trim();
    if (k) localStorage.setItem(KEY_STORAGE, k);
    else localStorage.removeItem(KEY_STORAGE);
  } catch { /* private mode */ }
}

export function toKg(value, unit) { return unit === 'kg' ? value : value / LB_PER_KG; }
export function fromKg(kg, unit) { return unit === 'kg' ? kg : kg * LB_PER_KG; }

const PLATE_RULES = `How to read the barbell weight:
- Read the plates on whichever sleeve of the LIFTED barbell is most clearly visible (ignore background plates stored on racks/trees). Assume symmetric loading, so report platesPerSide for ONE side only.
- Decide the unit system first:
  * Pound gyms: 45, 35, 25, 10, 5, 2.5 lb plates (iron or bumper). Standard 45 is full-size 450 mm; 35/25 are smaller iron discs or thinner full-size bumpers. Bar = 45 lb.
  * Kilogram / IPF / IWF calibrated or gym plates: red 25 kg, blue 20 kg, yellow 15 kg, green 10 kg, white 5 kg; small change plates red 2.5 kg, blue 2 kg, yellow 1.5 kg, green 1.25 kg, white 1 kg. Bar = 20 kg (15 kg women's bar).
  * Coloured plates do NOT automatically mean kg: some lb bumper sets are coloured (45 lb blue, 35 lb yellow, 25 lb green, 10 lb white/black). Prefer printed numbers when legible; otherwise use plate thickness, hub style, and gym context.
- Competition collars = 5 kg total (2.5 kg each); spring clips / plastic collars = 0.
- Trap/hex bar ≈ 45–60 lb / 20–25 kg; safety squat bar ≈ 65 lb / 30 kg.
- Give your single best estimate even if partially occluded (lowering confidence); only set totalLoad to 0 if no loaded barbell is visible.`;

const ORIENTATION_RULES = `Orientation check:
- The images should already be upright (floor at the bottom, gravity pointing down; for bench press the bench and lifter are horizontal with the floor at the bottom). If the whole scene is still sideways or upside down, set rotationToUpright to the clockwise degrees ("90", "180" or "270") needed to make the floor sit at the bottom; otherwise "0".`;

const PROMPT = `You are an expert powerlifting spotter and meet loader. These are still frames from ONE video of ONE barbell lift (squat, bench press or deadlift). Work out the total weight on the bar.

${PLATE_RULES}

${ORIENTATION_RULES}

Return JSON only.`;

function buildVisionPrompt(clipDuration, tileCount, hiResTime) {
  return `You are a precision biomechanics analyst and powerlifting head referee.
Image 1 is a chronological ${tileCount}-tile storyboard spanning a ${clipDuration.toFixed(2)}s lifting video clip. Each tile has its index and exact timestamp in seconds printed in the top-left badge (e.g. "#08 1.68s") plus faint horizontal height guide lines at 25%, 50%, and 75%.
Image 2 is a high-resolution frame from the same clip at t = ${hiResTime.toFixed(2)}s.

TASK 1 — IDENTIFY THE LIFT & EXACT REP TIMESTAMPS (interpolate between adjacent storyboard tiles to ~0.05s precision):
- Set liftType and motionPattern:
  * "concentricFirst" = lift starts from rest at the bottom and drives UP first (deadlift, conventional or sumo, barbell row, clean/snatch, pin press/squat from bottom pins).
  * "eccentricFirst" = lift starts supported at the top, lowers DOWN first, then drives UP to lockout (squat, bench press, overhead press).
- Report ONLY genuine lift repetitions in \`reps\` (chronological). STRICTLY EXCLUDE setup and post-rep motion:
  * For DEADLIFT / concentricFirst (both conventional and wide-stance sumo):
    - Walking up to the bar, hinging/bending down to grip, rolling the bar toward the shins, pumping the hips up and down, and pulling slack/bending the bar while the outer plates STILL TOUCH THE FLOOR are ALL SETUP — NOT part of the rep!
    - \`concentricOnset\` (and \`repStart\`, which MUST equal \`concentricOnset\`) is the EXACT timestamp when ALL plates break contact with the floor and begin continuous upward travel. Compare the gap/shadow under the plates and plate height against the horizontal guide lines across adjacent tiles, and interpolate between the last tile on the floor and the first tile off the floor.
    - \`lockout\` is the EXACT timestamp when the knees and hips first reach full upright standing extension and main upward bar travel finishes — STRICTLY BEFORE any exaggerated backward torso/shoulder lean, lumbar hyperextension, shoulder shrug, standing hold, breath, or lowering/dropping of the bar. Do NOT include backward lean-back after upright extension or the deadlift descent.
  * For SQUAT / BENCH / PRESS / eccentricFirst:
    - Unracking from J-hooks, walking backward out of the squat rack, bringing the bench bar out over the chest, and standing/holding to brace are ALL SETUP — NOT part of the rep!
    - \`repStart\` is the EXACT timestamp when — AFTER finishing unrack, walkout, and top bracing — the bar begins continuous downward eccentric descent.
    - \`concentricOnset\` is the EXACT timestamp when the bar finishes the bottom turnaround (or finishes a chest/bottom pause) and begins driving upward.
    - \`lockout\` is the EXACT timestamp when upward bar drive stops at full extension — BEFORE holding at the top, walking forward, or re-racking into hooks.

TASK 2 — LOCATE THE OUTER PLATE IN IMAGE 2 (t = ${hiResTime.toFixed(2)}s):
- Set \`plateCenterX\` and \`plateCenterY\` (0 to 1, x from left edge, y from top edge) to the centre/hub of the clearest outer plate mounted on the LIFTED barbell in Image 2 (never background plates on storage trees). Set -1 if no plate is visible.
- Also set \`plateDiameterNormY\` (0 to 1) to that outer plate's vertical top-to-bottom diameter divided by Image 2's total height (or -1 if not visible).

TASK 3 — ORIENTATION & BARBELL WEIGHT:
${ORIENTATION_RULES}

${PLATE_RULES}

Return JSON only.`;
}

const LOAD_PROPERTIES = {
  unit: { type: 'STRING', enum: ['lb', 'kg'] },
  barWeight: { type: 'NUMBER', description: 'Bar weight in the chosen unit' },
  platesPerSide: {
    type: 'ARRAY',
    description: 'Plates on ONE side, heaviest first',
    items: {
      type: 'OBJECT',
      properties: { weight: { type: 'NUMBER' }, count: { type: 'INTEGER' } },
      required: ['weight', 'count'],
    },
  },
  collarsTotal: { type: 'NUMBER', description: 'Total collar weight for both sides, 0 for spring clips' },
  totalLoad: { type: 'NUMBER', description: 'bar + 2 × plates per side + collars' },
  confidence: { type: 'NUMBER', description: '0 to 1 confidence in the barbell weight reading' },
  summary: { type: 'STRING', description: 'Short loading description, e.g. "4×45 per side + bar"' },
  rotationToUpright: { type: 'STRING', enum: ['0', '90', '180', '270'], description: 'Clockwise degrees needed to make the frames upright (floor at the bottom)' },
};

const SCHEMA = {
  type: 'OBJECT',
  properties: LOAD_PROPERTIES,
  required: ['unit', 'barWeight', 'platesPerSide', 'collarsTotal', 'totalLoad', 'confidence', 'summary', 'rotationToUpright'],
};

const VISION_SCHEMA = {
  type: 'OBJECT',
  properties: {
    ...LOAD_PROPERTIES,
    liftType: { type: 'STRING', enum: ['deadlift', 'squat', 'bench_press', 'overhead_press', 'row', 'olympic_pull', 'other'] },
    motionPattern: { type: 'STRING', enum: ['concentricFirst', 'eccentricFirst'] },
    repConfidence: { type: 'NUMBER', description: '0 to 1 confidence in rep timestamps' },
    plateCenterX: { type: 'NUMBER', description: '0..1 x of outer plate hub on lifted bar in Image 2, or -1' },
    plateCenterY: { type: 'NUMBER', description: '0..1 y of outer plate hub on lifted bar in Image 2, or -1' },
    plateDiameterNormY: { type: 'NUMBER', description: '0..1 vertical plate diameter / image height in Image 2, or -1' },
    reps: {
      type: 'ARRAY',
      description: 'Every genuine lift rep in chronological order (excluding setup, walkout, slack pull, and post-lockout drop/rack)',
      items: {
        type: 'OBJECT',
        properties: {
          repStart: { type: 'NUMBER', description: 'Seconds: plate lift-off for deadlift; start of descent after walkout/settle for squat/bench' },
          concentricOnset: { type: 'NUMBER', description: 'Seconds: plate lift-off for deadlift; bottom turnaround / end of pause for squat/bench' },
          lockout: { type: 'NUMBER', description: 'Seconds: exact moment upward bar motion stops at lockout' },
        },
        required: ['repStart', 'concentricOnset', 'lockout'],
      },
    },
  },
  required: [
    'liftType', 'motionPattern', 'repConfidence', 'plateCenterX', 'plateCenterY', 'reps',
    'unit', 'barWeight', 'platesPerSide', 'collarsTotal', 'totalLoad', 'confidence', 'summary', 'rotationToUpright',
  ],
};

function extractJSON(text) {
  if (!text) return null;
  try { return JSON.parse(text); } catch { /* fall through */ }
  const m = text.match(/\{[\s\S]*\}/);
  if (!m) return null;
  try { return JSON.parse(m[0]); } catch { return null; }
}

/** Turn the model's breakdown into a validated load. Exported for tests. */
export function interpretLoadReading(r) {
  if (!r || typeof r !== 'object') return null;
  const unit = r.unit === 'kg' ? 'kg' : 'lb';
  const plates = Array.isArray(r.platesPerSide) ? r.platesPerSide : [];
  let perSide = 0;
  for (const p of plates) {
    const w = Number(p?.weight);
    const c = Math.round(Number(p?.count));
    if (w > 0 && w <= (unit === 'kg' ? 50 : 100) && c > 0 && c <= 12) perSide += w * c;
  }
  const defaultBar = unit === 'kg' ? 20 : 45;
  let bar = Number(r.barWeight);
  if (!(bar > 0 && bar <= (unit === 'kg' ? 40 : 90))) bar = defaultBar;
  let collars = Number(r.collarsTotal);
  if (!(collars >= 0 && collars <= (unit === 'kg' ? 10 : 22))) collars = 0;
  const computed = perSide > 0 ? bar + 2 * perSide + collars : 0;
  const stated = Number(r.totalLoad);
  const total = computed > 0 ? computed : (stated > 0 ? stated : 0);
  if (!(total > 0)) return null;
  const confidence = Math.max(0, Math.min(1, Number(r.confidence) || 0));
  const fmt = (v) => (Math.round(v * 100) / 100).toString();
  const breakdown = plates
    .filter((p) => Number(p?.weight) > 0 && Number(p?.count) > 0)
    .map((p) => `${Math.round(p.count)}×${fmt(Number(p.weight))}`)
    .join(' + ');
  const summary = breakdown
    ? `${breakdown} per side + ${fmt(bar)} bar${collars > 0 ? ` + ${fmt(collars)} collars` : ''}`
    : (typeof r.summary === 'string' ? r.summary.slice(0, 80) : '');
  const rot = parseInt(r.rotationToUpright, 10);
  const rotationToUpright = [90, 180, 270].includes(rot) ? rot : 0;
  return { unit, total, kg: toKg(total, unit), confidence, summary, rotationToUpright };
}

/**
 * Validates a unified Cloud Vision response (rep timing + orientation + plate hub + barbell load).
 * Backwards-compatible with load-only responses and resilient when plates are occluded/unloaded.
 */
export function interpretVisionReading(r, clipDuration = 60, hiResTime = 0) {
  if (!r || typeof r !== 'object') return null;
  const load = interpretLoadReading(r);
  const rot = parseInt(r.rotationToUpright, 10);
  const rotationToUpright = [90, 180, 270].includes(rot) ? rot : 0;

  const liftType = typeof r.liftType === 'string' ? r.liftType : null;
  let motionPattern = r.motionPattern === 'concentricFirst' || r.motionPattern === 'eccentricFirst' ? r.motionPattern : null;
  if (!motionPattern && liftType) {
    if (['deadlift', 'row', 'olympic_pull'].includes(liftType)) motionPattern = 'concentricFirst';
    else if (['squat', 'bench_press', 'overhead_press'].includes(liftType)) motionPattern = 'eccentricFirst';
  }

  const dur = Math.max(0.3, Number(clipDuration) || 60);
  const rawReps = Array.isArray(r.reps) ? r.reps : [];
  const reps = [];
  for (const item of rawReps) {
    const on = Number(item?.concentricOnset);
    const lock = Number(item?.lockout);
    let start = Number(item?.repStart);
    if (!Number.isFinite(on) || !Number.isFinite(lock)) continue;
    if (on < -0.2 || lock > dur + 0.5 || lock <= on + 0.15) continue;
    const cOn = Math.max(0, Math.min(dur - 0.1, on));
    const cLock = Math.max(cOn + 0.15, Math.min(dur, lock));
    if (motionPattern === 'concentricFirst' || !Number.isFinite(start)) start = cOn;
    const cStart = Math.max(0, Math.min(cOn, start));
    reps.push({ repStart: cStart, concentricOnset: cOn, lockout: cLock });
  }
  reps.sort((a, b) => a.concentricOnset - b.concentricOnset);

  const repConfidence = reps.length > 0
    ? Math.max(0, Math.min(1, Number.isFinite(Number(r.repConfidence)) ? Number(r.repConfidence) : 0.8))
    : 0;

  const px = Number(r.plateCenterX);
  const py = Number(r.plateCenterY);
  const plateTarget = Number.isFinite(px) && Number.isFinite(py) && px >= 0.01 && px <= 0.99 && py >= 0.01 && py <= 0.99
    ? { x: px, y: py, frameTime: hiResTime }
    : null;
  const pd = Number(r.plateDiameterNormY);
  const plateDiameterNormY = Number.isFinite(pd) && pd >= 0.035 && pd <= 0.60 ? pd : null;

  if (!load && reps.length === 0 && !rotationToUpright) return null;
  return { liftType, motionPattern, rotationToUpright, repConfidence, reps, plateTarget, plateDiameterNormY, load };
}

function drawTileOriented(ctx, src, rot, dx, dy, dw, dh) {
  ctx.save();
  ctx.translate(dx, dy);
  drawVideoOriented(ctx, src, rot, dw, dh);
  ctx.restore();
}

/**
 * Renders the 2-image Cloud Vision payload from `analysis.visionRaw`:
 *   [0] 20-tile timestamped upright storyboard contact sheet (#01 0.00s … #20 T.TTs)
 *   [1] 1024 px upright high-res plate & lifter frame
 */
export function buildVisionPayload(visionRaw, rotation = 0) {
  if (!visionRaw?.tiles?.length) return null;
  const tiles = visionRaw.tiles;
  const first = tiles[0].canvas;
  const [uw, uh] = orientedSize(first.width || 180, first.height || 320, rotation);
  const portrait = uh >= uw;
  const cols = portrait ? 5 : 4;
  const rows = Math.max(1, Math.ceil(tiles.length / cols));
  const maxBoardSide = 1360;
  const scale = Math.min(maxBoardSide / (cols * uw), maxBoardSide / (rows * uh));
  const tw = Math.max(96, Math.round(uw * scale));
  const th = Math.max(96, Math.round(uh * scale));
  const gap = 2;

  const board = document.createElement('canvas');
  board.width = cols * tw + (cols - 1) * gap;
  board.height = rows * th + (rows - 1) * gap;
  const ctx = board.getContext('2d');
  ctx.fillStyle = '#0B0D11';
  ctx.fillRect(0, 0, board.width, board.height);

  tiles.forEach((tile, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x = col * (tw + gap);
    const y = row * (th + gap);
    drawTileOriented(ctx, tile.canvas, rotation, x, y, tw, th);

    // Subtle horizontal height ruler lines at 25 %, 50 %, 75 % so subtle plate lift-off is obvious.
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.17)';
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const gy = Math.round(y + th * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + tw, gy);
      ctx.stroke();
    }

    // High-contrast top-left timestamp badge: "#08 1.68s"
    const numTxt = `#${String(idx + 1).padStart(2, '0')}`;
    const timeTxt = `${tile.time.toFixed(2)}s`;
    ctx.font = '700 13px ui-monospace, "JetBrains Mono", Menlo, monospace';
    const wNum = ctx.measureText(numTxt).width;
    const wTime = ctx.measureText(timeTxt).width;
    const pillW = Math.ceil(wNum + wTime + 15);
    ctx.fillStyle = 'rgba(7, 9, 13, 0.86)';
    ctx.fillRect(x + 3, y + 3, pillW, 20);
    ctx.fillStyle = '#38BDF8';
    ctx.textBaseline = 'middle';
    ctx.fillText(numTxt, x + 7, y + 13.5);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillText(timeTxt, x + 7 + wNum + 5, y + 13.5);
  });

  const sbUrl = board.toDataURL('image/jpeg', 0.82);
  const storyboardJpeg = sbUrl.slice(sbUrl.indexOf(',') + 1);

  const hiSrc = visionRaw.hiResCanvas || tiles[Math.floor(tiles.length / 2)].canvas;
  const [hw, hh] = orientedSize(hiSrc.width || 576, hiSrc.height || 1024, rotation);
  const hs = Math.min(1, 1024 / Math.max(hw, hh));
  const hiCanvas = document.createElement('canvas');
  hiCanvas.width = Math.max(64, Math.round(hw * hs));
  hiCanvas.height = Math.max(64, Math.round(hh * hs));
  drawVideoOriented(hiCanvas.getContext('2d'), hiSrc, rotation, hiCanvas.width, hiCanvas.height);
  const hiUrl = hiCanvas.toDataURL('image/jpeg', 0.85);
  const plateJpeg = hiUrl.slice(hiUrl.indexOf(',') + 1);

  return {
    images: [storyboardJpeg, plateJpeg],
    tileCount: tiles.length,
    hiResTime: visionRaw.hiResTime || 0,
  };
}

class GeminiError extends Error {
  constructor(message, { status = 0, retryNextModel = false, fatal = false } = {}) {
    super(message);
    this.status = status;
    this.retryNextModel = retryNextModel;
    this.fatal = fatal;
  }
}

async function requestGeminiJSON(model, key, prompt, schema, jpegBase64List) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const parts = [{ text: prompt }, ...jpegBase64List.map((data) => ({ inline_data: { mime_type: 'image/jpeg', data } }))];
    const res = await fetch(`${ENDPOINT}/${encodeURIComponent(model)}:generateContent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: JSON.stringify({
        contents: [{ role: 'user', parts }],
        generationConfig: { responseMimeType: 'application/json', responseSchema: schema, temperature: 0.1 },
      }),
      signal: ctrl.signal,
    });
    if (!res.ok) {
      let msg = '';
      try { msg = (await res.json())?.error?.message || ''; } catch { /* ignore */ }
      const lower = msg.toLowerCase();
      if (res.status === 400 && (lower.includes('api key') || lower.includes('api_key'))) {
        throw new GeminiError('Gemini rejected the API key.', { status: 400, fatal: true });
      }
      if (res.status === 401 || res.status === 403) {
        throw new GeminiError('Gemini rejected the API key.', { status: res.status, fatal: true });
      }
      const modelIssue = res.status === 404 || (res.status === 400 && lower.includes('model'));
      const transient = res.status === 429 || res.status >= 500;
      throw new GeminiError(msg || `Gemini error ${res.status}`, { status: res.status, retryNextModel: modelIssue || transient });
    }
    const json = await res.json();
    const text = (json?.candidates?.[0]?.content?.parts || []).map((p) => p.text || '').join('');
    return extractJSON(text);
  } catch (err) {
    if (err?.name === 'AbortError') throw new GeminiError('Gemini took too long to answer.', { retryNextModel: true });
    if (err instanceof GeminiError) throw err;
    throw new GeminiError('Couldn\u2019t reach Gemini (offline?).', { retryNextModel: false });
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Unified Cloud Vision analysis on [storyboardJpeg, highResPlateJpeg].
 * Resolves to { liftType, motionPattern, rotationToUpright, repConfidence, reps, plateTarget, load, model }.
 */
export async function analyzeClipWithGemini(payload, clipDuration, key = getApiKey()) {
  if (!key) throw new GeminiError('No Gemini key.', { fatal: true });
  if (!payload?.images?.length) throw new GeminiError('No frames to analyze.');
  const prompt = buildVisionPrompt(clipDuration, payload.tileCount || 20, payload.hiResTime || 0);
  let lastErr = null;
  for (const model of MODELS) {
    try {
      const raw = await requestGeminiJSON(model, key, prompt, VISION_SCHEMA, payload.images);
      const parsed = interpretVisionReading(raw, clipDuration, payload.hiResTime || 0);
      if (!parsed) throw new GeminiError('Couldn\u2019t read the lift or plates clearly.', { retryNextModel: false });
      return { ...parsed, model };
    } catch (err) {
      lastErr = err;
      if (!err.retryNextModel) break;
    }
  }
  throw lastErr || new GeminiError('Gemini couldn\u2019t analyze this clip.');
}

/**
 * Read the load from 1–3 base64 JPEG frames. Resolves to
 * { unit, total, kg, confidence, summary, rotationToUpright, model } or throws an Error.
 */
export async function readLoadWithGemini(jpegBase64List, key = getApiKey()) {
  if (!key) throw new GeminiError('No Gemini key.', { fatal: true });
  if (!jpegBase64List?.length) throw new GeminiError('No frames to read.');
  let lastErr = null;
  for (const model of MODELS) {
    try {
      const raw = await requestGeminiJSON(model, key, PROMPT, SCHEMA, jpegBase64List);
      const parsed = interpretLoadReading(raw);
      if (!parsed) throw new GeminiError('Couldn\u2019t see the plates clearly.', { retryNextModel: false });
      return { ...parsed, model };
    } catch (err) {
      lastErr = err;
      if (!err.retryNextModel) break;
    }
  }
  throw lastErr || new GeminiError('Gemini couldn\u2019t read the load.');
}

/** Grab the current video frame, turned upright, as base64 JPEG (long side ≤ maxSide). */
export function grabJpegBase64(video, rotation = 0, maxSide = 1024, quality = 0.85) {
  const [vw, vh] = orientedSize(video.videoWidth || 720, video.videoHeight || 1280, rotation);
  const s = Math.min(1, maxSide / Math.max(vw, vh));
  const c = document.createElement('canvas');
  c.width = Math.max(16, Math.round(vw * s));
  c.height = Math.max(16, Math.round(vh * s));
  drawVideoOriented(c.getContext('2d'), video, rotation, c.width, c.height);
  const url = c.toDataURL('image/jpeg', quality);
  return url.slice(url.indexOf(',') + 1);
}
