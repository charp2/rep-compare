/**
 * Barbell load reading with Google Gemini (opt-in: the user pastes their own API key).
 * Only a couple of still JPEG frames per clip are sent; the video itself never leaves the device.
 */

import { orientedSize, drawVideoOriented } from './engine.js?v=11';

export const LB_PER_KG = 2.20462262;
const KEY_STORAGE = 'rc_gemini_key';
const ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models';
// Newest first; on "model not found"/quota/overload we fall through to the next one.
const MODELS = ['gemini-flash-latest', 'gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-3.5-flash-lite', 'gemini-2.5-flash'];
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

const PROMPT = `You are an expert powerlifting spotter and meet loader. These are still frames from ONE video of ONE barbell lift (squat, bench press or deadlift). Work out the total weight on the bar.

How to read the plates:
- Read the plates on whichever sleeve is most clearly visible (often the near one, but it may be cropped out of frame; then use the far one). Assume the bar is loaded symmetrically, so report plates for ONE side only.
- Count plates by looking at the edges stacked on the sleeve; use every frame provided to cross-check the count.
- Decide the unit system first:
  * Pound gyms: 45, 35, 25, 10, 5, 2.5 lb plates (iron or bumper). A standard "45" is the full-size 450 mm plate; 35/25 are smaller iron discs, or full-size but thinner bumpers. Bar = 45 lb.
  * Kilogram / IPF / IWF calibrated plates are colour coded: red 25 kg, blue 20 kg, yellow 15 kg, green 10 kg, white 5 kg; small change plates red 2.5 kg, blue 2 kg, yellow 1.5 kg, green 1.25 kg, white 1 kg, chrome 0.5 kg / 0.25 kg. Bar = 20 kg (15 kg for a women's bar).
  * Kilogram bumper plates in a regular gym may also be colour coded the same way, or black with printed numbers.
  * Coloured plates do NOT automatically mean kg: some lb bumper sets are coloured (e.g. 45 lb blue, 35 lb yellow, 25 lb green, 10 lb white/black). Prefer printed numbers when legible; otherwise use the gym context, plate diameter and thickness.
- Competition collars weigh 2.5 kg each (5 kg per pair). Spring clips and plastic lock-jaw collars count as 0.
- If the bar is clearly a trap/hex bar or safety squat bar, use a typical bar weight for it (trap bar ≈ 45–60 lb / 20–25 kg; SSB ≈ 65 lb / 30 kg) and say so.
- Give your single best estimate even if unsure, and lower the confidence accordingly. Only report no plates if there truly is no loaded barbell visible.

Orientation check: the frames should show the scene upright (floor at the bottom, gravity pointing down; for a bench press the bench and lifter are horizontal with the floor at the bottom). If the whole picture is turned sideways or upside down, set rotationToUpright to the clockwise rotation in degrees (90, 180 or 270) that would make it upright; otherwise "0".

Return JSON only.`;

const SCHEMA = {
  type: 'OBJECT',
  properties: {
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
    confidence: { type: 'NUMBER', description: '0 to 1' },
    summary: { type: 'STRING', description: 'Short loading description, e.g. "4×45 per side + bar"' },
    rotationToUpright: { type: 'STRING', enum: ['0', '90', '180', '270'], description: 'Clockwise degrees needed to make the frames upright (floor at the bottom)' },
  },
  required: ['unit', 'barWeight', 'platesPerSide', 'collarsTotal', 'totalLoad', 'confidence', 'summary', 'rotationToUpright'],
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

class GeminiError extends Error {
  constructor(message, { status = 0, retryNextModel = false, fatal = false } = {}) {
    super(message);
    this.status = status;
    this.retryNextModel = retryNextModel;
    this.fatal = fatal;
  }
}

async function callModel(model, key, jpegBase64List) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const parts = [{ text: PROMPT }, ...jpegBase64List.map((data) => ({ inline_data: { mime_type: 'image/jpeg', data } }))];
    const res = await fetch(`${ENDPOINT}/${encodeURIComponent(model)}:generateContent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: JSON.stringify({
        contents: [{ role: 'user', parts }],
        generationConfig: { responseMimeType: 'application/json', responseSchema: SCHEMA },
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
    const parsed = interpretLoadReading(extractJSON(text));
    if (!parsed) throw new GeminiError('Couldn\u2019t see the plates clearly.', { retryNextModel: false });
    return { ...parsed, model };
  } catch (err) {
    if (err?.name === 'AbortError') throw new GeminiError('Gemini took too long to answer.', { retryNextModel: true });
    if (err instanceof GeminiError) throw err;
    throw new GeminiError('Couldn\u2019t reach Gemini (offline?).', { retryNextModel: false });
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Read the load from 1–3 base64 JPEG frames. Resolves to
 * { unit, total, kg, confidence, summary, model } or throws an Error with a user-facing message.
 */
export async function readLoadWithGemini(jpegBase64List, key = getApiKey()) {
  if (!key) throw new GeminiError('No Gemini key.', { fatal: true });
  if (!jpegBase64List?.length) throw new GeminiError('No frames to read.');
  let lastErr = null;
  for (const model of MODELS) {
    try {
      return await callModel(model, key, jpegBase64List);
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
