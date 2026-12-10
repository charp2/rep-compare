/**
 * Cloud Multimodal Vision & High-Magnification Barbell Metrology with Google Gemini
 * (opt-in: the user pastes their own free API key; raw video files never leave the device).
 *
 * One unified high-reasoning Gemini request per clip analyzes TWO purpose-built JPEG sheets:
 *   1. A 20-tile timestamped upright storyboard contact sheet (#01 0.00s … #20 T.TTs) for semantic
 *      rep boundary localization (distinguishing setup, slack pull, unrack & walkout from true rep
 *      start, turnaround, and standing lockout before backward lean-back) + upright orientation check.
 *   2. A 1600×1200 4-Panel Native-Sensor `1:1` Plate Metrology Sheet captured at stationary (`v ≈ 0`)
 *      frames:
 *        - Panel 1: Full upright barbell + lifter overview (bar whip, sleeve fill, coordinate ticks)
 *        - Panel 2: Native-resolution `1:1` Left Sleeve & Plate Stack zoom crop
 *        - Panel 3: Native-resolution `1:1` Right Sleeve & Plate Stack zoom crop
 *        - Panel 4: Unsharp-mask & local-contrast Seam-Enhanced zoom revealing flush inter-plate grooves
 */

import { orientedSize, drawVideoOriented, seekVideoOnce, interpolatePoint } from './engine.js?v=17';

export const LB_PER_KG = 2.20462262;
const KEY_STORAGE = 'rc_gemini_key';
const ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models';
// Prioritize spatial-reasoning & Pro/Thinking multimodal models; gracefully fall back on quota/404.
const MODELS = [
  'gemini-3.8-flash',
  'gemini-pro-latest',
  'gemini-3.1-pro-preview',
  'gemini-2.5-pro',
  'gemini-flash-latest',
  'gemini-2.5-flash',
];
const TIMEOUT_MS = 35000;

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

const PLATE_RULES = `SOTA BARBELL PLATE METROLOGY — HOW TO COUNT EXACT WEIGHT WITHOUT MERGING FLUSH PLATES:
Examine Image 2's 4-panel native-resolution metrology sheet (Panel 1 = Full Barbell Overview, Panel 2 = Left Sleeve 1:1 Zoom, Panel 3 = Right Sleeve 1:1 Zoom, Panel 4 = High-Contrast Seam & Groove Enhanced Zoom).
Read the plates on the LIFTED barbell only (NEVER background storage racks/plate trees on the floor). Assume symmetric loading, so report \`platesPerSide\` for ONE side only, but cross-check BOTH Panel 2 (Left Sleeve) and Panel 3 (Right Sleeve)!

STEP 1 — IDENTIFY UNIT SYSTEM & PLATE CONSTRUCTION:
- Metric / IPF / IWF / commercial kg gyms:
  * Standard Olympic colour code: RED = 25 kg, BLUE = 20 kg, YELLOW = 15 kg, GREEN = 10 kg, WHITE = 5 kg. Small change plates: Red 2.5 kg, Blue 2 kg, Yellow 1.5 kg, Green 1.25 kg, White 1 kg. Men's bar = 20 kg (women's bar = 15 kg).
  * CRITICAL BLACK BUMPER RULE IN KG GYMS: When red 25 kg / green 10 kg / blue 20 kg / yellow 15 kg plates are on the bar or background racks (confirming a metric kg gym), black full-diameter training bumpers are usually 20 kg or 10 kg. Distinguish them by AXIAL THICKNESS against one red 25 kg plate or the 50 mm chrome sleeve diameter:
    - A thick black bumper (~43–48 mm wide, ~85–100% as thick as one red 25 kg bumper, ≈ 1× the 50 mm sleeve diameter) is 20 kg (or 2×10 kg if split by a clear middle seam — either way 20 kg!).
    - Only count an outer black bumper as a single 10 kg if it is visibly thin (~26–32 mm, ~55–62% of one red 25 kg bumper's thickness) or clearly reads "10".
- Pound (lb) gyms:
  * 45, 35, 25, 10, 5, 2.5 lb iron or bumper plates (standard 45 lb = 450 mm full diameter; some lb bumper sets are coloured: blue 45 lb, yellow 35 lb, green 25 lb, black/white 10 lb — always check printed digits "45"/"25"/"20"/"10" when legible). Bar = 45 lb.
- Collars: competition spin-lock collars = 5 kg total (2.5 kg each); spring clips / plastic lock-jaw collars = 0.

STEP 2 — USE THE 415 mm OLYMPIC SLEEVE & 50 mm SLEEVE DIAMETER AS PHYSICAL RULERS (ANTI-MERGING RULE!):
- WARNING: Multiple identical-coloured plates (e.g. 2, 3, or 4 RED 25 kg plates, or multiple BLACK 45 lb / 20 kg plates) stacked FLUSH together look like ONE wide cylinder from afar! NEVER count a wide red or black stack as 1 plate without checking sleeve geometry and seam grooves:
  1. Standard Olympic loadable sleeve length = 415 mm, chrome sleeve diameter = 50 mm.
  2. Competition / urethane / rubber bumper thicknesses (450 mm diameter):
     * Red 25 kg bumper ≈ 48–54 mm (~1.0× the 50 mm sleeve diameter, ~12% of the 415 mm sleeve per plate -> 1×25 = 12%, 2×25 = 24%, 3×25 = 36%, 4×25 = 48% of sleeve!).
     * Blue or Black 20 kg bumper ≈ 43–48 mm (~0.9× sleeve diameter, ~11% of sleeve).
     * Yellow 15 kg bumper ≈ 36–40 mm (~9% of sleeve).
     * Green 10 kg bumper ≈ 27–33 mm (~0.58× sleeve diameter, ~7% of sleeve — noticeably THINNER than a 25 kg or 20 kg plate!).
  3. Thin calibrated steel powerlifting discs (Eleiko/Rogue): Red 25 kg ≈ 25 mm (~6% of sleeve), Blue 20 kg ≈ 22 mm.
  4. Count EVERY dark hairline bevel seam/chamfer groove in Panel 2, Panel 3, and Panel 4 (Seam-Enhanced Zoom) from the inner sleeve flange outward (#1 innermost -> #N outermost), AND verify that \`count × single_plate_thickness\` matches the observed fraction of the 415 mm sleeve covered!
     * Example A: A wide red bumper section covering ~35% of the sleeve (~3× the 50 mm sleeve diameter) followed by 1 thick black 20 kg bumper (~1× sleeve diameter, total ~46% of sleeve filled, visible bar bend) = 3×25 kg + 1×20 kg per side + 20 kg bar = 210 kg (NEVER 1×25 + 1×10 = 90 kg!).
     * Example B: The same wide 3-plate red section (~3.5–4× wider than the thin outer green plate) followed by 1 thin green 10 kg plate = 3×25 kg + 1×10 kg per side + 20 kg bar = 190 kg (NEVER 2×25 + 1×10 = 140 kg!).
  5. Cross-check barbell whip/bend in Panel 1: noticeable bar flex on a deadlift/squat indicates heavy loading (typically >= 170 kg / 375 lb; a 90 kg bar stays rigid).
  6. Calibrate \`confidence\` honestly: set >= 0.80 ONLY when seam grooves, single-plate thickness ratio, and 415 mm sleeve fill % all agree; set 0.40–0.65 if blur/occlusion leaves ±1 plate uncertainty.`;

const ORIENTATION_RULES = `Orientation check:
- The images should already be upright (floor at the bottom, gravity pointing down; for bench press the bench and lifter are horizontal with the floor at the bottom). If the whole scene is still sideways or upside down, set rotationToUpright to the clockwise degrees ("90", "180" or "270") needed to make the floor sit at the bottom; otherwise "0".`;

const PROMPT = `You are an expert IPF/IWF head spotter and precision photogrammetry analyst. Inspect the barbell plates using sleeve-length geometry, single-plate thickness ratios, and zoomed seam grooves to determine the exact total weight on the bar.

${PLATE_RULES}

${ORIENTATION_RULES}

Complete the geometric sleeve & slice audit fields FIRST, then output the exact plate counts and totalLoad as JSON.`;

function buildVisionPrompt(clipDuration, tileCount, hiResTime) {
  return `You are a precision biomechanics analyst, powerlifting head referee, and photogrammetry load reader.
Image 1 is a chronological ${tileCount}-tile storyboard spanning a ${clipDuration.toFixed(2)}s lifting video clip. Each tile has its index and exact timestamp in seconds printed in the top-left badge (e.g. "#08 1.68s") plus faint horizontal height guide lines at 25%, 50%, and 75%.
Image 2 is a 4-panel native-resolution plate metrology sheet from stationary moments of the same clip (Panel 1 top-left = full upright scene at t = ${hiResTime.toFixed(2)}s; Panel 2 top-right = Left Sleeve 1:1 native zoom; Panel 3 bottom-left = Right Sleeve 1:1 native zoom; Panel 4 bottom-right = Seam & Bevel-Groove Enhanced 1:1 zoom).

TASK 1 — IDENTIFY THE LIFT & EXACT REP TIMESTAMPS FROM IMAGE 1 (interpolate between adjacent storyboard tiles to ~0.05s precision):
- Set liftType and motionPattern:
  * "concentricFirst" = lift starts from rest at the bottom and drives UP first (deadlift, conventional or sumo, barbell row, clean/snatch, pin press/squat from bottom pins).
  * "eccentricFirst" = lift starts supported at the top, lowers DOWN first, then drives UP to lockout (squat, bench press, overhead press).
- Report ONLY genuine lift repetitions in \`reps\` (chronological). STRICTLY EXCLUDE setup and post-rep motion:
  * For DEADLIFT / concentricFirst (both conventional and wide-stance sumo):
    - Walking up to the bar, hinging/bending down to grip, rolling the bar toward the shins, pumping the hips up and down, and pulling slack/bending the bar while the outer plates STILL TOUCH THE FLOOR are ALL SETUP — NOT part of the rep!
    - \`concentricOnset\` (and \`repStart\`, which MUST equal \`concentricOnset\`) is the EXACT timestamp when ALL plates break contact with the floor and begin continuous upward travel. Compare the gap/shadow under the plates and plate height against the horizontal guide lines across adjacent tiles, and interpolate between the last tile on the floor and the first tile off the floor.
    - \`lockout\` is the EXACT timestamp when the knees and hips first reach full upright standing extension and main upward bar travel finishes — STRICTLY BEFORE any exaggerated backward torso/shoulder lean, lumbar hyperextension, shoulder shrug, standing top hold/tremor, breath, or lowering/dropping of the bar. Do NOT include backward lean-back after upright extension or the deadlift descent.
  * For SQUAT / BENCH / PRESS / eccentricFirst:
    - Unracking from J-hooks, walking backward out of the squat rack, bringing the bench bar out over the chest, and standing/holding to brace are ALL SETUP — NOT part of the rep!
    - \`repStart\` is the EXACT timestamp when — AFTER finishing unrack, walkout, and top bracing — the bar begins continuous downward eccentric descent.
    - \`concentricOnset\` is the EXACT timestamp when the bar finishes the bottom turnaround (or finishes a chest/bottom pause) and begins driving upward.
    - \`lockout\` is the EXACT timestamp when upward bar drive stops at full extension — BEFORE holding at the top, walking forward, or re-racking into hooks.

TASK 2 — LOCATE THE OUTER PLATE IN PANEL 1 (TOP-LEFT FULL OVERVIEW OF IMAGE 2, t = ${hiResTime.toFixed(2)}s):
- Set \`plateCenterX\` and \`plateCenterY\` (0 to 1 relative to the full-scene video frame inside Panel 1 bounded by the 25%/50%/75% grid lines, x from left frame edge, y from top frame edge) to the centre/hub of the clearest outer plate mounted on the LIFTED barbell (never background plates on floor racks). Set -1 if no plate is visible.
- Set \`plateDiameterNormY\` (0 to 1) to that outer 450 mm plate's vertical top-to-bottom diameter divided by the video frame's vertical height inside Panel 1 (if a smaller 10 kg change plate sits outside a 450 mm plate, measure the 450 mm plate's full vertical diameter; set -1 if not visible).

TASK 3 — ORIENTATION & EXACT BARBELL WEIGHT METROLOGY (USE PANELS 1, 2, 3, AND 4 OF IMAGE 2):
${ORIENTATION_RULES}

${PLATE_RULES}

Fill out \`plateStyle\`, \`sleeveFillPct\`, and \`sliceAuditInnerToOuter\` FIRST so your plate count matches physical sleeve & seam geometry, then return JSON only.`;
}

// Geometric audit fields come FIRST in property order so autoregressive decoding performs sleeve-fill
// & seam metrology BEFORE committing to plate counts!
const LOAD_PROPERTIES = {
  plateStyle: {
    type: 'STRING',
    enum: ['competition_urethane_bumper', 'calibrated_thin_metal', 'thick_rubber_bumper', 'cast_iron', 'mixed'],
    description: 'Physical construction of the loaded barbell plates inspected in the 1:1 sleeve zoom panels',
  },
  sleeveFillPct: {
    type: 'NUMBER',
    description: 'Estimated percentage (0 to 100) of the 415 mm loadable Olympic sleeve covered by the plate stack on one side',
  },
  sliceAuditInnerToOuter: {
    type: 'STRING',
    description: 'Step-by-step audit of every individual plate slice from inner collar flange (#1) to outer clip (#N), checking bevel seams & thickness vs 50 mm sleeve diameter across Left & Right zoom panels',
  },
  unit: { type: 'STRING', enum: ['lb', 'kg'] },
  barWeight: { type: 'NUMBER', description: 'Bar weight in the chosen unit (20 kg standard men\'s bar, 45 lb in pound gyms)' },
  platesPerSide: {
    type: 'ARRAY',
    description: 'Plates on ONE side only, innermost/heaviest first',
    items: {
      type: 'OBJECT',
      properties: { weight: { type: 'NUMBER' }, count: { type: 'INTEGER' } },
      required: ['weight', 'count'],
    },
  },
  collarsTotal: { type: 'NUMBER', description: 'Total collar weight for both sides (5 kg for competition collars, 0 for spring/plastic clips)' },
  totalLoad: { type: 'NUMBER', description: 'barWeight + 2 × sum(platesPerSide) + collarsTotal' },
  confidence: { type: 'NUMBER', description: '0 to 1 honest confidence in exact plate count after seam & sleeve-fill verification' },
  summary: { type: 'STRING', description: 'Short loading description, e.g. "3×25 + 1×20 per side + 20 bar"' },
  rotationToUpright: { type: 'STRING', enum: ['0', '90', '180', '270'], description: 'Clockwise degrees needed to make the frames upright (floor at the bottom)' },
};

const SCHEMA = {
  type: 'OBJECT',
  properties: LOAD_PROPERTIES,
  required: [
    'plateStyle', 'sleeveFillPct', 'sliceAuditInnerToOuter',
    'unit', 'barWeight', 'platesPerSide', 'collarsTotal', 'totalLoad', 'confidence', 'summary', 'rotationToUpright',
  ],
};

const VISION_SCHEMA = {
  type: 'OBJECT',
  properties: {
    liftType: { type: 'STRING', enum: ['deadlift', 'squat', 'bench_press', 'overhead_press', 'row', 'olympic_pull', 'other'] },
    motionPattern: { type: 'STRING', enum: ['concentricFirst', 'eccentricFirst'] },
    repConfidence: { type: 'NUMBER', description: '0 to 1 confidence in rep timestamps' },
    plateCenterX: { type: 'NUMBER', description: '0..1 x of outer plate hub on lifted bar in Panel 1 overview, or -1' },
    plateCenterY: { type: 'NUMBER', description: '0..1 y of outer plate hub on lifted bar in Panel 1 overview, or -1' },
    plateDiameterNormY: { type: 'NUMBER', description: '0..1 vertical 450 mm plate diameter / Panel 1 height, or -1' },
    reps: {
      type: 'ARRAY',
      description: 'Every genuine lift rep in chronological order (excluding setup, walkout, slack pull, and post-lockout lean-back/drop/rack)',
      items: {
        type: 'OBJECT',
        properties: {
          repStart: { type: 'NUMBER', description: 'Seconds: plate lift-off for deadlift; start of descent after walkout/settle for squat/bench' },
          concentricOnset: { type: 'NUMBER', description: 'Seconds: plate lift-off for deadlift; bottom turnaround / end of pause for squat/bench' },
          lockout: { type: 'NUMBER', description: 'Seconds: exact moment upward bar motion stops at upright hip/knee/elbow extension' },
        },
        required: ['repStart', 'concentricOnset', 'lockout'],
      },
    },
    ...LOAD_PROPERTIES,
  },
  required: [
    'liftType', 'motionPattern', 'repConfidence', 'plateCenterX', 'plateCenterY', 'reps',
    'plateStyle', 'sleeveFillPct', 'sliceAuditInnerToOuter',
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
  return {
    unit,
    total,
    kg: toKg(total, unit),
    confidence,
    summary,
    rotationToUpright,
    plateStyle: typeof r.plateStyle === 'string' ? r.plateStyle : null,
    sleeveFillPct: Number.isFinite(Number(r.sleeveFillPct)) ? Number(r.sleeveFillPct) : null,
    sliceAudit: typeof r.sliceAuditInnerToOuter === 'string' ? r.sliceAuditInnerToOuter.slice(0, 240) : null,
  };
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
 * Captures two stationary (`v ≈ 0`) upright native-sensor-resolution frames (up to 1920 px long side)
 * directly from the live `<video>` before decoder release:
 *   - `topCanvas` at `lockout` (plates elevated clear of floor plate racks, zero motion blur)
 *   - `restCanvas` right before `concentricOnset`/`repStart` (motionless resting bar, zero motion blur)
 */
export async function captureNativePlateStills(video, rotation, analysis) {
  if (typeof document === 'undefined' || !video || !analysis?.markers) return null;
  const m = analysis.markers;
  const dur = Math.max(0.2, video.duration || 1);
  const tTop = Math.max(0.03, Math.min(dur - 0.03, m.lockout));
  const tRest = analysis.motionPattern === 'concentricFirst'
    ? Math.max(0.02, Math.min(tTop - 0.10, m.concentricOnset - 0.10))
    : Math.max(0.02, Math.min(dur - 0.03, m.repStart - 0.06));

  const grabUpright = async (t) => {
    await seekVideoOnce(video, t);
    const [vw, vh] = orientedSize(video.videoWidth || 1080, video.videoHeight || 1920, rotation);
    const s = Math.min(1, 1920 / Math.max(1, vw, vh));
    const c = document.createElement('canvas');
    c.width = Math.max(64, Math.round(vw * s));
    c.height = Math.max(64, Math.round(vh * s));
    const cctx = c.getContext('2d');
    cctx.imageSmoothingQuality = 'high';
    drawVideoOriented(cctx, video, rotation, c.width, c.height);
    return { canvas: c, time: t };
  };

  try {
    const top = await grabUpright(tTop);
    const rest = Math.abs(tRest - tTop) >= 0.20 ? await grabUpright(tRest) : top;
    return { top, rest };
  } catch {
    return null;
  }
}

/**
 * Locates high-gradient Left & Right LIFTED barbell sleeve crop boxes on an upright native-resolution
 * canvas. When `secondaryUpright` (from the opposite end of the rep) is available, gates edge+color
 * energy by temporal frame difference `|primary - secondary|` so static storage plates on rack pegs
 * or gym floors score ~0 and can NEVER pull the 1:1 zoom away from the lifted barbell!
 */
function locateBarbellSleeveBoxes(uprightCanvas, secondaryUpright = null, hint = {}) {
  const W = uprightCanvas.width;
  const H = uprightCanvas.height;
  const roi = hint.roi || { x0: 0.02, y0: 0.12, x1: 0.98, y1: 0.88 };
  const barNormY = Number.isFinite(hint.barNormY) ? hint.barNormY : 0.54; // bottom-up 0..1

  const pw = 240;
  const ph = Math.max(120, Math.round((H / Math.max(1, W)) * pw));
  const proxy = document.createElement('canvas');
  proxy.width = pw;
  proxy.height = ph;
  const pctx = proxy.getContext('2d', { willReadFrequently: true });
  pctx.drawImage(uprightCanvas, 0, 0, pw, ph);
  const data = pctx.getImageData(0, 0, pw, ph).data;

  let secData = null;
  if (secondaryUpright && secondaryUpright !== uprightCanvas && secondaryUpright.width > 16) {
    const sCanvas = document.createElement('canvas');
    sCanvas.width = pw;
    sCanvas.height = ph;
    const sctx = sCanvas.getContext('2d', { willReadFrequently: true });
    sctx.drawImage(secondaryUpright, 0, 0, pw, ph);
    secData = sctx.getImageData(0, 0, pw, ph).data;
  }

  // Search within ROI vertical bounds (clamped away from floor bottom where plate trees sit)
  const roiY0 = Math.max(2, Math.round(Math.max(0.04, (roi.y0 ?? 0.10) - 0.06) * ph));
  const roiY1 = Math.min(ph - 3, Math.round(Math.min(0.86, (roi.y1 ?? 0.82) + 0.04) * ph));
  const yPrior = Math.max(roiY0 + 6, Math.min(roiY1 - 6, (1 - barNormY) * ph));
  const ySpan = Math.max(18, roiY1 - roiY0);

  const xMinL = Math.max(2, Math.round(Math.max(0, (roi.x0 ?? 0.02) - 0.05) * pw));
  const xMaxL = Math.max(xMinL + 6, Math.round(0.41 * pw));
  const xMinR = Math.min(pw - 8, Math.round(0.59 * pw));
  const xMaxR = Math.min(pw - 3, Math.round(Math.min(1, (roi.x1 ?? 0.98) + 0.05) * pw));

  const energy = new Float32Array(pw * ph);
  for (let y = roiY0; y <= roiY1; y++) {
    for (let x = 1; x < pw - 2; x++) {
      const idx = (y * pw + x) * 4;
      const r = data[idx], g = data[idx + 1], b = data[idx + 2];
      const idxR = idx + 4;
      const idxD = idx + pw * 4;
      const grad = Math.abs(r - data[idxR]) + Math.abs(g - data[idxR + 1]) + Math.abs(b - data[idxR + 2])
        + Math.abs(r - data[idxD]) + Math.abs(g - data[idxD + 1]) + Math.abs(b - data[idxD + 2]);
      const sat = Math.max(r, g, b) - Math.min(r, g, b);
      let motionWeight = 1.0;
      if (secData) {
        const diff = (Math.abs(r - secData[idx]) + Math.abs(g - secData[idx + 1]) + Math.abs(b - secData[idx + 2])) / 3;
        // Static rack pegs & floor weight trees have diff ≈ 0 -> suppressed by 92%!
        motionWeight = diff >= 16 ? (0.35 + Math.min(1.65, diff / 32)) : 0.08;
      }
      energy[y * pw + x] = (grad + 0.70 * sat) * motionWeight;
    }
  }

  const findPeakInBand = (xa, xb) => {
    let bestScore = -1;
    let bestX = 0.5 * (xa + xb);
    let bestY = yPrior;
    const winX = Math.max(5, Math.round(pw * 0.075));
    const winY = Math.max(6, Math.round(ph * 0.065));

    for (let cy = roiY0 + 3; cy <= roiY1 - 3; cy += 3) {
      for (let cx = xa; cx <= xb; cx += 3) {
        let sum = 0;
        for (let yy = Math.max(1, cy - winY); yy <= Math.min(ph - 2, cy + winY); yy += 2) {
          const row = yy * pw;
          for (let xx = Math.max(1, cx - winX); xx <= Math.min(pw - 2, cx + winX); xx += 2) {
            sum += energy[row + xx];
          }
        }
        const dyNorm = (cy - yPrior) / ySpan;
        const weighted = sum * (1 - 0.18 * dyNorm * dyNorm);
        if (weighted > bestScore) {
          bestScore = weighted;
          bestX = cx;
          bestY = cy;
        }
      }
    }
    return { cx: (bestX / pw) * W, cy: (bestY / ph) * H, score: bestScore };
  };

  const peakL = findPeakInBand(xMinL, xMaxL);
  const peakR = findPeakInBand(xMinR, xMaxR);

  // Enforce rough collinear barbell height sanity: left & right sleeves of one barbell cannot differ
  // vertically by more than ~20% of frame height; if one side had weak energy and drifted, align its Y!
  if (Math.abs(peakL.cy - peakR.cy) > 0.20 * H) {
    if (peakL.score > peakR.score * 1.35) peakR.cy = peakL.cy;
    else if (peakR.score > peakL.score * 1.35) peakL.cy = peakR.cy;
  }

  // Crop size covers the entire 415 mm loaded sleeve + full 450 mm plate height at 4:3 aspect!
  const cropW = Math.max(120, Math.min(W * 0.48, Math.round(Math.max(W * 0.38, H * 0.24))));
  const cropH = Math.round(cropW * 0.75);
  const makeBox = (pk, outwardSign) => {
    const cxOut = pk.cx + outwardSign * cropW * 0.06;
    const x = Math.max(0, Math.min(W - cropW, Math.round(cxOut - cropW * 0.5)));
    const y = Math.max(0, Math.min(H - cropH, Math.round(pk.cy - cropH * 0.5)));
    return { x, y, w: Math.min(W, cropW), h: Math.min(H, cropH), score: pk.score };
  };

  return {
    left: makeBox(peakL, -1),
    right: makeBox(peakR, +1),
  };
}

/**
 * Applies high-frequency unsharp masking + local contrast boost to reveal hairline bevel grooves
 * between flush identical-coloured plates (e.g. 3×25 kg red or 4×45 lb black plates).
 */
function drawSeamEnhancedPanel(destCtx, srcCanvas, box, dx, dy, dw, dh) {
  const tmp = document.createElement('canvas');
  tmp.width = dw;
  tmp.height = dh;
  const tctx = tmp.getContext('2d', { willReadFrequently: true });
  tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(srcCanvas, box.x, box.y, box.w, box.h, 0, 0, dw, dh);

  const imgData = tctx.getImageData(0, 0, dw, dh);
  const src = new Uint8ClampedArray(imgData.data);
  const out = imgData.data;

  let histMin = 255, histMax = 0;
  for (let i = 0; i < src.length; i += 16) {
    const lum = (src[i] * 77 + src[i + 1] * 150 + src[i + 2] * 29) >> 8;
    if (lum < histMin) histMin = lum;
    if (lum > histMax) histMax = lum;
  }
  const span = Math.max(60, histMax - histMin);
  const gain = Math.min(1.45, 235 / span);

  for (let y = 1; y < dh - 1; y++) {
    for (let x = 1; x < dw - 1; x++) {
      const i = (y * dw + x) * 4;
      for (let c = 0; c < 3; c++) {
        const center = src[i + c];
        const blur = (
          src[i - 4 + c] + src[i + 4 + c]
          + src[i - dw * 4 + c] + src[i + dw * 4 + c]
          + src[i - dw * 4 - 4 + c] + src[i - dw * 4 + 4 + c]
          + src[i + dw * 4 - 4 + c] + src[i + dw * 4 + 4 + c]
        ) * 0.125;
        const stretched = (center - histMin * 0.55) * gain;
        const sharpened = stretched + 2.15 * (center - blur);
        out[i + c] = Math.max(0, Math.min(255, Math.round(sharpened)));
      }
    }
  }
  destCtx.putImageData(imgData, dx, dy);
}

function drawPanelBadge(ctx, x, y, label) {
  ctx.save();
  ctx.font = '700 14px ui-monospace, "JetBrains Mono", Menlo, monospace';
  const tw = Math.ceil(ctx.measureText(label).width);
  ctx.fillStyle = 'rgba(7, 9, 13, 0.86)';
  ctx.fillRect(x + 6, y + 6, tw + 16, 24);
  ctx.fillStyle = '#38BDF8';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, x + 14, y + 18);
  ctx.restore();
}

/**
 * Builds the 1600×1200 4-Panel Native-Sensor `1:1` Plate Metrology Sheet (Image 2).
 */
export function buildPlateMetrologyCanvas(primaryUpright, secondaryUpright = null, hint = {}) {
  const PW = 800;
  const PH = 600;
  const GAP = 4;
  const sheet = document.createElement('canvas');
  sheet.width = PW * 2 + GAP;
  sheet.height = PH * 2 + GAP;
  const ctx = sheet.getContext('2d');
  ctx.fillStyle = '#0B0D11';
  ctx.fillRect(0, 0, sheet.width, sheet.height);
  ctx.imageSmoothingQuality = 'high';

  // Panel 1 (Top-Left): Aspect-fitted full upright scene (NEVER stretches 9:16 portrait videos, so
  // plate circles and 415 mm sleeve thickness ratios retain true 1:1 physical geometry!).
  const srcW = primaryUpright.width || 720;
  const srcH = primaryUpright.height || 1280;
  const fitScale = Math.min(PW / srcW, PH / srcH);
  const fitW = Math.round(srcW * fitScale);
  const fitH = Math.round(srcH * fitScale);
  const fitX = Math.round((PW - fitW) * 0.5);
  const fitY = Math.round((PH - fitH) * 0.5);
  ctx.drawImage(primaryUpright, 0, 0, srcW, srcH, fitX, fitY, fitW, fitH);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.lineWidth = 1;
  for (const f of [0.25, 0.5, 0.75]) {
    ctx.beginPath(); ctx.moveTo(fitX, Math.round(fitY + fitH * f) + 0.5); ctx.lineTo(fitX + fitW, Math.round(fitY + fitH * f) + 0.5); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(Math.round(fitX + fitW * f) + 0.5, fitY); ctx.lineTo(Math.round(fitX + fitW * f) + 0.5, fitY + fitH); ctx.stroke();
  }
  drawPanelBadge(ctx, 0, 0, 'PANEL 1: FULL SCENE (true 1:1 aspect, bar whip & sleeve fill)');

  // Locate Left & Right lifted barbell sleeves using temporal motion gating against static racks
  const boxes = locateBarbellSleeveBoxes(primaryUpright, secondaryUpright, hint);

  // Panel 2 (Top-Right): Native 1:1 Left Sleeve & Plate Stack Zoom
  ctx.drawImage(
    primaryUpright,
    boxes.left.x, boxes.left.y, boxes.left.w, boxes.left.h,
    PW + GAP, 0, PW, PH
  );
  drawPanelBadge(ctx, PW + GAP, 0, 'PANEL 2: LEFT SLEEVE 1:1 ZOOM (count seams inner→outer)');

  // Panel 3 (Bottom-Left): Native 1:1 Right Sleeve & Plate Stack Zoom
  ctx.drawImage(
    primaryUpright,
    boxes.right.x, boxes.right.y, boxes.right.w, boxes.right.h,
    0, PH + GAP, PW, PH
  );
  drawPanelBadge(ctx, 0, PH + GAP, 'PANEL 3: RIGHT SLEEVE 1:1 ZOOM (count seams inner→outer)');

  // Panel 4 (Bottom-Right): High-Contrast Seam & Bevel-Groove Enhanced Zoom on the clearer sleeve
  const clearerBox = boxes.right.score >= boxes.left.score * 0.92 ? boxes.right : boxes.left;
  const clearerSide = clearerBox === boxes.right ? 'RIGHT' : 'LEFT';
  let enhSrc = primaryUpright;
  let enhBox = clearerBox;
  if (secondaryUpright && secondaryUpright !== primaryUpright) {
    const secBoxes = locateBarbellSleeveBoxes(secondaryUpright, primaryUpright, hint.restHint || hint);
    const cand = clearerSide === 'RIGHT' ? secBoxes.right : secBoxes.left;
    if (cand.score > clearerBox.score * 1.08) {
      enhSrc = secondaryUpright;
      enhBox = cand;
    }
  }
  drawSeamEnhancedPanel(ctx, enhSrc, enhBox, PW + GAP, PH + GAP, PW, PH);
  drawPanelBadge(ctx, PW + GAP, PH + GAP, `PANEL 4: ${clearerSide} SLEEVE SEAM-ENHANCED ZOOM (flush plate grooves)`);

  return sheet;
}

/**
 * Renders the 2-image Cloud Vision payload from `analysis.visionRaw` (plus optional native stationary stills):
 *   [0] 20-tile timestamped upright storyboard contact sheet (#01 0.00s … #20 T.TTs)
 *   [1] 1600×1200 4-Panel Native-Sensor `1:1` Plate Metrology Sheet
 */
export function buildVisionPayload(visionRaw, rotation = 0, { nativeStills = null, analysis = null } = {}) {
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

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.17)';
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const gy = Math.round(y + th * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + tw, gy);
      ctx.stroke();
    }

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

  // Build upright primary & secondary high-resolution canvases for the 4-panel Plate Metrology Sheet
  let primaryUpright = nativeStills?.top?.canvas || null;
  let secondaryUpright = nativeStills?.rest?.canvas || null;
  let hiResTime = nativeStills?.top?.time ?? (visionRaw.hiResTime || 0);

  if (!primaryUpright) {
    const hiSrc = visionRaw.hiResCanvas || tiles[Math.floor(tiles.length / 2)].canvas;
    const [hw, hh] = orientedSize(hiSrc.width || 576, hiSrc.height || 1024, rotation);
    const hs = Math.min(1, 1280 / Math.max(hw, hh));
    primaryUpright = document.createElement('canvas');
    primaryUpright.width = Math.max(64, Math.round(hw * hs));
    primaryUpright.height = Math.max(64, Math.round(hh * hs));
    drawVideoOriented(primaryUpright.getContext('2d'), hiSrc, rotation, primaryUpright.width, primaryUpright.height);
  }

  const repRoi = analysis?.detectedReps?.[analysis.selectedRepIndex ?? 0]?.roi || null;
  const barTopY = analysis?.points?.length ? interpolatePoint(analysis.points, hiResTime)?.smoothY : null;
  const restTime = nativeStills?.rest?.time ?? analysis?.markers?.concentricOnset ?? 0;
  const barRestY = analysis?.points?.length ? interpolatePoint(analysis.points, restTime)?.smoothY : null;

  const metrologySheet = buildPlateMetrologyCanvas(primaryUpright, secondaryUpright, {
    roi: repRoi,
    barNormY: barTopY,
    restHint: { roi: repRoi, barNormY: barRestY },
  });
  const hiUrl = metrologySheet.toDataURL('image/jpeg', 0.91);
  const plateJpeg = hiUrl.slice(hiUrl.indexOf(',') + 1);

  return {
    images: [storyboardJpeg, plateJpeg],
    tileCount: tiles.length,
    hiResTime,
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

function thinkingConfigForModel(model) {
  const m = String(model || '').toLowerCase();
  if (m.startsWith('gemini-3')) return { thinkingLevel: 'HIGH' };
  if (m.startsWith('gemini-2.5')) return { thinkingBudget: 2048 };
  return null;
}

async function requestGeminiJSON(model, key, prompt, schema, jpegBase64List, allowThinking = true) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const parts = [{ text: prompt }, ...jpegBase64List.map((data) => ({ inline_data: { mime_type: 'image/jpeg', data } }))];
    const generationConfig = {
      responseMimeType: 'application/json',
      responseSchema: schema,
      temperature: 0.1,
    };
    const thinkCfg = allowThinking ? thinkingConfigForModel(model) : null;
    if (thinkCfg) generationConfig.thinkingConfig = thinkCfg;

    const res = await fetch(`${ENDPOINT}/${encodeURIComponent(model)}:generateContent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: JSON.stringify({
        contents: [{ role: 'user', parts }],
        generationConfig,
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
      // If a model endpoint doesn't accept thinkingConfig yet, retry immediately without thinkingConfig
      if (res.status === 400 && thinkCfg && (lower.includes('thinking') || lower.includes('unknown name'))) {
        clearTimeout(timer);
        return await requestGeminiJSON(model, key, prompt, schema, jpegBase64List, false);
      }
      const modelIssue = res.status === 404 || (res.status === 400 && lower.includes('model'));
      const transient = res.status === 429 || res.status >= 500;
      throw new GeminiError(msg || `Gemini error ${res.status}`, { status: res.status, retryNextModel: modelIssue || transient });
    }
    const json = await res.json();
    // Filter out internal thinking parts (`part.thought === true`) so only the JSON answer is parsed!
    const answerParts = (json?.candidates?.[0]?.content?.parts || []).filter((p) => !p?.thought);
    const text = answerParts.map((p) => p.text || '').join('');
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
 * Unified Cloud Vision analysis on [storyboardJpeg, 4PanelNativePlateMetrologyJpeg].
 * Resolves to { liftType, motionPattern, rotationToUpright, repConfidence, reps, plateTarget, plateDiameterNormY, load, model }.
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
 * Read the load from 1–3 base64 JPEG frames (fallback path).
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
export function grabJpegBase64(video, rotation = 0, maxSide = 1280, quality = 0.90) {
  const [vw, vh] = orientedSize(video.videoWidth || 720, video.videoHeight || 1280, rotation);
  const s = Math.min(1, maxSide / Math.max(vw, vh));
  const c = document.createElement('canvas');
  c.width = Math.max(16, Math.round(vw * s));
  c.height = Math.max(16, Math.round(vh * s));
  drawVideoOriented(c.getContext('2d'), video, rotation, c.width, c.height);
  const url = c.toDataURL('image/jpeg', quality);
  return url.slice(url.indexOf(',') + 1);
}
