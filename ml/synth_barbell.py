#!/usr/bin/env python3
"""
Parametric 3D Analytical Barbell, Plate-Stack & Gym Scene Renderer for Sim-to-Real Training.

Renders physically accurate 3D coaxial Olympic barbell assemblies (28 mm shaft, 76 mm inner collar
flange, 1..8 plates from 6 real-world plate families with chamfered bevel AO grooves, recessed face
cavities, Ivanko/commercial radial grip slots, face typography, spin-lock / lock-jaw collars, and a
415 mm × 50 mm brushed-chrome / black-oxide loadable sleeve) under perspective projection across:
  - outside-in views (cos(yaw) > 0: outer plate face + protruding outer 415 mm sleeve),
  - inside-out views (cos(yaw) < 0: inner plate face + inner 28 mm bar shaft & lifter grip),
  - steep side-on views (yaw -> 89 deg: edge-on ribbon profile showing bevel seams & sleeve fill).

Outputs exact sub-pixel labels for:
  1. Stage 1 (`YOLOv11n-pose`): lifted sleeve bounding box + 4 projective 3D keypoints
       K0 = inner collar flange center (z = 0 mm on sleeve axis)
       K1 = outer plate stack face center (z = L_stack mm on sleeve axis)
       K2 = outer Olympic sleeve tip center (z = 415 mm on sleeve axis)
       K3 = perpendicular 225 mm full-plate rim anchor at z = 0 mm
     (while distractor background plate racks/horns remain negative background!)
  2. Stage 2 (`SleeveMetrologyNet`): 384×192 similarity-rectified sleeve crops + exact inner->outer
     plate slot sequence `slots[0..7]`, unit (`kg` vs `lb`), plate style, `L_stack / 415 mm`, and
     per-pixel bevel-seam groove ground-truth heatmaps.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SLEEVE_LEN_MM = 415.0
SLEEVE_RAD_MM = 25.0
FLANGE_RAD_MM = 38.0
FLANGE_WIDTH_MM = 28.0
SHAFT_RAD_MM = 14.25
FULL_PLATE_RAD_MM = 225.0
MAX_SLOTS = 8

# Canonical 17-class plate slot vocabulary (index 0 = EMPTY)
SLOT_CLASSES = [
    "EMPTY",          # 0
    "KG_25_RED",      # 1
    "KG_20_BLUE",     # 2
    "KG_20_BLACK",    # 3
    "KG_15_YELLOW",   # 4
    "KG_10_GREEN",    # 5
    "KG_10_BLACK",    # 6
    "KG_5",           # 7
    "KG_2_5",         # 8
    "KG_1_25",        # 9
    "LB_45",          # 10
    "LB_35",          # 11
    "LB_25",          # 12
    "LB_15",          # 13
    "LB_10",          # 14
    "LB_5",           # 15
    "LB_2_5",         # 16
]
CLASS_TO_IDX = {c: i for i, c in enumerate(SLOT_CLASSES)}

SLOT_WEIGHT_VALUE = [
    0.0,
    25.0, 20.0, 20.0, 15.0, 10.0, 10.0, 5.0, 2.5, 1.25,
    45.0, 35.0, 25.0, 15.0, 10.0, 5.0, 2.5,
]
SLOT_UNIT = [
    "none",
    "kg", "kg", "kg", "kg", "kg", "kg", "kg", "kg", "kg",
    "lb", "lb", "lb", "lb", "lb", "lb", "lb",
]

PLATE_STYLES = [
    "competition_bumper",      # 0: IWF/IPF urethane colored + metric black 20/10 bumpers
    "metric_mixed_commercial", # 1: 450mm red/blue bumpers + smaller-diameter 10kg green / 15kg yellow grip plates
    "calibrated_steel",        # 2: Thin powerlifting calibrated steel discs (Eleiko/Rogue)
    "slotted_grip_lb",         # 3: Black/charcoal slotted grip 45/35/25/10/5 lb plates (Ivanko/Hammer/Rogue)
    "black_bumper_lb",         # 4: All-black commercial CrossFit rubber bumpers (45/35/25/15/10 lb)
    "colored_bumper_lb",       # 5: Colored pound bumpers (45 blue, 35 yellow, 25 green, 10 black) + cast iron
]
STYLE_TO_IDX = {s: i for i, s in enumerate(PLATE_STYLES)}


@dataclass
class PlateSpec:
    cls_idx: int
    weight: float
    unit: str
    radius_mm: float
    width_mm: float
    rgb: Tuple[float, float, float]       # linear-ish base RGB 0..255
    chamfer_mm: float
    spec_power: float
    spec_gain: float
    hub_steel: bool = True
    slotted_holes: int = 0                # 0 = solid face, 3/4/6 = Ivanko/revolver grip slots
    recess_depth: float = 0.16            # face recess shadow strength
    label_text: str = ""
    metal_rim: bool = False


def jitter_rgb(base: Tuple[float, float, float], rng: np.random.Generator, scale: float = 14.0) -> Tuple[float, float, float]:
    gain = float(rng.uniform(0.56, 1.20))
    # Span warm 2800K indoor tungsten through cool 7500K gym window skylight bounce
    wb = [float(rng.uniform(0.88, 1.16)), float(rng.uniform(0.93, 1.08)), float(rng.uniform(0.82, 1.26))]
    sky_cool = float(rng.uniform(0.0, 1.0)) if rng.random() < 0.35 else 0.0
    sky_bias = [6.0 * sky_cool, 9.0 * sky_cool, 20.0 * sky_cool]
    scaled = [c * gain * w + sb + float(rng.normal(0, scale)) for c, w, sb in zip(base, wb, sky_bias)]
    # Simulate real-world gym chalk dust, matte rubber scuffing & indoor ambient bounce (0..46% desaturation)
    luma = 0.299 * scaled[0] + 0.587 * scaled[1] + 0.114 * scaled[2]
    desat = float(rng.uniform(0.0, 0.46))
    sheen = float(rng.uniform(0.0, 20.0))
    out = [float(np.clip((1.0 - desat) * c + desat * luma + sheen, 10.0, 246.0)) for c in scaled]
    return (out[0], out[1], out[2])


def make_plate_spec(cls_name: str, style: str, rng: np.random.Generator) -> PlateSpec:
    idx = CLASS_TO_IDX[cls_name]
    # Rich, realistic gym lighting/material color distributions (including dusty matte rubber & glossy urethane)
    RED = jitter_rgb((rng.uniform(138, 198), rng.uniform(28, 54), rng.uniform(30, 56)), rng, 8)
    BLUE = jitter_rgb((rng.uniform(28, 56), rng.uniform(76, 128), rng.uniform(148, 205)), rng, 8)
    YEL = jitter_rgb((rng.uniform(188, 232), rng.uniform(152, 195), rng.uniform(24, 54)), rng, 8)
    GRN = jitter_rgb((rng.uniform(36, 68), rng.uniform(118, 168), rng.uniform(56, 94)), rng, 8)
    BLK = jitter_rgb((rng.uniform(28, 52), rng.uniform(29, 53), rng.uniform(31, 56)), rng, 5)
    IRN = jitter_rgb((rng.uniform(44, 74), rng.uniform(46, 76), rng.uniform(49, 80)), rng, 6)
    WHT = jitter_rgb((rng.uniform(192, 232), rng.uniform(194, 232), rng.uniform(196, 234)), rng, 6)

    has_hub = bool(rng.random() < 0.58)

    if cls_name == "KG_25_RED":
        if style == "calibrated_steel":
            return PlateSpec(idx, 25.0, "kg", 225.0, float(rng.uniform(22.5, 26.5)), RED, 2.0, 30.0, 0.36, False, 0, 0.24, "25")
        return PlateSpec(idx, 25.0, "kg", 225.0, float(rng.uniform(47.0, 55.0)), RED, float(rng.uniform(3.2, 5.2)), 18.0, 0.24, has_hub, 0, 0.14, "25")

    if cls_name == "KG_20_BLUE":
        if style == "calibrated_steel":
            return PlateSpec(idx, 20.0, "kg", 225.0, float(rng.uniform(19.5, 22.5)), BLUE, 1.9, 30.0, 0.36, False, 0, 0.24, "20")
        return PlateSpec(idx, 20.0, "kg", 225.0, float(rng.uniform(42.5, 48.5)), BLUE, float(rng.uniform(3.0, 4.8)), 18.0, 0.24, has_hub, 0, 0.14, "20")

    if cls_name == "KG_20_BLACK":
        # Include both matte rubber and glossy commercial urethane black 20 kg bumpers (which catch bright wall sheen!)
        sp_g = float(rng.uniform(0.20, 0.44))
        return PlateSpec(idx, 20.0, "kg", 225.0, float(rng.uniform(43.5, 51.0)), BLK, float(rng.uniform(3.2, 5.0)), 14.0, sp_g, has_hub, 0, 0.15, "20")

    if cls_name == "KG_15_YELLOW":
        if style == "calibrated_steel":
            return PlateSpec(idx, 15.0, "kg", 200.0, float(rng.uniform(18.0, 21.0)), YEL, 1.9, 28.0, 0.32, False, 0, 0.22, "15")
        rad = float(rng.uniform(182.0, 202.0)) if (style == "metric_mixed_commercial" and rng.random() < 0.55) else 225.0
        holes = int(rng.choice([0, 3, 4])) if rad < 215.0 else 0
        return PlateSpec(idx, 15.0, "kg", rad, float(rng.uniform(35.0, 41.5)), YEL, 3.2, 18.0, 0.22, has_hub, holes, 0.16, "15")

    if cls_name == "KG_10_GREEN":
        if style == "calibrated_steel":
            return PlateSpec(idx, 10.0, "kg", 162.5, float(rng.uniform(15.5, 19.0)), GRN, 1.7, 28.0, 0.32, False, 0, 0.22, "10")
        # Crucial real-world case: smaller-diameter (~315-360 mm, r=158-180 mm) green 10 kg grip/urethane plate OR full 450 mm green bumper!
        if style == "metric_mixed_commercial" or rng.random() < 0.52:
            rad = float(rng.uniform(155.0, 182.0))
            holes = int(rng.choice([0, 3, 4, 6]))
            return PlateSpec(idx, 10.0, "kg", rad, float(rng.uniform(27.0, 34.5)), GRN, 3.0, 18.0, 0.22, has_hub, holes, 0.22, "10")
        return PlateSpec(idx, 10.0, "kg", 225.0, float(rng.uniform(26.5, 32.5)), GRN, 2.8, 18.0, 0.22, has_hub, 0, 0.14, "10")

    if cls_name == "KG_10_BLACK":
        rad = 225.0 if rng.random() < 0.72 else float(rng.uniform(155.0, 180.0))
        return PlateSpec(idx, 10.0, "kg", rad, float(rng.uniform(25.0, 31.0)), BLK, 2.6, 15.0, 0.22, has_hub, 0, 0.15, "10")

    if cls_name == "KG_5":
        col = WHT if rng.random() < 0.65 else BLK
        rad = 225.0 if (style == "competition_bumper" and rng.random() < 0.35) else float(rng.uniform(114.0, 138.0))
        return PlateSpec(idx, 5.0, "kg", rad, float(rng.uniform(18.0, 25.0)), col, 2.0, 20.0, 0.22, False, 0, 0.18, "5")

    if cls_name == "KG_2_5":
        col = RED if rng.random() < 0.72 else BLK
        return PlateSpec(idx, 2.5, "kg", float(rng.uniform(95.0, 108.0)), float(rng.uniform(14.0, 19.0)), col, 1.6, 20.0, 0.22, False, 0, 0.16, "2.5")

    if cls_name == "KG_1_25":
        col = YEL if rng.random() < 0.5 else WHT
        return PlateSpec(idx, 1.25, "kg", float(rng.uniform(78.0, 88.0)), float(rng.uniform(11.0, 15.0)), col, 1.4, 22.0, 0.25, False, 0, 0.15, "1.25")

    if cls_name == "LB_45":
        if style == "colored_bumper_lb" and rng.random() < 0.70:
            return PlateSpec(idx, 45.0, "lb", 225.0, float(rng.uniform(47.0, 54.0)), BLUE, 3.8, 18.0, 0.24, has_hub, 0, 0.14, "45")
        if style == "black_bumper_lb":
            return PlateSpec(idx, 45.0, "lb", 225.0, float(rng.uniform(51.0, 62.0)), BLK, float(rng.uniform(3.5, 5.5)), 14.0, 0.24, has_hub, 0, 0.14, "45")
        # Slotted / revolver Ivanko-style urethane (48-51mm) & cast-iron (38-43mm) 45 lb grip plates!
        col = BLK if rng.random() < 0.68 else IRN
        holes = int(rng.choice([4, 6, 7, 3, 0]))
        return PlateSpec(idx, 45.0, "lb", 225.0, float(rng.uniform(38.0, 52.0)), col, float(rng.uniform(3.6, 5.8)), 22.0, 0.28, False, holes, 0.26, "45")

    if cls_name == "LB_35":
        if style == "colored_bumper_lb":
            return PlateSpec(idx, 35.0, "lb", 225.0, float(rng.uniform(40.0, 46.0)), YEL, 3.4, 18.0, 0.22, has_hub, 0, 0.14, "35")
        if style == "black_bumper_lb":
            return PlateSpec(idx, 35.0, "lb", 225.0, float(rng.uniform(42.0, 49.0)), BLK, 3.4, 14.0, 0.20, has_hub, 0, 0.14, "35")
        rad = float(rng.uniform(178.0, 196.0))
        return PlateSpec(idx, 35.0, "lb", rad, float(rng.uniform(33.0, 39.0)), IRN, 3.2, 20.0, 0.26, False, int(rng.choice([0, 4, 6])), 0.24, "35")

    if cls_name == "LB_25":
        if style == "colored_bumper_lb":
            return PlateSpec(idx, 25.0, "lb", 225.0, float(rng.uniform(32.0, 37.5)), GRN, 3.0, 18.0, 0.22, has_hub, 0, 0.14, "25")
        if style == "black_bumper_lb":
            return PlateSpec(idx, 25.0, "lb", 225.0, float(rng.uniform(33.0, 40.0)), BLK, 3.0, 14.0, 0.20, has_hub, 0, 0.14, "25")
        rad = float(rng.uniform(142.0, 165.0))
        return PlateSpec(idx, 25.0, "lb", rad, float(rng.uniform(27.0, 34.0)), BLK if rng.random() < 0.6 else IRN, 2.8, 20.0, 0.25, False, int(rng.choice([0, 3, 4])), 0.22, "25")

    if cls_name == "LB_15":
        return PlateSpec(idx, 15.0, "lb", 225.0, float(rng.uniform(23.0, 28.0)), BLK, 2.5, 14.0, 0.19, has_hub, 0, 0.14, "15")

    if cls_name == "LB_10":
        if style in ("black_bumper_lb", "colored_bumper_lb") and rng.random() < 0.70:
            return PlateSpec(idx, 10.0, "lb", 225.0, float(rng.uniform(19.0, 24.5)), BLK, 2.2, 14.0, 0.19, has_hub, 0, 0.14, "10")
        return PlateSpec(idx, 10.0, "lb", float(rng.uniform(110.0, 128.0)), float(rng.uniform(18.0, 23.0)), BLK if rng.random() < 0.6 else IRN, 2.0, 20.0, 0.24, False, int(rng.choice([0, 3])), 0.20, "10")

    if cls_name == "LB_5":
        return PlateSpec(idx, 5.0, "lb", float(rng.uniform(94.0, 106.0)), float(rng.uniform(13.5, 17.5)), BLK if rng.random() < 0.6 else IRN, 1.6, 20.0, 0.24, False, 0, 0.18, "5")

    # LB_2_5
    return PlateSpec(idx, 2.5, "lb", float(rng.uniform(76.0, 86.0)), float(rng.uniform(10.5, 14.0)), BLK if rng.random() < 0.6 else IRN, 1.4, 20.0, 0.24, False, 0, 0.16, "2.5")


def sample_realistic_stack(rng: np.random.Generator) -> Tuple[str, str, List[PlateSpec], float]:
    """
    Samples realistic gym plate stacks across metric (`kg`) and imperial (`lb`) loading conventions,
    respecting the physical 415 mm Olympic sleeve limit (leaving >= 35 mm for sleeve tip/collar).
    Returns `(unit, style, specs_inner_to_outer, collar_kg_total)`.
    """
    style = str(rng.choice(
        PLATE_STYLES,
        p=[0.30, 0.26, 0.06, 0.20, 0.11, 0.07],
    ))
    is_kg = style in ("competition_bumper", "metric_mixed_commercial", "calibrated_steel")
    unit = "kg" if is_kg else "lb"

    names: List[str] = []
    if is_kg:
        pattern = rng.random()
        if pattern < 0.72:
            # 25 kg red base stack (1 to 5 red plates, heavily covering 1, 2, 3, 4 flush red stacks!)
            max_25 = 6 if style == "calibrated_steel" else 5
            n25 = int(rng.choice(range(1, max_25 + 1)))
            names.extend(["KG_25_RED"] * n25)
            # Balanced outer plate distribution: ~26% pure 25s, ~30% +20(black/blue), ~28% +10(green/black), ~16% +15(yellow)
            rem_choice = rng.random()
            if rem_choice < 0.30:
                names.append("KG_20_BLACK" if (style != "calibrated_steel" and rng.random() < 0.52) else "KG_20_BLUE")
            elif rem_choice < 0.58:
                names.append("KG_10_GREEN" if rng.random() < 0.80 else "KG_10_BLACK")
            elif rem_choice < 0.74:
                names.append("KG_15_YELLOW")
            if rng.random() < 0.16:
                names.append(str(rng.choice(["KG_5", "KG_2_5", "KG_1_25"])))
        elif pattern < 0.88:
            # 20 kg blue or black base stack (1 to 4 plates, common in commercial kg gyms without 25s)
            base_20 = "KG_20_BLUE" if rng.random() < 0.55 else "KG_20_BLACK"
            n20 = int(rng.integers(1, 5))
            names.extend([base_20] * n20)
            if rng.random() < 0.42:
                names.append(str(rng.choice(["KG_15_YELLOW", "KG_10_GREEN", "KG_10_BLACK", "KG_5"])))
            if rng.random() < 0.15:
                names.append(str(rng.choice(["KG_2_5", "KG_1_25"])))
        else:
            first = str(rng.choice(["KG_20_BLUE", "KG_20_BLACK", "KG_15_YELLOW", "KG_10_GREEN", "KG_10_BLACK"]))
            names.append(first)
            if rng.random() < 0.40:
                names.append(str(rng.choice(["KG_10_GREEN", "KG_5", "KG_2_5"])))
    else:
        # Imperial lb gym: ~48% pure 45 lb stacks (135 / 225 / 315 / 405 lb!) + ~52% with 25/35/10/5 change plates
        pattern = rng.random()
        if pattern < 0.84:
            max_45 = 4 if style == "black_bumper_lb" else 5
            n45 = int(rng.integers(1, max_45 + 1))
            names.extend(["LB_45"] * n45)
            r2 = rng.random()
            if r2 < 0.48:
                pass  # Pure 45 lb stack (135, 225, 315, 405, 495 lb) — must NOT hallucinate extra 10 lb on collars!
            elif r2 < 0.66:
                names.append("LB_25")
            elif r2 < 0.76:
                names.append("LB_35")
            elif r2 < 0.90:
                names.append("LB_10")
            else:
                names.append("LB_15")
            if r2 >= 0.48 and rng.random() < 0.16:
                names.append(str(rng.choice(["LB_10", "LB_5", "LB_2_5"])))
        else:
            names.append(str(rng.choice(["LB_35", "LB_25", "LB_15", "LB_10"])))
            if rng.random() < 0.40:
                names.append(str(rng.choice(["LB_10", "LB_5", "LB_2_5"])))

    # Instantiate specs and enforce physical 415 mm Olympic sleeve capacity (max ~382 mm of plates)
    specs: List[PlateSpec] = []
    used_mm = 0.0
    for nm in names[:MAX_SLOTS]:
        sp = make_plate_spec(nm, style, rng)
        if used_mm + sp.width_mm > 382.0:
            break
        specs.append(sp)
        used_mm += sp.width_mm

    if not specs:
        specs.append(make_plate_spec("KG_25_RED" if is_kg else "LB_45", style, rng))

    collar_kg = 5.0 if (style == "calibrated_steel" and rng.random() < 0.55) else 0.0
    return unit, style, specs, collar_kg


def render_gym_background(H: int, W: int, rng: np.random.Generator, add_distractor_rack: bool = True) -> np.ndarray:
    """
    Synthesizes realistic indoor gym backgrounds matching real phone lifting clips:
      - Bright ceiling 2x2 LED light panels & rafters on top,
      - Gym walls / windows / mirrors in mid-ground,
      - Speckled dark rubber or turf gym flooring at bottom,
      - Optional squat-rack uprights (with Westside hole pattern) & static background plate storage horns/stacks!
    """
    img = np.zeros((H, W, 3), dtype=np.float32)
    ceil_y = int(H * rng.uniform(0.16, 0.36))
    floor_y = int(H * rng.uniform(0.62, 0.84))

    # Wall color (warm beige/yellow drywall, cool industrial gray, concrete, or window daylight)
    wall_palettes = [
        (205, 194, 168),  # warm gym drywall
        (215, 182, 118),  # yellow accent gym wall (like IMG_0487!)
        (164, 172, 180),  # industrial concrete/window shade
        (78, 82, 90),     # dark boutique gym wall
        (195, 206, 216),  # daylight frosted window
    ]
    wall_base = np.array(wall_palettes[int(rng.integers(0, len(wall_palettes)))], dtype=np.float32)
    wall_base = np.clip(wall_base * rng.uniform(0.75, 1.15) + rng.normal(0, 10, 3), 24, 240)

    ceil_base = np.clip(wall_base * rng.uniform(0.65, 0.95), 25, 210)
    floor_palettes = [
        (46, 45, 47),     # black speckled rubber floor
        (68, 62, 58),     # warm brown-gray rubber mat
        (58, 108, 62),    # green gym turf strip
        (82, 84, 88),     # concrete platform
    ]
    floor_base = np.array(floor_palettes[int(rng.integers(0, len(floor_palettes)))], dtype=np.float32)

    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]

    # Vertical gradient across ceiling -> wall -> floor
    img[:ceil_y] = ceil_base
    img[ceil_y:floor_y] = wall_base * (0.92 + 0.14 * (1.0 - (yy[ceil_y:floor_y] - ceil_y) / max(1, floor_y - ceil_y)))[:, :, None]
    img[floor_y:] = floor_base * (0.82 + 0.30 * ((yy[floor_y:] - floor_y) / max(1, H - floor_y)))[:, :, None]

    # Bright 2x2 ceiling LED grid panels (just like Screenshot_10.42.24_AM!)
    if ceil_y > 24 and rng.random() < 0.72:
        n_panels = int(rng.integers(2, 5))
        for _ in range(n_panels):
            px0 = int(rng.integers(0, max(1, W - 60)))
            py0 = int(rng.integers(0, max(1, ceil_y - 18)))
            pw = int(rng.integers(40, 110))
            ph = int(rng.integers(16, 46))
            pts = np.array([
                [px0, py0],
                [px0 + pw, py0 + int(rng.integers(-8, 9))],
                [px0 + pw - int(rng.integers(4, 20)), py0 + ph],
                [px0 - int(rng.integers(4, 20)), py0 + ph],
            ], dtype=np.int32)
            led_col = (float(rng.uniform(232, 255)), float(rng.uniform(225, 252)), float(rng.uniform(198, 245)))
            cv2.fillConvexPoly(img, pts, led_col)

    # Window mullions / wall panels
    if rng.random() < 0.65:
        for x_line in np.linspace(rng.uniform(20, 80), W - 20, int(rng.integers(2, 5))):
            xi = int(x_line)
            cv2.line(img, (xi, ceil_y), (xi, floor_y), tuple((wall_base * 0.68).tolist()), int(rng.integers(1, 4)))

    # Rubber floor speckles + specular ceiling reflection on rubber mat
    if H - floor_y > 12:
        speck = rng.normal(0, 11.0, (H - floor_y, W, 1)).astype(np.float32)
        img[floor_y:] = np.clip(img[floor_y:] + speck, 12, 245)

    # Power-rack upright posts with Westside 1-inch holes + distractor static weight horns/floor racks!
    if add_distractor_rack and rng.random() < 0.75:
        n_posts = int(rng.integers(1, 3))
        for _ in range(n_posts):
            rx = int(rng.integers(18, max(25, W - 36)))
            rw = int(rng.integers(14, 28))
            post_col = (float(rng.uniform(28, 48)), float(rng.uniform(30, 50)), float(rng.uniform(32, 54)))
            cv2.rectangle(img, (rx, int(H * 0.04)), (rx + rw, floor_y + 18), post_col, -1)
            for hy in range(int(H * 0.08), floor_y, max(8, rw // 2 + 3)):
                cv2.circle(img, (rx + rw // 2, hy), max(2, rw // 7), (135.0, 138.0, 142.0), -1)

            # Static background weight storage peg (must NEVER be detected as the lifted barbell sleeve!)
            if rng.random() < 0.65:
                peg_y = int(rng.uniform(floor_y - H * 0.26, floor_y - 16))
                side_dir = 1 if rx < W // 2 else -1
                peg_x2 = rx + rw + side_dir * int(rng.integers(28, 56))
                cv2.line(img, (rx + rw // 2, peg_y), (peg_x2, peg_y), (95.0, 98.0, 102.0), max(4, rw // 3))
                d_cols = [(175, 42, 42), (42, 95, 175), (205, 175, 38), (45, 140, 65), (42, 43, 46)]
                dc = d_cols[int(rng.integers(0, len(d_cols)))]
                pr_h = int(rng.integers(24, 52))
                pr_w = int(rng.integers(8, 18))
                cv2.ellipse(img, (rx + rw // 2 + side_dir * 16, peg_y), (pr_w, pr_h), 0, 0, 360, dc, -1)

    # Floor bumper rack along back wall (like the horizontal blue/yellow/green rack in Screenshot_10.42.24_AM!)
    if add_distractor_rack and rng.random() < 0.45:
        bx0 = int(rng.integers(0, max(10, W // 2)))
        by0 = floor_y - int(rng.integers(6, 20))
        rack_cols = [(40, 96, 178), (210, 178, 36), (48, 142, 68), (38, 40, 44), (176, 40, 42)]
        cur_x = bx0
        for _ in range(int(rng.integers(4, 10))):
            rc = rack_cols[int(rng.integers(0, len(rack_cols)))]
            cv2.ellipse(img, (cur_x, by0), (int(rng.integers(5, 10)), int(rng.integers(18, 32))), 0, 0, 360, rc, -1)
            cur_x += int(rng.integers(6, 11))

    # Hard-negative human lifter torso/joggers/arms & bench pad shapes (so human bodies & benches score conf ~ 0!)
    if add_distractor_rack and rng.random() < 0.65:
        hx = int(rng.uniform(0.22 * W, 0.78 * W))
        hy = int(rng.uniform(0.28 * H, 0.62 * H))
        clothes = tuple(np.clip(rng.uniform(22, 75, 3), 16, 95).tolist())
        pants = tuple(np.clip(rng.uniform(20, 62, 3), 15, 85).tolist())
        skin = tuple(np.clip([rng.uniform(150, 215), rng.uniform(112, 172), rng.uniform(86, 140)], 40, 240).tolist())
        tw = int(rng.uniform(0.10 * W, 0.20 * W))
        th = int(rng.uniform(0.16 * H, 0.28 * H))
        # Torso + two legs + sneakers + bench horizontal pad
        cv2.ellipse(img, (hx, hy), (tw, th), float(rng.uniform(-12, 12)), 0, 360, clothes, -1)
        leg_w = max(6, int(tw * 0.42))
        cv2.line(img, (hx - int(tw * 0.45), hy + int(th * 0.6)), (hx - int(tw * 0.75), min(H - 6, floor_y + 18)), pants, leg_w)
        cv2.line(img, (hx + int(tw * 0.45), hy + int(th * 0.6)), (hx + int(tw * 0.75), min(H - 6, floor_y + 18)), pants, leg_w)
        cv2.line(img, (hx - tw, hy - int(th * 0.4)), (hx - int(tw * 1.3), hy + int(th * 0.7)), skin, max(4, leg_w // 2))
        if rng.random() < 0.45:
            # Bench press pad & steel legs
            by_pad = min(floor_y - 14, hy + int(th * 0.45))
            cv2.rectangle(img, (max(0, hx - tw * 2), by_pad), (min(W, hx + tw * 2), by_pad + 14), (34.0, 36.0, 40.0), -1)

    return np.clip(img, 0, 255)


def build_camera(
    H: int,
    W: int,
    yaw_deg: float,
    view_sign: int,
    pitch_deg: float,
    roll_deg: float,
    dist_mm: float,
    fov_deg: float,
    center_xy: Tuple[float, float],
    look_at_z: float = 95.0,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[float, float]]:
    """
    Constructs camera extrinsics `(R_cam_to_world, C_world)` and intrinsics `(fx, cx_yp)` in sleeve coordinates.
    Sleeve local coordinates:
      - Origin `(0, 0, 0)` = inner collar flange center where plate #1 sits.
      - `+Z` = outward along the 415 mm Olympic sleeve (`z = 415` is outer sleeve tip; `z < 0` is inner bar shaft).
    `view_sign = +1`: outside-in (camera on `+Z` side, looking toward outer plate face & protruding outer sleeve).
    `view_sign = -1`: inside-out (camera on `-Z` side, looking from lifter side toward inner plate face).
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    # Target look-at point along barbell axis: z = -655 mm is lifter center; z = +95 mm is plate stack center
    target = np.array([0.0, 0.0, look_at_z], dtype=np.float32)

    # Camera direction from target
    dir_from_target = np.array([
        math.sin(yaw) * math.cos(pitch),
        math.sin(pitch),
        view_sign * math.cos(yaw) * math.cos(pitch),
    ], dtype=np.float32)
    dir_from_target /= np.linalg.norm(dir_from_target)

    C = target + dist_mm * dir_from_target
    fwd = target - C
    fwd /= np.linalg.norm(fwd)

    up_world = np.array([0.0, -1.0, 0.0], dtype=np.float32)  # image +y points down
    right0 = np.cross(fwd, up_world)
    if np.linalg.norm(right0) < 1e-5:
        right0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right0 /= np.linalg.norm(right0)
    down0 = np.cross(fwd, right0)
    down0 /= np.linalg.norm(down0)

    # Apply in-plane roll so sleeve axis tilts naturally in 2D image
    cr, sr = math.cos(roll), math.sin(roll)
    right = cr * right0 - sr * down0
    down = sr * right0 + cr * down0

    # Columns of R_c2w are [right, down, fwd]
    R_c2w = np.stack([right, down, fwd], axis=1).astype(np.float32)
    fx = (0.5 * max(W, H)) / math.tan(0.5 * math.radians(fov_deg))
    return R_c2w, C, fx, center_xy


def project_points(pts_3d: np.ndarray, R_c2w: np.ndarray, C: np.ndarray, fx: float, center_xy: Tuple[float, float], target_z: float = 95.0) -> np.ndarray:
    """Projects `(N, 3)` 3D points (mm) onto `(N, 2)` 2D image pixel coordinates."""
    # Shift principal point so `target = (0, 0, target_z)` lands at `center_xy` while preserving exact off-axis ray angle!
    t_cam = R_c2w.T @ (np.array([0.0, 0.0, target_z], dtype=np.float32) - C)
    ox = center_xy[0] - fx * (t_cam[0] / max(1.0, t_cam[2]))
    oy = center_xy[1] - fx * (t_cam[1] / max(1.0, t_cam[2]))

    p_cam = (pts_3d - C[None, :]) @ R_c2w
    z = np.maximum(20.0, p_cam[:, 2])
    u = ox + fx * (p_cam[:, 0] / z)
    v = oy + fx * (p_cam[:, 1] / z)
    return np.stack([u, v], axis=1), (ox, oy)


def render_3d_barbell_sleeve(
    bg: np.ndarray,
    specs: List[PlateSpec],
    rng: np.random.Generator,
    yaw_deg: Optional[float] = None,
    view_sign: Optional[int] = None,
    roll_deg: Optional[float] = None,
    dist_mm: Optional[float] = None,
    center_xy: Optional[Tuple[float, float]] = None,
    has_collar: Optional[bool] = None,
) -> Dict:
    """
    Ray-casts a complete 3D coaxial barbell sleeve + plate stack onto `bg` (`H x W x 3` float32 RGB)
    and computes exact 2D keypoints `(K0, K1, K2, K3)`, sleeve bounding box, and per-pixel seam map.
    """
    H, W, _ = bg.shape
    if yaw_deg is None:
        yaw_deg = float(rng.uniform(18.0, 88.5))
    if view_sign is None:
        view_sign = 1 if rng.random() < 0.68 else -1
    pitch_deg = float(rng.uniform(-14.0, 14.0))
    if roll_deg is None:
        roll_deg = float(rng.uniform(-21.0, 21.0))
    fov_deg = float(rng.uniform(42.0, 66.0)) if rng.random() < 0.55 else float(rng.uniform(68.0, 100.0))
    # 58% full-body lifter-centered framing (look_at_z in [-680, -200] mm -> true off-axis sleeve perspective!),
    # 42% sleeve-centered framing (look_at_z in [-150, +115] mm)
    look_at_z = float(rng.uniform(-680.0, -200.0)) if rng.random() < 0.58 else float(rng.uniform(-150.0, 115.0))
    if dist_mm is None:
        if fov_deg > 70.0:
            dist_mm = float(rng.uniform(620.0, 1550.0))
        else:
            dist_mm = float(rng.uniform(750.0, 1850.0)) if rng.random() < 0.55 else float(rng.uniform(1850.0, 3350.0))
    if look_at_z < -180.0:
        dist_mm = max(dist_mm, abs(look_at_z) * 2.15)
    if center_xy is None:
        margin_x = 0.12 if dist_mm > 1800.0 else 0.24
        center_xy = (float(rng.uniform(margin_x * W, (1.0 - margin_x) * W)), float(rng.uniform(0.24 * H, 0.72 * H)))

    R_c2w, C, fx, _ = build_camera(H, W, yaw_deg, view_sign, pitch_deg, roll_deg, dist_mm, fov_deg, center_xy, look_at_z=look_at_z)

    # Assemble coaxial cylinders along Z (in mm)
    # Each element: (z0, z1, r_inner, r_outer, rgb, chamfer, spec_pow, spec_gain, kind, plate_idx, slotted_holes, recess)
    cyls = []
    # 1. Inner knurled bar shaft (z in [-720, -28]) + lifter hand/arm silhouette
    metal_chrome = float(rng.uniform(165.0, 216.0))
    shaft_dark = rng.random() < 0.48
    shaft_rgb = (48.0, 50.0, 54.0) if shaft_dark else (metal_chrome * 0.82, metal_chrome * 0.83, metal_chrome * 0.86)
    sleeve_dark = rng.random() < 0.22  # black-oxide/dark-zinc sleeve like IMG_0487!
    sleeve_rgb = (50.0, 52.0, 56.0) if sleeve_dark else (metal_chrome, metal_chrome * 1.01, metal_chrome * 1.04)

    cyls.append((-720.0, -FLANGE_WIDTH_MM, 0.0, SHAFT_RAD_MM, shaft_rgb, 0.8, 36.0, 0.42, "shaft", -1, 0, 0.0))
    cyls.append((-FLANGE_WIDTH_MM, 0.0, 0.0, FLANGE_RAD_MM, sleeve_rgb, 1.5, 42.0, 0.50, "flange", -1, 0, 0.0))

    z_cur = 0.0
    plate_intervals: List[Tuple[float, float, PlateSpec]] = []
    seam_z_list: List[float] = []
    for p_i, sp in enumerate(specs):
        gap = float(rng.uniform(0.15, 1.35)) if p_i > 0 else 0.0
        z0 = z_cur + gap
        z1 = z0 + sp.width_mm
        if p_i > 0:
            seam_z_list.append(0.5 * (z_cur + z0))
        cyls.append((z0, z1, SLEEVE_RAD_MM, sp.radius_mm, sp.rgb, sp.chamfer_mm, sp.spec_power, sp.spec_gain, "plate", p_i, sp.slotted_holes, sp.recess_depth))
        plate_intervals.append((z0, z1, sp))
        z_cur = z1

    stack_len_mm = z_cur

    # Optional outer collar (lock-jaw black/red plastic or chrome competition collar)
    if has_collar is None:
        has_collar = rng.random() < 0.58
    if has_collar and stack_len_mm + 38.0 < SLEEVE_LEN_MM - 8.0:
        c_w = float(rng.uniform(28.0, 50.0))
        c_rad = float(rng.uniform(36.0, 48.0))
        c_rgb = (30.0, 32.0, 36.0) if rng.random() < 0.78 else (175.0, 38.0, 40.0)
        cyls.append((stack_len_mm, stack_len_mm + c_w, SLEEVE_RAD_MM, c_rad, c_rgb, 2.2, 18.0, 0.24, "collar", -1, 0, 0.0))

    # Full 415 mm Olympic sleeve running through center bore out to z = 415 mm
    cyls.append((0.0, SLEEVE_LEN_MM, 0.0, SLEEVE_RAD_MM, sleeve_rgb, 1.4, 48.0, 0.62, "sleeve", -1, 0, 0.0))

    # Compute exact 2D projections of 3D keypoints (K0, K1, K2, K3)
    axis_pts = np.array([
        [0.0, 0.0, 0.0],              # K0: inner collar flange (z = 0)
        [0.0, 0.0, stack_len_mm],     # K1: outer face of plate stack (z = L_stack)
        [0.0, 0.0, SLEEVE_LEN_MM],    # K2: outer tip of 415 mm sleeve (z = 415)
    ], dtype=np.float32)
    k012, (ox, oy) = project_points(axis_pts, R_c2w, C, fx, center_xy)

    # Perpendicular 3D rim direction at z = 0 lying in the major axis of the projected plate ellipse
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    perp_3d = np.cross(C, e_z)
    n_perp = float(np.linalg.norm(perp_3d))
    if n_perp < 1e-4:
        perp_3d = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    else:
        perp_3d /= n_perp
    k3_cand_a, _ = project_points((perp_3d * FULL_PLATE_RAD_MM)[None, :], R_c2w, C, fx, center_xy)
    k3_cand_b, _ = project_points((-perp_3d * FULL_PLATE_RAD_MM)[None, :], R_c2w, C, fx, center_xy)
    k3_2d = k3_cand_a[0] if k3_cand_a[0, 1] <= k3_cand_b[0, 1] else k3_cand_b[0]

    K0, K1, K2 = k012[0], k012[1], k012[2]
    K3 = k3_2d

    # Determine tight 2D bounding box of the Sleeve + Plate Stack ROI (z in [-28, 415], r <= max_R)
    max_r = max([sp.radius_mm for sp in specs] + [FULL_PLATE_RAD_MM * 0.65, FLANGE_RAD_MM])
    ring_angles = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    sample_zs = [-FLANGE_WIDTH_MM, 0.0, stack_len_mm, SLEEVE_LEN_MM]
    bound_pts = []
    for zz in sample_zs:
        rr = max_r if (0.0 <= zz <= stack_len_mm) else (FLANGE_RAD_MM if zz < 0 else SLEEVE_RAD_MM * 1.3)
        for ang in ring_angles:
            bound_pts.append([rr * math.cos(ang), rr * math.sin(ang), zz])
    bound_2d, _ = project_points(np.array(bound_pts, dtype=np.float32), R_c2w, C, fx, center_xy)

    shaft_pts, _ = project_points(np.array([[0.0, 0.0, -720.0], [0.0, 35.0, -720.0]], dtype=np.float32), R_c2w, C, fx, center_xy)
    all_render_2d = np.vstack([bound_2d, shaft_pts])

    rx0 = max(0, int(np.floor(all_render_2d[:, 0].min())) - 6)
    ry0 = max(0, int(np.floor(all_render_2d[:, 1].min())) - 6)
    rx1 = min(W, int(np.ceil(all_render_2d[:, 0].max())) + 6)
    ry1 = min(H, int(np.ceil(all_render_2d[:, 1].max())) + 6)

    out_img = bg.copy()
    seam_mask = np.zeros((H, W), dtype=np.float32)

    if rx1 > rx0 + 4 and ry1 > ry0 + 4:
        if rng.random() < 0.85:
            body_pts, _ = project_points(
                np.array([[0.0, 0.0, -240.0], [0.0, 0.0, -560.0], [0.0, 0.0, -880.0]], dtype=np.float32),
                R_c2w, C, fx, center_xy,
            )
            gx, gy = int(body_pts[0, 0]), int(body_pts[0, 1])
            tx, ty = int(body_pts[1, 0]), int(body_pts[1, 1])
            gx2, gy2 = int(body_pts[2, 0]), int(body_pts[2, 1])
            r_ref = max(12.0, float(np.linalg.norm(K3 - K0)))
            arm_w = max(5, int(r_ref * 0.24))
            shirt_col = tuple(np.clip(rng.uniform(22, 132, 3), 18, 185).tolist())
            pants_col = tuple(np.clip(rng.uniform(16, 54, 3), 14, 72).tolist())
            skin_col = tuple(np.clip([rng.uniform(145, 218), rng.uniform(108, 175), rng.uniform(82, 145)], 40, 240).tolist())
            if rng.random() < 0.36:
                # Supine bench-press lifter + bench pad + bent dark-sweatpants legs!
                bench_y = int(ty + r_ref * 1.15)
                cv2.rectangle(out_img, (min(tx, gx2) - int(r_ref * 1.2), bench_y), (max(tx, gx) + int(r_ref * 1.4), bench_y + max(8, int(r_ref * 0.38))), (32.0, 34.0, 38.0), -1)
                cv2.ellipse(out_img, (tx, int(ty + r_ref * 0.85)), (max(12, int(r_ref * 1.35)), max(8, int(r_ref * 0.52))), 0, 0, 360, shirt_col, -1)
                knee_x = int(tx + np.sign(tx - K0[0] + 1e-3) * r_ref * 1.3)
                knee_y = int(ty + r_ref * 0.65)
                cv2.line(out_img, (tx, int(ty + r_ref * 0.95)), (knee_x, knee_y), pants_col, max(8, int(r_ref * 0.72)))
                cv2.line(out_img, (knee_x, knee_y), (knee_x + int(r_ref * 0.35), min(H - 1, int(bench_y + r_ref * 1.7))), pants_col, max(7, int(r_ref * 0.55)))
                cv2.line(out_img, (tx - arm_w, int(ty + r_ref * 0.75)), (gx, gy), skin_col, arm_w)
            else:
                # Standing deadlift/squat lifter: head, t-shirt torso, two arms, dark pants legs
                torso_w = max(10, int(r_ref * 0.88))
                torso_top = int(ty - r_ref * 1.75)
                torso_bot = int(ty + r_ref * 0.45)
                cv2.ellipse(out_img, (tx, int(0.5 * (torso_top + torso_bot))), (torso_w, max(12, int(0.55 * (torso_bot - torso_top)))), 0, 0, 360, shirt_col, -1)
                cv2.circle(out_img, (tx, int(torso_top - r_ref * 0.42)), max(6, int(r_ref * 0.34)), skin_col, -1)
                leg_off = max(5, int(r_ref * 0.46))
                cv2.line(out_img, (tx - leg_off, torso_bot), (tx - int(leg_off * 1.35), min(H - 1, int(torso_bot + r_ref * 2.4))), pants_col, max(7, int(r_ref * 0.48)))
                cv2.line(out_img, (tx + leg_off, torso_bot), (tx + int(leg_off * 1.35), min(H - 1, int(torso_bot + r_ref * 2.4))), pants_col, max(7, int(r_ref * 0.48)))
                cv2.line(out_img, (tx - int(torso_w * 0.8), int(torso_top + r_ref * 0.35)), (gx, gy), skin_col, arm_w)
                cv2.line(out_img, (tx + int(torso_w * 0.8), int(torso_top + r_ref * 0.35)), (gx2, gy2), skin_col, arm_w)

        uu, vv = np.meshgrid(
            np.arange(rx0, rx1, dtype=np.float32) + 0.5,
            np.arange(ry0, ry1, dtype=np.float32) + 0.5,
        )
        d_cam = np.stack([(uu - ox) / fx, (vv - oy) / fx, np.ones_like(uu)], axis=-1)
        d_world = d_cam @ R_c2w.T
        d_norm = np.linalg.norm(d_world, axis=-1, keepdims=True)
        D = d_world / np.maximum(1e-6, d_norm)

        rh, rw = uu.shape
        t_best = np.full((rh, rw), 1e9, dtype=np.float32)
        col_best = out_img[ry0:ry1, rx0:rx1].copy()
        nrm_best = np.zeros((rh, rw, 3), dtype=np.float32)
        ao_best = np.ones((rh, rw), dtype=np.float32)
        sp_pow_best = np.full((rh, rw), 16.0, dtype=np.float32)
        sp_gain_best = np.zeros((rh, rw), dtype=np.float32)
        is_rim_best = np.zeros((rh, rw), dtype=bool)
        hit_mask = np.zeros((rh, rw), dtype=bool)
        seam_roi = np.zeros((rh, rw), dtype=np.float32)

        Cx, Cy, Cz = float(C[0]), float(C[1]), float(C[2])
        Dx, Dy, Dz = D[:, :, 0], D[:, :, 1], D[:, :, 2]

        qa = Dx * Dx + Dy * Dy
        qb_half = Cx * Dx + Cy * Dy
        qc_base = Cx * Cx + Cy * Cy
        qa_safe = np.maximum(1e-7, qa)

        for (z0, z1, r_in, r_out, base_rgb, chamfer, s_pow, s_gain, kind, p_idx, n_holes, recess) in cyls:
            # --- A. Outer cylindrical rim surface x^2 + y^2 = r_out^2, z in [z0, z1] ---
            qc = qc_base - r_out * r_out
            disc = qb_half * qb_half - qa * qc
            valid_d = disc > 0.0
            if np.any(valid_d):
                sqrt_d = np.sqrt(np.maximum(0.0, disc))
                t_cyl = (-qb_half - sqrt_d) / qa_safe
                z_hit = Cz + t_cyl * Dz
                m_cyl = valid_d & (t_cyl > 15.0) & (z_hit >= z0) & (z_hit <= z1) & (t_cyl < t_best)
                if np.any(m_cyl):
                    xh = Cx + t_cyl[m_cyl] * Dx[m_cyl]
                    yh = Cy + t_cyl[m_cyl] * Dy[m_cyl]
                    zh = z_hit[m_cyl]
                    nx = xh / r_out
                    ny = yh / r_out
                    nz = np.zeros_like(nx)

                    ao = np.ones_like(zh)
                    c_arr = np.broadcast_to(np.array(base_rgb, dtype=np.float32), (xh.shape[0], 3)).copy()
                    rim_spec_boost = s_gain

                    if kind == "plate":
                        # Anisotropic rubber/urethane rim sheen + sharp chamfered V-trough AO between plates!
                        rim_spec_boost = s_gain * float(rng.uniform(1.35, 2.15))
                        d_left = zh - z0
                        d_right = z1 - zh
                        if chamfer > 0.2:
                            m_l = d_left < chamfer
                            if np.any(m_l):
                                f_l = 1.0 - (d_left[m_l] / chamfer)
                                nz[m_l] = -0.82 * f_l
                                has_prev = p_idx > 0
                                ao[m_l] *= (1.0 - (0.86 if has_prev else 0.30) * (f_l ** 1.25))
                            m_r = d_right < chamfer
                            if np.any(m_r):
                                f_r = 1.0 - (d_right[m_r] / chamfer)
                                nz[m_r] = +0.82 * f_r
                                has_next = p_idx < (len(specs) - 1)
                                ao[m_r] *= (1.0 - (0.86 if has_next else 0.30) * (f_r ** 1.25))

                        mid_seam = np.exp(-0.5 * ((zh - 0.5 * (z0 + z1)) / 0.85) ** 2)
                        ao *= (1.0 - 0.08 * mid_seam)

                        for sz in seam_z_list:
                            seam_val = np.exp(-0.5 * ((zh - sz) / 2.8) ** 2)
                            seam_roi[m_cyl] = np.maximum(seam_roi[m_cyl], seam_val)

                    elif kind == "sleeve":
                        ridge = 0.94 + 0.06 * np.sin(zh * 1.4)
                        ao *= ridge * (1.0 - 0.38 * np.exp(-np.maximum(0.0, zh - stack_len_mm) / 10.0))

                    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
                    t_best[m_cyl] = t_cyl[m_cyl]
                    col_best[m_cyl] = c_arr
                    nrm_best[m_cyl] = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1)
                    ao_best[m_cyl] = ao
                    sp_pow_best[m_cyl] = max(8.0, s_pow * 0.65) if kind == "plate" else s_pow
                    sp_gain_best[m_cyl] = rim_spec_boost
                    is_rim_best[m_cyl] = (kind == "plate")
                    hit_mask[m_cyl] = True

            # --- B. Planar disc end-caps at z = z0 (normal -Z) and z = z1 (normal +Z) ---
            Dz_safe = np.where(np.abs(Dz) > 1e-6, Dz, 1e-6)
            for z_plane, nz_sign in ((z0, -1.0), (z1, +1.0)):
                if (Cz - z_plane) * nz_sign <= 0.0:
                    continue
                t_cap = (z_plane - Cz) / Dz_safe
                m_t = (t_cap > 15.0) & (t_cap < t_best)
                if not np.any(m_t):
                    continue
                xh = Cx + t_cap * Dx
                yh = Cy + t_cap * Dy
                r2 = xh * xh + yh * yh
                m_cap = m_t & (r2 <= r_out * r_out) & (r2 >= r_in * r_in)
                if not np.any(m_cap):
                    continue

                rr = np.sqrt(r2[m_cap])
                xh_m = xh[m_cap]
                yh_m = yh[m_cap]

                if kind == "plate" and n_holes >= 3:
                    ang = np.arctan2(yh_m, xh_m)
                    slot_r0 = r_out * 0.44
                    slot_r1 = r_out * 0.78
                    sector = (2.0 * math.pi) / n_holes
                    phase = np.abs(((ang + 0.35) % sector) - 0.5 * sector)
                    in_hole = (rr > slot_r0) & (rr < slot_r1) & (phase < sector * 0.27)
                    if np.any(in_hole):
                        idx_y, idx_x = np.where(m_cap)
                        m_cap[idx_y[in_hole], idx_x[in_hole]] = False
                        if not np.any(m_cap):
                            continue
                        rr = np.sqrt(r2[m_cap])
                        xh_m = xh[m_cap]
                        yh_m = yh[m_cap]

                c_arr = np.broadcast_to(np.array(base_rgb, dtype=np.float32), (rr.shape[0], 3)).copy()
                ao = np.ones_like(rr)
                nx = np.zeros_like(rr)
                ny = np.zeros_like(rr)
                nz = np.full_like(rr, nz_sign)

                if kind == "plate":
                    if p_idx >= 0 and specs[p_idx].hub_steel:
                        m_hub = rr < 42.0
                        if np.any(m_hub):
                            c_arr[m_hub] = np.array([178.0, 182.0, 188.0], dtype=np.float32)

                    in_recess = (rr > 44.0) & (rr < r_out * 0.84)
                    ao[in_recess] *= (1.0 - recess)
                    lip_band = np.abs(rr - r_out * 0.84) < 5.5
                    if np.any(lip_band):
                        rad_dir_x = xh_m[lip_band] / np.maximum(1.0, rr[lip_band])
                        rad_dir_y = yh_m[lip_band] / np.maximum(1.0, rr[lip_band])
                        nx[lip_band] = -0.45 * rad_dir_x
                        ny[lip_band] = -0.45 * rad_dir_y

                    ang = np.arctan2(yh_m, xh_m)
                    in_txt_r = (rr > r_out * 0.54) & (rr < r_out * 0.72)
                    txt_mask = in_txt_r & (np.abs(np.cos(ang)) > 0.82) & ((np.sin(rr * 0.85) * np.cos(ang * 14.0)) > 0.22)
                    if np.any(txt_mask):
                        c_arr[txt_mask] = np.clip(c_arr[txt_mask] * 0.35 + 152.0, 0, 242)

                    d_rim = r_out - rr
                    m_ch = d_rim < chamfer
                    if np.any(m_ch):
                        fc = 1.0 - d_rim[m_ch] / max(0.5, chamfer)
                        nx[m_ch] = 0.55 * fc * (xh_m[m_ch] / np.maximum(1.0, rr[m_ch]))
                        ny[m_ch] = 0.55 * fc * (yh_m[m_ch] / np.maximum(1.0, rr[m_ch]))
                        ao[m_ch] *= (1.0 - 0.30 * fc)

                    if nz_sign > 0 and p_idx < len(specs) - 1:
                        next_r = specs[p_idx + 1].radius_mm
                        cast_band = (rr >= next_r) & (rr < next_r + 16.0)
                        ao[cast_band] *= (0.46 + 0.54 * ((rr[cast_band] - next_r) / 16.0))

                n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
                t_best[m_cap] = t_cap[m_cap]
                col_best[m_cap] = c_arr
                nrm_best[m_cap] = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1)
                ao_best[m_cap] = ao
                sp_pow_best[m_cap] = s_pow
                sp_gain_best[m_cap] = s_gain
                is_rim_best[m_cap] = False
                hit_mask[m_cap] = True

        # --- Lighting, Fresnel Rim Sheen & Blinn-Phong Shading ---
        if np.any(hit_mask):
            N = nrm_best[hit_mask]
            V_dir = -D[hit_mask]

            L1 = np.array([float(rng.uniform(-0.45, 0.45)), float(rng.uniform(-0.95, -0.50)), float(rng.uniform(-0.4, 0.5))], dtype=np.float32)
            L1 /= np.linalg.norm(L1)
            L2 = np.array([float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.25, 0.35)), float(rng.uniform(0.25, 0.9)) * view_sign], dtype=np.float32)
            L2 /= np.linalg.norm(L2)

            ndotl1 = np.maximum(0.0, N @ L1)
            ndotl2 = np.maximum(0.0, N @ L2)
            ambient = float(rng.uniform(0.32, 0.50))
            diffuse = ambient + float(rng.uniform(0.48, 0.70)) * ndotl1 + float(rng.uniform(0.16, 0.30)) * ndotl2

            H1 = L1[None, :] + V_dir
            H1 /= np.maximum(1e-6, np.linalg.norm(H1, axis=-1, keepdims=True))
            ndoth1 = np.maximum(0.0, np.sum(N * H1, axis=-1))
            spec = sp_gain_best[hit_mask] * (ndoth1 ** sp_pow_best[hit_mask]) * 255.0

            # Grazing Fresnel sheen along cylindrical rubber/urethane rims (killed inside V-troughs by ao_v^2!)
            ndotv = np.clip(np.sum(N * V_dir, axis=-1), 0.0, 1.0)
            fresnel = ((1.0 - ndotv) ** 2.4) * is_rim_best[hit_mask].astype(np.float32) * float(rng.uniform(18.0, 42.0))

            ao_v = ao_best[hit_mask][:, None]
            shaded = col_best[hit_mask] * (diffuse[:, None] * ao_v) + ((spec[:, None] + fresnel[:, None]) * (ao_v ** 1.8))

            grain = rng.normal(0.0, float(rng.uniform(1.8, 4.8)), shaded.shape).astype(np.float32)
            roi_out = out_img[ry0:ry1, rx0:rx1]
            roi_out[hit_mask] = np.clip(shaded + grain, 0.0, 255.0)
            out_img[ry0:ry1, rx0:rx1] = roi_out
            seam_mask[ry0:ry1, rx0:rx1] = seam_roi

    # Camera ISP post-processing
    r_blur = rng.random()
    if r_blur < 0.34:
        ksz = int(rng.choice([3, 5]))
        out_img = cv2.GaussianBlur(out_img, (ksz, ksz), float(rng.uniform(0.45, 1.05)))
    elif r_blur < 0.48:
        k_len = 3
        kern = np.zeros((k_len, k_len), dtype=np.float32)
        kern[:, k_len // 2] = 1.0 / k_len
        out_img = cv2.filter2D(out_img, -1, kern)

    wb = np.array([rng.uniform(0.91, 1.10), rng.uniform(0.95, 1.05), rng.uniform(0.88, 1.10)], dtype=np.float32)
    gamma = float(rng.uniform(0.88, 1.12))
    out_img = np.clip(out_img * wb[None, None, :], 0.0, 255.0)
    out_img = 255.0 * ((out_img / 255.0) ** gamma)
    shot_noise = rng.normal(0.0, float(rng.uniform(1.2, 5.0)), out_img.shape).astype(np.float32)
    out_u8 = np.clip(out_img + shot_noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.78:
        q = int(rng.integers(68, 95))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out_u8 = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    kp_arr = np.array([K0, K1, K2, K3], dtype=np.float32)
    all_box_pts = np.vstack([bound_2d, kp_arr])
    bx0 = float(np.clip(all_box_pts[:, 0].min() - 4.0, 0, W - 2))
    by0 = float(np.clip(all_box_pts[:, 1].min() - 4.0, 0, H - 2))
    bx1 = float(np.clip(all_box_pts[:, 0].max() + 4.0, bx0 + 2, W))
    by1 = float(np.clip(all_box_pts[:, 1].max() + 4.0, by0 + 2, H))
    kps = [K0.tolist(), K1.tolist(), K2.tolist(), K3.tolist()]

    # 50% horizontal mirror so Stage 1 sees BOTH right-pointing AND left-pointing sleeves (e.g. left sleeve of barbell)!
    if rng.random() < 0.50:
        out_u8 = np.ascontiguousarray(out_u8[:, ::-1, :])
        seam_mask = np.ascontiguousarray(seam_mask[:, ::-1])
        bx0, bx1 = float(W - bx1), float(W - bx0)
        kps = [[float(W - kx), float(ky)] for (kx, ky) in kps]

    slots = [sp.cls_idx for sp in specs] + [0] * (MAX_SLOTS - len(specs))
    unit = specs[0].unit
    bar_w = 20.0 if unit == "kg" else 45.0
    per_side = sum(sp.weight for sp in specs)

    return {
        "image": out_u8,
        "seam_mask": seam_mask,
        "bbox_xyxy": [bx0, by0, bx1, by1],
        "keypoints": kps,
        "slots": slots,
        "num_plates": len(specs),
        "unit": unit,
        "bar_weight": bar_w,
        "per_side_weight": per_side,
        "total_load": bar_w + 2.0 * per_side,
        "sleeve_fill": float(stack_len_mm / SLEEVE_LEN_MM),
        "yaw_deg": yaw_deg,
        "view_sign": view_sign,
        "cam_cz": float(C[2]),
    }


def compute_rectification_matrix(
    k0: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    out_w: int = 384,
    out_h: int = 192,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Computes the isotropic similarity transform (`2x3` matrix) mapping ANY rotated, scaled barbell sleeve
    onto a canonical `384 x 192` horizontal metrology strip:
      - `K0` (inner collar anchor) lands at `(u0 = 96, v0 = 96)`
      - Sleeve vector `K2 - K0` points strictly rightward along `+u`
      - Full `225 mm` plate radius `||K3 - K0||` scales isotropically to `68 px` (`450 mm` diameter = `136 px` tall).
    """
    v_axis = np.asarray(k2, dtype=np.float64) - np.asarray(k0, dtype=np.float64)
    axis_len = float(np.hypot(v_axis[0], v_axis[1]))
    r_vec = np.asarray(k3, dtype=np.float64) - np.asarray(k0, dtype=np.float64)
    r_px = float(np.hypot(r_vec[0], r_vec[1]))

    if axis_len > 3.0:
        ux, uy = v_axis[0] / axis_len, v_axis[1] / axis_len
    elif r_px > 3.0:
        ux, uy = -r_vec[1] / r_px, r_vec[0] / r_px
    else:
        ux, uy = 1.0, 0.0

    # Ensure perpendicular basis `(vx, vy)` puts image-top (`K3`) toward `-v` (`v < 96`)
    vx, vy = -uy, ux
    if (vx * r_vec[0] + vy * r_vec[1]) > 0:
        vx, vy = -vx, -vy

    ref_r = max(12.0, r_px if r_px > 6.0 else axis_len * (225.0 / 415.0))
    scale = 68.0 / ref_r
    u0, v0 = 96.0, out_h * 0.5
    if axis_len * scale > (out_w - u0 - 20.0):
        scale = (out_w - u0 - 20.0) / max(1.0, axis_len)

    m00, m01 = scale * ux, scale * uy
    m10, m11 = scale * vx, scale * vy
    tx = u0 - (m00 * k0[0] + m01 * k0[1])
    ty = v0 - (m10 * k0[0] + m11 * k0[1])
    M = np.array([[m00, m01, tx], [m10, m11, ty]], dtype=np.float32)

    sin_yaw = float(np.clip((axis_len / max(1.0, ref_r)) * (225.0 / 415.0), 0.0, 1.0))
    return M, {
        "scale": float(scale),
        "u_k0": float(u0 / out_w),
        "u_k2": float((u0 + axis_len * scale) / out_w),
        "sin_yaw": sin_yaw,
    }


def rectify_sleeve_crop(
    image: np.ndarray,
    keypoints: List[List[float]],
    seam_mask: Optional[np.ndarray] = None,
    out_w: int = 384,
    out_h: int = 192,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Warps `image` into the canonical `384 x 192` Sleeve Metrology Strip and returns:
      - `crop_rgb` (`192 x 384 x 3` uint8)
      - `geom_vec` (`5` float32: `[u_k0, u_k1, u_k2, sin_yaw, f_sleeve_kp]`)
      - `warped_seam` (`24 x 96` float32 seam heatmap if `seam_mask` provided)
    """
    k0 = np.array(keypoints[0], dtype=np.float64)
    k1 = np.array(keypoints[1], dtype=np.float64)
    k2 = np.array(keypoints[2], dtype=np.float64)
    k3 = np.array(keypoints[3], dtype=np.float64)

    M, meta = compute_rectification_matrix(k0, k2, k3, out_w=out_w, out_h=out_h)
    crop = cv2.warpAffine(image, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    u_k1 = float((M[0, 0] * k1[0] + M[0, 1] * k1[1] + M[0, 2]) / out_w)
    denom = max(0.02, meta["u_k2"] - meta["u_k0"])
    f_sleeve = float(np.clip((u_k1 - meta["u_k0"]) / denom, 0.0, 1.15))

    geom_vec = np.array([
        meta["u_k0"],
        np.clip(u_k1, 0.0, 1.0),
        np.clip(meta["u_k2"], 0.0, 1.0),
        meta["sin_yaw"],
        f_sleeve,
    ], dtype=np.float32)

    warped_seam = None
    if seam_mask is not None:
        sm = cv2.warpAffine(seam_mask, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        warped_seam = cv2.resize(sm, (96, 24), interpolation=cv2.INTER_AREA)
        mx = float(warped_seam.max())
        if mx > 0.05:
            warped_seam = np.clip(warped_seam / mx, 0.0, 1.0)

    return crop, geom_vec, warped_seam


def generate_preview_sheet(out_path: str, seed: int = 42) -> None:
    """Renders a visual QA sheet of 8 diverse synthetic gym scenes + their rectified 384x192 strips."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(8):
        bg = render_gym_background(512, 512, rng, add_distractor_rack=True)
        unit, style, specs, _ = sample_realistic_stack(rng)
        res = render_3d_barbell_sleeve(bg, specs, rng)
        crop, geom, _ = rectify_sleeve_crop(res["image"], res["keypoints"], res["seam_mask"])

        vis = res["image"].copy()
        x0, y0, x1, y1 = [int(v) for v in res["bbox_xyxy"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (56, 189, 248), 2)
        kp_cols = [(255, 80, 80), (255, 210, 60), (80, 245, 140), (220, 120, 255)]
        for ki, (kx, ky) in enumerate(res["keypoints"]):
            cv2.circle(vis, (int(kx), int(ky)), 5, kp_cols[ki], -1)
        vis = cv2.resize(vis, (320, 320), interpolation=cv2.INTER_AREA)

        crop_vis = cv2.resize(crop, (320, 160))
        lbl = f"{res['total_load']:.0f}{unit} ({style[:14]}) fill={res['sleeve_fill']*100:.0f}%"
        cv2.putText(crop_vis, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1, cv2.LINE_AA)
        tile = np.vstack([vis, crop_vis])
        rows.append(tile)

    top_row = np.hstack(rows[:4])
    bot_row = np.hstack(rows[4:])
    grid = np.vstack([top_row, bot_row])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    preview_file = os.path.join(os.path.dirname(__file__), "preview", "synth_qa_grid.jpg")
    generate_preview_sheet(preview_file)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"Rendered 8 full 3D barbell scenes + rectified strips in {dt:.1f} ms ({dt/8:.1f} ms/scene) -> {preview_file}")
