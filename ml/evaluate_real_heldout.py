#!/usr/bin/env python3
"""
Strictly Held-Out Real-World Sim-to-Real Benchmark (`ml/evaluate_real_heldout.py`).

Evaluates the COMPLETE exported 2-stage ONNX pipeline (`models/sleeve_yolo11n_pose.onnx` ->
similarity rectification -> `models/plate_metrology_net.onnx` -> 415mm physics-constrained
beam consensus decoder) on 7 real unseen user gym photos & video clips (ZERO pixels from any
of these images/videos are ever used in training!):

  1. `user_210kg_conv`   : 210 kg (3x25 red + 1x20 black per side + 20 kg bar) — Screenshot_2026-12-10_at_10.42.24_AM.png Left A
  2. `user_190kg_sumo`   : 190 kg (3x25 red + 1x10 green per side + 20 kg bar) — Screenshot_2026-12-10_at_10.42.24_AM.png Right B
  3. `user_190kg_conv2`  : 190 kg (3x25 red + 1x10 green per side + 20 kg bar) — IMG_0403.png Left A
  4. `user_315lb_sumo`   : 315 lb / 142.9 kg (3x45 lb black Ivanko grip per side + 45 lb bar) — IMG_0487.png Top A
  5. `user_315lb_conv`   : 315 lb / 142.9 kg (3x45 lb black Ivanko grip per side + 45 lb bar) — IMG_0487.png Bottom B
  6. `bench_110kg_repA`  : 110 kg (1x25 red + 1x20 blue per side + 20 kg bar) — repA.mp4
  7. `bench_110kg_repB`  : 110 kg (1x25 red + 1x20 blue per side + 20 kg bar) — repB.mp4
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from synth_barbell import (
    PLATE_STYLES,
    SLOT_CLASSES,
    SLOT_UNIT,
    SLOT_WEIGHT_VALUE,
    rectify_sleeve_crop,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
PREVIEW_DIR = Path(__file__).resolve().parent / "preview"
LB_PER_KG = 2.20462262

# Canonical plate thickness fraction (width_mm / 415.0 mm) per (class_idx, is_thin_steel, is_black_bumper_lb)
BASE_THICKNESS_MM = [
    0.0,   # 0: EMPTY
    50.5,  # 1: KG_25_RED
    45.5,  # 2: KG_20_BLUE
    47.0,  # 3: KG_20_BLACK
    38.0,  # 4: KG_15_YELLOW
    30.5,  # 5: KG_10_GREEN
    28.0,  # 6: KG_10_BLACK
    21.5,  # 7: KG_5
    16.5,  # 8: KG_2_5
    13.0,  # 9: KG_1_25
    48.5,  # 10: LB_45 (slotted/urethane grip mean; 55.5mm if black_bumper_lb; 50mm if colored_bumper_lb)
    36.0,  # 11: LB_35
    31.0,  # 12: LB_25
    25.5,  # 13: LB_15
    21.0,  # 14: LB_10
    15.5,  # 15: LB_5
    12.0,  # 16: LB_2_5
]


def plate_thickness_frac(cls_idx: int, style_idx: int) -> float:
    if cls_idx == 0:
        return 0.0
    w = BASE_THICKNESS_MM[cls_idx]
    style = PLATE_STYLES[style_idx]
    if style == "calibrated_steel" and 1 <= cls_idx <= 6:
        w *= 0.50
    elif cls_idx == 10:  # LB_45
        if style == "black_bumper_lb":
            w = 55.5
        elif style == "colored_bumper_lb":
            w = 50.0
    return w / 415.0


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(1e-9, np.sum(e, axis=axis, keepdims=True))


def locate_sleeve_zoom_windows(frame_rgb: np.ndarray, m_map: Optional[np.ndarray] = None) -> List[Tuple[str, int, int, int, int]]:
    H, W, _ = frame_rgb.shape
    pw = 180
    ph = max(90, int(round((H / max(1, W)) * pw)))
    small = cv2.resize(frame_rgb, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = np.abs(np.diff(small, axis=1, prepend=small[:, :1])).sum(axis=2)
    gy = np.abs(np.diff(small, axis=0, prepend=small[:1, :])).sum(axis=2)
    sat = small.max(axis=2) - small.min(axis=2)
    energy = gx + gy + 1.05 * sat
    if m_map is not None:
        ms = cv2.resize(m_map, (pw, ph), interpolation=cv2.INTER_AREA)
        energy = energy * np.where(ms >= 0.12, 0.45 + 1.45 * ms, 0.12)

    y0 = max(2, int(0.10 * ph))
    y1 = min(ph - 3, int(0.75 * ph))
    win_x = max(5, int(0.08 * pw))
    win_y = max(5, int(0.07 * ph))

    def peak_in(xa: int, xb: int) -> Tuple[float, float]:
        best_s = -1.0
        bx, by = 0.5 * (xa + xb), 0.45 * ph
        for cy in range(y0, max(y0 + 1, y1), 3):
            for cx in range(xa, max(xa + 1, xb), 3):
                s = float(energy[max(0, cy - win_y):min(ph, cy + win_y), max(0, cx - win_x):min(pw, cx + win_x)].sum())
                if s > best_s:
                    best_s, bx, by = s, float(cx), float(cy)
        return (bx / pw) * W, (by / ph) * H

    p_left = peak_in(2, max(6, int(0.44 * pw)))
    p_center = peak_in(int(0.24 * pw), int(0.76 * pw))
    p_right = peak_in(min(pw - 7, int(0.56 * pw)), pw - 3)

    cw = max(96, min(int(W * 0.50), int(max(W * 0.42, H * 0.26))))
    ch = max(96, int(round(cw * 0.85)))
    out = []
    for idx, (px, py) in enumerate([p_left, p_center, p_right]):
        x = int(np.clip(round(px - cw * 0.5), 0, max(0, W - cw)))
        y = int(np.clip(round(py - ch * 0.5), 0, max(0, H - ch)))
        out.append((f"zoom_{idx}", x, y, min(W - x, cw), min(H - y, ch)))
    return out


def score_rectified_plate_crop(crop_rgb: np.ndarray) -> float:
    """
    Measures physical coaxial surface-of-revolution vertical mirror symmetry around `y = 96`,
    two-sided radial outer plate-rim contrast near `r = 68 px` (`y ≈ 28` AND `y ≈ 164` over `x ∈ [88..146]`),
    and two-sided protruding `50 mm` Olympic sleeve cylinder presence along `y ∈ [88, 104], x ∈ [142, 260]`.
    """
    full = crop_rgb.astype(np.float32) / 255.0
    band = full[:, 88:204, :]
    top = band[96 - 70:96 - 10, :, :]
    bot = band[96 + 10:96 + 70, :, :][::-1]
    sym = float(np.clip(1.0 - 2.1 * np.mean(np.abs(top - bot)), 0.0, 1.0))

    disc_top = band[34:62, :58, :].mean(axis=(0, 1))
    bg_top = band[2:16, :58, :].mean(axis=(0, 1))
    disc_bot = band[130:158, :58, :].mean(axis=(0, 1))
    bg_bot = band[176:190, :58, :].mean(axis=(0, 1))
    c_top = float(np.linalg.norm(disc_top - bg_top))
    c_bot = float(np.linalg.norm(disc_bot - bg_bot))

    gy = np.abs(np.diff(band[:, :64, :].mean(axis=2), axis=0))
    e_top = float(gy[20:38].max(axis=0).mean())
    e_bot = float(gy[152:172].max(axis=0).mean())
    s_top = 1.75 * c_top + 1.85 * e_top
    s_bot = 1.75 * c_bot + 1.85 * e_bot
    rim_ok = float(np.clip(0.75 * min(s_top, s_bot) + 0.25 * (0.5 * (s_top + s_bot)), 0.12, 1.18))

    # Protruding 50 mm Olympic sleeve cylinder centered at y in [88..104] must stand out from BOTH y in [60..76] AND y in [116..132]
    sl_mid = full[88:104, 142:260].mean(axis=0)
    sl_abv = full[60:76, 142:260].mean(axis=0)
    sl_blw = full[116:132, 142:260].mean(axis=0)
    sleeve_prot = float(np.mean(np.minimum(np.linalg.norm(sl_mid - sl_abv, axis=1), np.linalg.norm(sl_mid - sl_blw, axis=1))))
    sleeve_mult = float(np.clip((sleeve_prot - 0.09) / 0.16, 0.22, 1.18))

    return (sym ** 1.15) * rim_ok * sleeve_mult


def detect_sleeves_yolo_onnx(
    sess_yolo: ort.InferenceSession,
    frame_rgb: np.ndarray,
    secondary_rgb: Optional[np.ndarray] = None,
) -> List[Dict]:
    H, W, _ = frame_rgb.shape
    m_map = None
    if secondary_rgb is not None and secondary_rgb.shape == frame_rgb.shape:
        m_map = np.clip(np.abs(frame_rgb.astype(np.float32) - secondary_rgb.astype(np.float32)).mean(axis=2) / 28.0, 0.0, 1.0)

    windows = locate_sleeve_zoom_windows(frame_rgb, m_map) + [
        ("left_roi", 0, int(H * 0.02), int(W * 0.58), int(H * 0.82)),
        ("center_roi", int(W * 0.18), int(H * 0.02), int(W * 0.64), int(H * 0.82)),
        ("right_roi", int(W * 0.42), int(H * 0.02), W - int(W * 0.42), int(H * 0.82)),
        ("full", 0, 0, W, H),
    ]

    in_name = sess_yolo.get_inputs()[0].name
    raw_dets: List[Dict] = []

    for tag, wx, wy, ww, wh in windows:
        if ww < 32 or wh < 32:
            continue
        patch = frame_rgb[wy:wy + wh, wx:wx + ww]
        scale = min(320.0 / ww, 320.0 / wh)
        nw = max(1, int(round(ww * scale)))
        nh = max(1, int(round(wh * scale)))
        pad_x = (320 - nw) // 2
        pad_y = (320 - nh) // 2

        canvas = np.full((320, 320, 3), 34, dtype=np.uint8)
        resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        blob = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]
        pred = sess_yolo.run(None, {in_name: blob})[0][0]  # (17, 2100)

        confs = pred[4]
        keep = np.where(confs >= 0.28)[0]
        if keep.size == 0:
            continue

        order = keep[np.argsort(-confs[keep])][:10]
        for j in order:
            cx, cy, bw, bh = pred[0, j], pred[1, j], pred[2, j], pred[3, j]
            if tag.startswith("zoom_"):
                if (wx > 4 and cx < pad_x + 9) or (wx + ww < W - 4 and cx > pad_x + nw - 9):
                    continue
                if (wy > 4 and cy < pad_y + 9) or (wy + wh < H - 4 and cy > pad_y + nh - 9):
                    continue

            bx0 = wx + ((cx - 0.5 * bw) - pad_x) / scale
            by0 = wy + ((cy - 0.5 * bh) - pad_y) / scale
            bx1 = wx + ((cx + 0.5 * bw) - pad_x) / scale
            by1 = wy + ((cy + 0.5 * bh) - pad_y) / scale

            kps = []
            kp_confs = []
            for ki in range(4):
                kx = wx + (pred[5 + ki * 3, j] - pad_x) / scale
                ky = wy + (pred[6 + ki * 3, j] - pad_y) / scale
                kv = float(pred[7 + ki * 3, j])
                kps.append([float(kx), float(ky)])
                kp_confs.append(kv)

            if min(kp_confs[0], kp_confs[3]) < 0.50 or kp_confs[1] < 0.42:
                continue
            if kps[0][1] > 0.78 * H or kps[0][1] < 0.14 * H:
                continue

            k0, k1, k2, k3 = [np.array(p, dtype=np.float64) for p in kps]
            v_ax = k2 - k0
            v_st = k1 - k0
            v_rm = k3 - k0
            ax_l = float(np.hypot(v_ax[0], v_ax[1]))
            st_l = float(np.hypot(v_st[0], v_st[1]))
            r_px = float(np.hypot(v_rm[0], v_rm[1]))

            if r_px < max(10.0, 0.030 * min(H, W)) or r_px > 0.56 * max(H, W) or ax_l > 2.02 * r_px:
                continue
            if ax_l >= 0.18 * r_px:
                if abs(float(v_rm[0] * v_ax[0] + v_rm[1] * v_ax[1])) / max(1e-6, r_px * ax_l) > 0.64:
                    continue
                if abs(v_ax[1]) > 0.90 * max(1.0, abs(v_ax[0])):
                    continue

            inward_shaft = (k0[0] > 0.58 * W and v_ax[0] < -0.12 * r_px) or (k0[0] < 0.42 * W and v_ax[0] > 0.12 * r_px)
            if inward_shaft:
                # Inside-facing sleeve where K2 followed the inner bar shaft: reflect outward across K0
                k2_new = k0 - 0.58 * v_ax
                k1_new = k0 - 0.24 * v_ax
                kps = [k0.tolist(), k1_new.tolist(), k2_new.tolist(), k3.tolist()]
                outward_mult = 0.45
            else:
                if ax_l >= 0.18 * r_px and (float(v_st[0] * v_ax[0] + v_st[1] * v_ax[1]) < -0.08 * ax_l * r_px or st_l > 1.18 * ax_l):
                    continue
                outward_mult = 1.0

            crop_chk, geom_chk, _ = rectify_sleeve_crop(frame_rgb, kps, None, out_w=384, out_h=192)
            q_crop = score_rectified_plate_crop(crop_chk)
            if q_crop < 0.25:
                continue

            sin_yaw = float(geom_chk[3])
            edge_clip = 0.72 if (bx0 < 3.0 or bx1 > W - 3.0) else 1.0
            size_factor = min(1.16, 0.74 + 1.6 * (r_px / max(1.0, min(H, W))))
            mot_mult = 1.0
            if m_map is not None:
                me = float(m_map[max(0, int(by0)):min(H, int(by1)), max(0, int(bx0)):min(W, int(bx1))].mean()) if (by1 > by0 + 2 and bx1 > bx0 + 2) else 0.3
                mot_mult = (0.28 + 1.55 * (min(1.0, me) ** 1.35)) if me >= 0.12 else 0.14

            rank_score = float(confs[j]) * (q_crop ** 1.35) * outward_mult * mot_mult * (0.45 + 0.55 * sin_yaw) * edge_clip * size_factor

            raw_dets.append({
                "tag": tag,
                "conf": float(confs[j]),
                "rank_score": rank_score,
                "q_crop": q_crop,
                "outward_mult": outward_mult,
                "r_px": r_px,
                "sin_yaw": sin_yaw,
                "bbox": [float(bx0), float(by0), float(bx1), float(by1)],
                "keypoints": kps,
                "kp_confs": kp_confs,
            })

    raw_dets.sort(key=lambda d: d["rank_score"], reverse=True)
    final_dets: List[Dict] = []
    for d in raw_dets:
        ax0, ay0, ax1, ay1 = d["bbox"]
        a_area = max(1.0, (ax1 - ax0) * (ay1 - ay0))
        dup = False
        for f in final_dets:
            fx0, fy0, fx1, fy1 = f["bbox"]
            ix0, iy0 = max(ax0, fx0), max(ay0, fy0)
            ix1, iy1 = min(ax1, fx1), min(ay1, fy1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            f_area = max(1.0, (fx1 - fx0) * (fy1 - fy0))
            iou = inter / (a_area + f_area - inter + 1e-6)
            r_est = max(16.0, f["r_px"], d["r_px"])
            hub_dist = math.hypot(d["keypoints"][0][0] - f["keypoints"][0][0], d["keypoints"][0][1] - f["keypoints"][0][1])
            if iou > 0.38 or hub_dist < 0.75 * r_est:
                dup = True
                break
        if not dup:
            final_dets.append(d)

    if not final_dets:
        return []

    primary = final_dets[0]
    p_k0 = primary["keypoints"][0]
    p_vx = primary["keypoints"][2][0] - p_k0[0]
    p_vy = primary["keypoints"][2][1] - p_k0[1]
    p_ax = math.hypot(p_vx, p_vy)
    p_r = primary["r_px"]
    bux, buy = (p_vx / p_ax, p_vy / p_ax) if p_ax > 4.0 else ((1.0 if p_k0[0] > 0.5 * W else -1.0), 0.0)

    partners = []
    for d in final_dets[1:]:
        if d["q_crop"] < 0.40:
            continue
        d_k0 = d["keypoints"][0]
        d_dx = d["keypoints"][2][0] - d_k0[0]
        sep_x = abs(d_k0[0] - p_k0[0])
        dx = d_k0[0] - p_k0[0]
        dy = d_k0[1] - p_k0[1]
        along = dx * bux + dy * buy
        perp = abs(-dx * buy + dy * bux)
        r_ratio = max(p_r, d["r_px"]) / max(1.0, min(p_r, d["r_px"]))
        if sep_x < 0.22 * W or along > -1.2 * p_r or perp > 0.55 * max(p_r, d["r_px"]):
            continue
        if r_ratio > 1.75 or p_vx * d_dx > 0:
            continue
        partners.append(d)

    return [primary] + partners[:1]


def decode_consensus_load(views: List[Dict]) -> Optional[Dict]:
    """
    Jointly decodes 1..4 sleeve views (Left & Right sleeves across stationary frames) using
    observability-weighted probabilities + 415 mm Olympic sleeve thickness & count physics.
    """
    if not views:
        return None

    weights = np.array([v["obs_weight"] for v in views], dtype=np.float64)
    weights /= np.maximum(1e-9, weights.sum())

    slot_probs = sum(w * v["slot_probs"] for w, v in zip(weights, views))   # (8, 17)
    unit_probs = sum(w * v["unit_probs"] for w, v in zip(weights, views))   # (2,)
    style_probs = sum(w * v["style_probs"] for w, v in zip(weights, views)) # (6,)
    f_sleeve = float(sum(w * v["sleeve_fill"] for w, v in zip(weights, views)))
    est_count = float(sum(w * v["plate_count"] for w, v in zip(weights, views)))

    is_lb = bool(unit_probs[1] > unit_probs[0])
    unit = "lb" if is_lb else "kg"
    allowed = [0] + (list(range(10, 17)) if is_lb else list(range(1, 10)))

    valid_styles = [3, 4, 5] if is_lb else [0, 1, 2]
    best_style = max(valid_styles, key=lambda si: float(style_probs[si]))

    beam: List[Tuple[float, List[int], float]] = [(0.0, [], 1e9)]
    for slot_i in range(8):
        next_beam = []
        p_row = np.clip(slot_probs[slot_i], 1e-6, 1.0)
        top_c = sorted(allowed, key=lambda c: float(p_row[c]), reverse=True)[:5]
        for lp, seq, last_w in beam:
            already_empty = len(seq) > 0 and seq[-1] == 0
            for c in top_c:
                if already_empty and c != 0:
                    continue
                w_val = SLOT_WEIGHT_VALUE[c]
                if c != 0 and w_val > last_w + 1e-3:
                    continue
                next_beam.append((lp + math.log(float(p_row[c])), seq + [c], w_val if c != 0 else 0.0))
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:24]

    best_score = -1e18
    best_seq: List[int] = []
    for lp, seq, _ in beam:
        non_empty = [c for c in seq if c != 0]
        if not non_empty:
            continue
        exp_fill = 0.0
        base_w = SLOT_WEIGHT_VALUE[non_empty[0]]
        sub_counts: Dict[float, int] = {}
        non_canon_pen = 0.0
        for c in non_empty:
            exp_fill += plate_thickness_frac(c, best_style)
            wv = SLOT_WEIGHT_VALUE[c]
            if wv < base_w - 1e-3:
                nxt = sub_counts.get(wv, 0) + 1
                sub_counts[wv] = nxt
                if nxt >= 2 and (wv * nxt >= base_w - 5.1):
                    non_canon_pen += 0.65
        fill_err = exp_fill - f_sleeve
        cnt_err = len(non_empty) - est_count
        phys_score = lp - 28.0 * (fill_err ** 2) - 1.15 * (cnt_err ** 2) - non_canon_pen
        if phys_score > best_score:
            best_score = phys_score
            best_seq = non_empty

    if not best_seq:
        return None

    plates_per_side: List[Dict] = []
    for c in best_seq:
        w_val = SLOT_WEIGHT_VALUE[c]
        if plates_per_side and abs(plates_per_side[-1]["weight"] - w_val) < 1e-4:
            plates_per_side[-1]["count"] += 1
        else:
            plates_per_side.append({"weight": w_val, "count": 1, "cls": SLOT_CLASSES[c]})

    bar_w = 45.0 if is_lb else 20.0
    per_side = sum(p["weight"] * p["count"] for p in plates_per_side)
    total = bar_w + 2.0 * per_side
    kg = total if unit == "kg" else (total / LB_PER_KG)

    slot_conf = float(np.mean([slot_probs[i, best_seq[i]] for i in range(len(best_seq))]))
    exp_fill = sum(plate_thickness_frac(c, best_style) for c in best_seq)
    fill_agree = max(0.0, 1.0 - abs(exp_fill - f_sleeve) * 3.0)
    conf = float(np.clip(0.55 * slot_conf + 0.25 * float(unit_probs.max()) + 0.20 * fill_agree, 0.25, 0.98))

    fmt = lambda v: f"{int(v)}" if abs(v - round(v)) < 1e-3 else f"{v:.2f}".rstrip("0").rstrip(".")
    bd = " + ".join(f"{p['count']}×{fmt(p['weight'])}" for p in plates_per_side)
    summary = f"{bd} per side + {fmt(bar_w)} bar"

    return {
        "unit": unit,
        "total": total,
        "kg": kg,
        "barWeight": bar_w,
        "platesPerSide": plates_per_side,
        "plateStyle": PLATE_STYLES[best_style],
        "sleeveFillPct": round(f_sleeve * 100.0, 1),
        "confidence": round(conf, 3),
        "summary": summary,
    }


def predict_frame_load_onnx(
    sess_yolo: ort.InferenceSession,
    sess_plate: ort.InferenceSession,
    frame_rgb: np.ndarray,
    secondary_rgb: Optional[np.ndarray] = None,
) -> Tuple[Optional[Dict], List[Dict]]:
    views = []
    for idx_j, (prim, sec, w_boost) in enumerate([(frame_rgb, secondary_rgb, 1.0)] + ([(secondary_rgb, frame_rgb, 0.92)] if secondary_rgb is not None else [])):
        if idx_j > 0 and views:
            break
        dets = detect_sleeves_yolo_onnx(sess_yolo, prim, sec)
        for d in dets:
            crop, geom, _ = rectify_sleeve_crop(prim, d["keypoints"], None, out_w=384, out_h=192)
            img_blob = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]
            geom_blob = geom[None, :]
            s_log, u_log, st_log, met, seam = sess_plate.run(
                None,
                {"image": img_blob, "geom": geom_blob},
            )
            slot_probs = softmax(s_log[0], axis=-1)
            slot1_plate_cert = float(np.max(slot_probs[0, 1:]))
            sin_yaw = float(geom[3])
            obs_w = d["rank_score"] * (0.25 + 0.75 * sin_yaw) * ((0.12 + 0.88 * slot1_plate_cert) ** 1.5) * w_boost
            f_vis = float(met[0, 0])

            views.append({
                "det": d,
                "crop": crop,
                "geom": geom,
                "obs_weight": obs_w,
                "slot_probs": slot_probs,
                "unit_probs": softmax(u_log[0], axis=-1),
                "style_probs": softmax(st_log[0], axis=-1),
                "sleeve_fill": f_vis,
                "plate_count": float(met[0, 1]),
            })

    return decode_consensus_load(views), views


def load_heldout_cases() -> List[Dict]:
    cases = []
    p_210_190 = Path("/home/antigravity/upload/0354b62c-c17d-4508-a330-4aa3a25e430f/Screenshot_2026-12-10_at_10.42.24_AM.png")
    if p_210_190.exists():
        im = cv2.cvtColor(cv2.imread(str(p_210_190)), cv2.COLOR_BGR2RGB)
        H, W, _ = im.shape
        pane_a = im[int(H * 0.16):int(H * 0.79), int(W * 0.195):int(W * 0.495)]
        pane_b = im[int(H * 0.16):int(H * 0.79), int(W * 0.498):int(W * 0.800)]
        cases.append({"id": "user_210kg_conv", "img": pane_a, "sec": None, "gt_total": 210.0, "gt_unit": "kg", "gt_kg": 210.0})
        cases.append({"id": "user_190kg_sumo", "img": pane_b, "sec": None, "gt_total": 190.0, "gt_unit": "kg", "gt_kg": 190.0})

    p_0403 = Path("/home/antigravity/upload/IMG_0403.png")
    if p_0403.exists():
        im = cv2.cvtColor(cv2.imread(str(p_0403)), cv2.COLOR_BGR2RGB)
        H, W, _ = im.shape
        pane_a = im[int(H * 0.13):int(H * 0.69), int(W * 0.01):int(W * 0.495)]
        cases.append({"id": "user_190kg_conv2", "img": pane_a, "sec": None, "gt_total": 190.0, "gt_unit": "kg", "gt_kg": 190.0})

    p_0487 = Path("/home/antigravity/upload/d5aefe31-e9db-4894-913c-f5b25bdce816/IMG_0487.png")
    if p_0487.exists():
        im = cv2.cvtColor(cv2.imread(str(p_0487)), cv2.COLOR_BGR2RGB)
        H, W, _ = im.shape
        pane_top = im[int(H * 0.105):int(H * 0.370), int(W * 0.01):int(W * 0.99)]
        pane_bot = im[int(H * 0.380):int(H * 0.642), int(W * 0.01):int(W * 0.99)]
        cases.append({"id": "user_315lb_sumo", "img": pane_top, "sec": None, "gt_total": 315.0, "gt_unit": "lb", "gt_kg": 315.0 / LB_PER_KG})
        cases.append({"id": "user_315lb_conv", "img": pane_bot, "sec": None, "gt_total": 315.0, "gt_unit": "lb", "gt_kg": 315.0 / LB_PER_KG})

    clips_dir = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/401a45df-8859-4529-b653-d694b4a5fcde/scratch/clips")
    for cid, fname, t_top, t_bot in [("bench_110kg_repA", "repA.mp4", 3.90, 2.35), ("bench_110kg_repB", "repB.mp4", 4.25, 2.50)]:
        vp = clips_dir / fname
        if vp.exists():
            cap = cv2.VideoCapture(str(vp))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_top * fps))
            ok1, bgr1 = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_bot * fps))
            ok2, bgr2 = cap.read()
            cap.release()
            if ok1 and bgr1 is not None:
                rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
                rgb2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB) if (ok2 and bgr2 is not None) else None
                cases.append({"id": cid, "img": rgb1, "sec": rgb2, "gt_total": 110.0, "gt_unit": "kg", "gt_kg": 110.0})

    return cases


def main() -> None:
    yolo_path = MODELS_DIR / "sleeve_yolo11n_pose.onnx"
    plate_path = MODELS_DIR / "plate_metrology_net.onnx"
    sess_yolo = ort.InferenceSession(str(yolo_path), providers=["CPUExecutionProvider"])
    sess_plate = ort.InferenceSession(str(plate_path), providers=["CPUExecutionProvider"])

    cases = load_heldout_cases()
    print(f"\n==================== HELD-OUT REAL GYM ONNX BENCHMARK ({len(cases)} cases) ====================")
    vis_rows = []
    kg_errors = []
    exact_hits = 0

    for c in cases:
        t0 = time.perf_counter()
        res, views = predict_frame_load_onnx(sess_yolo, sess_plate, c["img"], c.get("sec"))
        ms = (time.perf_counter() - t0) * 1000.0

        if res is None:
            print(f"  [MISS] {c['id']:18s} | GT={c['gt_total']:.0f} {c['gt_unit']} | Pred=None ({ms:.1f} ms)")
            continue

        err_kg = abs(res["kg"] - c["gt_kg"])
        kg_errors.append(err_kg)
        is_exact = err_kg <= 2.6
        if is_exact:
            exact_hits += 1

        tag = "PASS" if is_exact else "DIFF"
        print(
            f"  [{tag}] {c['id']:18s} | GT={c['gt_total']:5.0f} {c['gt_unit']} ({c['gt_kg']:5.1f} kg) "
            f"| Pred={res['total']:5.0f} {res['unit']} ({res['kg']:5.1f} kg, err={err_kg:4.1f} kg) "
            f"| {res['summary']} | fill={res['sleeveFillPct']}% conf={res['confidence']:.2f} ({ms:.1f} ms)"
        )

        # Save visual debug tile
        dbg = c["img"].copy()
        for v in views:
            bx0, by0, bx1, by1 = [int(z) for z in v["det"]["bbox"]]
            cv2.rectangle(dbg, (bx0, by0), (bx1, by1), (56, 189, 248), 2)
            for ki, (kx, ky) in enumerate(v["det"]["keypoints"]):
                cols = [(255, 80, 80), (255, 210, 60), (80, 245, 140), (220, 120, 255)]
                cv2.circle(dbg, (int(kx), int(ky)), 5, cols[ki], -1)
        h_t = 240
        w_t = int(round(dbg.shape[1] * (h_t / dbg.shape[0])))
        dbg_rs = cv2.resize(dbg, (w_t, h_t))
        crop_panel = cv2.resize(views[0]["crop"], (360, h_t)) if views else np.zeros((h_t, 360, 3), dtype=np.uint8)
        cv2.putText(crop_panel, f"{c['id']}: {res['total']:.0f}{res['unit']} ({res['summary']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)
        vis_rows.append((dbg_rs, crop_panel))

    if kg_errors:
        print(f"-----------------------------------------------------------------------------------------")
        print(f"Held-Out Real Accuracy: {exact_hits}/{len(cases)} exact | Mean Absolute Error = {np.mean(kg_errors):.2f} kg")

    if vis_rows:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        max_w = max(a.shape[1] + b.shape[1] for a, b in vis_rows)
        canvas = np.zeros((len(vis_rows) * 240, max_w, 3), dtype=np.uint8)
        for idx, (a, b) in enumerate(vis_rows):
            row = np.hstack([a, b])
            canvas[idx * 240:(idx + 1) * 240, :row.shape[1]] = row
        out_p = PREVIEW_DIR / "heldout_real_predictions.jpg"
        cv2.imwrite(str(out_p), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"Saved held-out visual QA sheet -> {out_p}")


if __name__ == "__main__":
    main()
