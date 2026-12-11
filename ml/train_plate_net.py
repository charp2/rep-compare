#!/usr/bin/env python3
"""
Stage 2 Training & ONNX Export: `SleeveMetrologyNet` (`models/plate_metrology_net.onnx`).

Physically-Anchored Sim-to-Real Architecture (`v2`):
  - Undistorted ImageNet-pretrained `MobileNetV3-Small` multi-scale features (`stride 8` 24x48 +
    `stride 16` upsampled to 24x48, early conv filters frozen) + High-Resolution Bevel-Seam Stem.
  - 5-Band Physical Olympic Annulus Stratigraphy (`ring_450`, `ring_340`, `ring_210`, `ring_hub`,
    and `bg_outer` background reference) pooled across both deep features AND raw normalized RGB
    opponent chromaticity (`R, G, B, R-G, B-0.5*(R+G), chroma`, plus background-subtracted disc
    presence `ring_450 - bg_outer` and `ring_340 - bg_outer`) for zero sim-to-real color drift.
  - 1D Multi-Scale Dilated Residual Axial Encoder (`48` axial columns) + Axial Self-Attention
    predicting refined stack boundaries `[u_start, u_end]`, `415 mm` `sleeve_fill`, `plate_count`,
    per-column stack occupancy, `unit` (`kg` vs `lb`), and `plate_style`.
  - Differentiable Physical Stack-Slice Gaussian RoI Decoder anchoring the 8 ordered inner->outer
    plate slots directly to `[u_start, u_end] / N_hat` so homogeneous query collapse is impossible.

Inputs (100% standard Conv/AvgPool/Resize/MatMul/Softmax ONNX opset 17 for WebGPU & WASM SIMD):
  - `image`: `[B, 3, 192, 384]` float32 RGB in `[0, 1]`
  - `geom`:  `[B, 5]` float32 `[u_k0, u_k1, u_k2, sin_yaw, f_sleeve_kp]`

Outputs:
  - `slot_logits`:  `[B, 8, 17]` ordered inner->outer plate classes (`SLOT_CLASSES`)
  - `unit_logits`:  `[B, 2]` (`0 = kg`, `1 = lb`)
  - `style_logits`: `[B, 6]` (`PLATE_STYLES`)
  - `metrology`:    `[B, 2]` (`[refined_sleeve_fill, predicted_plate_count]`)
  - `seam_map`:     `[B, 1, 24, 48]` bevel seam groove probability map
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from synth_barbell import (
    MAX_SLOTS,
    PLATE_STYLES,
    SLOT_CLASSES,
    SLOT_WEIGHT_VALUE,
    STYLE_TO_IDX,
    compute_rectification_matrix,
    rectify_sleeve_crop,
    render_3d_barbell_sleeve,
    render_gym_background,
    sample_realistic_stack,
)
from train_yolo_sleeve import compress_onnx_weights_fp16_cast

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


class DilatedAxialBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class AxialSelfAttention(nn.Module):
    def __init__(self, d_model: int = 192, nhead: int = 6, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        ao, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(ao)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class SleeveMetrologyNet(nn.Module):
    def __init__(self, num_classes: int = len(SLOT_CLASSES), num_styles: int = len(PLATE_STYLES), d_model: int = 192):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        sobel_x = torch.tensor([[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]], dtype=torch.float32).view(1, 1, 3, 3)
        lap_x = torch.tensor([[[0.0, 0.0, 0.0], [-1.0, 2.0, -1.0], [0.0, 0.0, 0.0]]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("edge_kernels", torch.cat([sobel_x, lap_x, sobel_y], dim=0))

        # Fixed normalized 96-column stride-4 axial grid [1, 1, 96] (4 px/col!) and slot index grid [1, 8, 1]
        x_cols = (torch.arange(96, dtype=torch.float32) + 0.5) / 96.0
        self.register_buffer("x_grid", x_cols.view(1, 1, 96))
        slot_idx = torch.arange(MAX_SLOTS, dtype=torch.float32).view(1, MAX_SLOTS, 1)
        self.register_buffer("slot_idx", slot_idx)

        # Undistorted ImageNet-pretrained MobileNetV3-Small up to stride 8 (24x48) and stride 16 (12x24)
        # Keep frozen in eval() mode so real-world ImageNet filters & BatchNorm stats transfer cleanly without synthetic drift!
        mb = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.stem_s8 = nn.Sequential(*list(mb.features[:4]))   # [B, 24, 24, 48]
        self.mid_s16 = nn.Sequential(*list(mb.features[4:9]))  # [B, 48, 12, 24]
        for p in self.stem_s8.parameters():
            p.requires_grad = False
        for p in self.mid_s16.parameters():
            p.requires_grad = False
        self.stem_s8.eval()
        self.mid_s16.eval()

        # High-Res Stride-4 Bevel-Seam & Rim Stem: full-res 192x384 Sobel/Laplacian peaks max-pooled to 24x96 (4 px/col!)
        self.seam_stem = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )  # [B, 32, 24, 96]

        self.s8_fuse = nn.Sequential(
            nn.Conv2d(24 + 48 + 32, 80, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
        )  # [B, 80, 24, 96]

        self.seam_head = nn.Sequential(
            nn.Conv2d(80, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )  # [B, 1, 24, 96]

        # 6 radial bands * 80 deep ch = 480 + raw chroma bands (6*6 + 3*6 = 54) + seam(3) + coord/geom(8) = 545
        raw_col_dim = 54 + 3
        self.raw_col_dim = raw_col_dim
        self.axial_in = nn.Sequential(
            nn.Conv1d(80 * 6 + raw_col_dim + 8, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.axial_conv = nn.Sequential(
            DilatedAxialBlock(d_model, dilation=1),
            DilatedAxialBlock(d_model, dilation=2),
            DilatedAxialBlock(d_model, dilation=4),
            DilatedAxialBlock(d_model, dilation=8),
        )
        self.axial_attn = AxialSelfAttention(d_model=d_model, nhead=6)

        # Per-column 2-channel segmentation head: [0] plate-stack occupancy, [1] bare 50mm Olympic sleeve occupancy [B, 2, 96]
        self.occ_head = nn.Conv1d(d_model, 2, kernel_size=1)

        # Global metrology & visual [u_start, u_end, u_tip] span regression head
        g_in_dim = d_model * 3 + 96 * 2 + 96 + 5
        self.global_mlp = nn.Sequential(
            nn.Linear(g_in_dim, 256),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(256, 192),
            nn.GELU(),
        )
        self.unit_head = nn.Linear(192, 2)
        self.style_head = nn.Linear(192, num_styles)
        # Visual axial landmarks: [du_start_raw, u_plate_span_raw, u_rem_sleeve_raw]
        self.span_head = nn.Linear(192, 3)
        # Learned 3D pinhole perspective-corrected [sleeve_fill, plate_count] head (inverts 0.5x ultra-wide foreshortening!)
        self.met_refine_head = nn.Sequential(
            nn.Linear(192 + 5, 96),
            nn.GELU(),
            nn.Linear(96, 2),
        )
        self.slot_offset_head = nn.Linear(192, MAX_SLOTS)

        # Per-slot classifier initialized from localized Gaussian slice RoIs, then refined via Cross-Attention over all 96 axial columns!
        slot_feat_dim = d_model * 2 + (raw_col_dim + 2) * 2 + 7
        self.slot_proj = nn.Sequential(
            nn.Linear(slot_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.slot_cross_norm = nn.LayerNorm(d_model)
        self.slot_cross_attn = nn.MultiheadAttention(d_model, 6, dropout=0.08, batch_first=True)
        self.slot_refine = AxialSelfAttention(d_model=d_model, nhead=6)
        self.slot_cls_head = nn.Linear(d_model, num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.stem_s8.eval()
        self.mid_s16.eval()
        return self

    def forward(self, image: torch.Tensor, geom: torch.Tensor, return_aux: bool = False, precomputed_mb=None):
        B = image.shape[0]
        # Zero out Stage 1 u_k1 (geom[:,1]), u_k2 (geom[:,2]), and f_sleeve_kp (geom[:,4]) shortcut leakage so
        # [u_start, u_end, u_tip], sleeve_fill, and plate_count are measured 100% visually from the rectified strip!
        z_col = geom[:, 0:1] * 0.0
        geom_clean = torch.cat([geom[:, 0:1], z_col, z_col, geom[:, 3:4], z_col], dim=-1)

        if precomputed_mb is not None:
            f_s8_raw, f_s16, seam_in = precomputed_mb
            raw_rgb = seam_in[:, 0:3]
        else:
            x_norm = (image - self.mean) / self.std
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
            edges = F.conv2d(gray, self.edge_kernels, padding=1)                          # [B, 3, 192, 384]
            edge_max = F.max_pool2d(torch.abs(edges), kernel_size=(8, 4), stride=(8, 4))  # [B, 3, 24, 96]
            edge_avg = F.avg_pool2d(edges, kernel_size=(8, 4), stride=(8, 4))             # [B, 3, 24, 96]
            raw_rgb = F.avg_pool2d(image, kernel_size=(8, 4), stride=(8, 4))              # [B, 3, 24, 96]
            seam_in = torch.cat([raw_rgb, edge_max, edge_avg], dim=1)                     # [B, 9, 24, 96]
            f_s8_raw = self.stem_s8(x_norm)                                               # [B, 24, 24, 48]
            f_s16 = self.mid_s16(f_s8_raw)                                                # [B, 48, 12, 24]

        f_s8 = F.interpolate(f_s8_raw, size=(24, 96), mode="bilinear", align_corners=False)
        f_s16_up = F.interpolate(f_s16, size=(24, 96), mode="bilinear", align_corners=False)
        f_edge = self.seam_stem(seam_in)                                  # [B, 32, 24, 96]

        s8 = self.s8_fuse(torch.cat([f_s8, f_s16_up, f_edge], dim=1))     # [B, 80, 24, 96]
        seam_logits = self.seam_head(s8)                                  # [B, 1, 24, 96]
        seam_prob = torch.sigmoid(seam_logits)

        # Raw normalized opponent chromaticity at stride-(8,4) (24 x 96) for sim-to-real color invariance
        r_c, g_c, b_c = raw_rgb[:, 0:1], raw_rgb[:, 1:2], raw_rgb[:, 2:3]
        rg_opp = r_c - g_c
        by_opp = b_c - 0.5 * (r_c + g_c)
        sat_c = torch.amax(raw_rgb, dim=1, keepdim=True) - torch.amin(raw_rgb, dim=1, keepdim=True)
        raw_ch = torch.cat([raw_rgb, rg_opp, by_opp, sat_c], dim=1)       # [B, 6, 24, 96]

        # 6 Non-Overlapping Physical Olympic Radius Bands
        def pool_rings(feat: torch.Tensor):
            bg_out = 0.5 * (feat[:, :, 0:2, :].mean(dim=2) + feat[:, :, 22:24, :].mean(dim=2))
            r_pole = 0.5 * (feat[:, :, 3:5, :].mean(dim=2) + feat[:, :, 19:21, :].mean(dim=2))
            r_450 = 0.5 * (feat[:, :, 5:7, :].mean(dim=2) + feat[:, :, 17:19, :].mean(dim=2))
            r_340 = 0.5 * (feat[:, :, 7:9, :].mean(dim=2) + feat[:, :, 15:17, :].mean(dim=2))
            r_210 = 0.5 * (feat[:, :, 9:11, :].mean(dim=2) + feat[:, :, 13:15, :].mean(dim=2))
            r_hub = feat[:, :, 11:13, :].mean(dim=2)
            return bg_out, r_pole, r_450, r_340, r_210, r_hub

        s_bg, s_pole, s_450, s_340, s_210, s_hub = pool_rings(s8)
        c_bg, c_pole, c_450, c_340, c_210, c_hub = pool_rings(raw_ch)
        c_diff_pole = c_pole - c_bg
        c_diff_450 = c_450 - c_bg
        c_diff_340 = c_340 - c_bg

        seam_pole = 0.5 * (seam_prob[:, 0, 3:5, :].amax(dim=1, keepdim=True) + seam_prob[:, 0, 19:21, :].amax(dim=1, keepdim=True))
        seam_max = seam_prob[:, 0, 3:21, :].amax(dim=1, keepdim=True)     # [B, 1, 96]
        seam_mean = seam_prob[:, 0, 3:21, :].mean(dim=1, keepdim=True)    # [B, 1, 96]

        raw_col = torch.cat([
            c_bg, c_pole, c_450, c_340, c_210, c_hub,
            c_diff_pole, c_diff_450, c_diff_340,
            seam_pole, seam_max, seam_mean,
        ], dim=1)                                                         # [B, 57, 96]

        xg = self.x_grid.expand(B, 1, 96)
        dx_k0 = xg - geom_clean[:, 0:1].unsqueeze(-1)
        sin_yaw_col = geom_clean[:, 3:4].unsqueeze(-1).expand(B, 1, 96)
        geom_rep = geom_clean.unsqueeze(-1).expand(B, 5, 96)

        ax_cat = torch.cat([s_bg, s_pole, s_450, s_340, s_210, s_hub, raw_col, xg, dx_k0, sin_yaw_col, geom_rep], dim=1)
        ax_f = self.axial_conv(self.axial_in(ax_cat))                     # [B, 192, 96]
        tokens = self.axial_attn(ax_f.transpose(1, 2))                    # [B, 96, 192]
        tok_t = tokens.transpose(1, 2)                                    # [B, 192, 96]

        occ_logits = self.occ_head(tok_t)                                 # [B, 2, 96] ([0]=plates, [1]=bare_sleeve)
        occ_prob = torch.sigmoid(occ_logits)                              # [B, 2, 96]
        plate_occ = occ_prob[:, 0:1, :]
        occ_w = plate_occ / (plate_occ.sum(dim=-1, keepdim=True) + 1e-4)
        occ_pool = (tokens * occ_w.transpose(1, 2)).sum(dim=1)

        g_in = torch.cat([
            tokens.mean(dim=1),
            tokens.amax(dim=1),
            occ_pool,
            occ_prob[:, 0, :],
            occ_prob[:, 1, :],
            seam_max.squeeze(1),
            geom_clean,
        ], dim=-1)
        g_feat = self.global_mlp(g_in)                                    # [B, 192]

        unit_logits = self.unit_head(g_feat)                              # [B, 2]
        style_logits = self.style_head(g_feat)                            # [B, 6]
        sp_raw = self.span_head(g_feat)                                   # [B, 3]

        u_start = torch.clamp(geom_clean[:, 0:1] + 0.30 * torch.tanh(sp_raw[:, 0:1]), 0.03, 0.58)
        u_plate_span = torch.clamp(F.softplus(sp_raw[:, 1:2]) * 0.25 + 0.020, 0.020, 0.72)
        u_end = torch.clamp(u_start + u_plate_span, 0.08, 0.92)
        u_rem_sleeve = torch.clamp(F.softplus(sp_raw[:, 2:3]) * 0.25 + 0.008, 0.008, 0.72)
        u_tip = torch.clamp(u_end + u_rem_sleeve, 0.10, 0.98)

        # Apparent 2D pixel ratio + global sleeve taper features -> perspective-corrected 3D 415mm sleeve_fill & plate_count!
        geom_fill_2d = torch.clamp((u_end - u_start) / torch.clamp(u_tip - u_start, min=0.05), 0.02, 1.05)
        met_raw = self.met_refine_head(torch.cat([g_feat, u_start, u_end, u_tip, geom_fill_2d, geom_clean[:, 3:4]], dim=-1))
        sleeve_fill = torch.sigmoid(met_raw[:, 0:1]) * 1.05
        plate_count = F.softplus(met_raw[:, 1:2] + 1.2) + 0.35
        metrology = torch.cat([sleeve_fill, plate_count], dim=-1)

        n_eff = torch.clamp(plate_count, 1.15, 7.8).unsqueeze(1)          # [B, 1, 1]
        u_st3 = u_start.unsqueeze(1)                                      # [B, 1, 1]
        u_sp3 = (u_end - u_start).unsqueeze(1)                            # [B, 1, 1]
        step_u = u_sp3 / n_eff                                            # [B, 1, 1]
        res_off = 0.08 * u_sp3 * torch.tanh(self.slot_offset_head(g_feat)).unsqueeze(-1)  # [B, 8, 1]

        s_idx = self.slot_idx.expand(B, -1, -1)                           # [B, 8, 1]
        c_s = u_st3 + (s_idx + 0.5) * step_u + res_off                    # [B, 8, 1]
        sig_narrow = torch.clamp(0.36 * step_u, min=0.009, max=0.11)
        sig_wide = torch.clamp(0.76 * step_u, min=0.020, max=0.20)

        dist2 = (xg - c_s) ** 2                                           # [B, 8, 96]
        w_narrow = F.softmax(-0.5 * dist2 / (sig_narrow ** 2), dim=-1)    # [B, 8, 96]
        w_wide = F.softmax(-0.5 * dist2 / (sig_wide ** 2), dim=-1)        # [B, 8, 96]

        raw_plus_occ = torch.cat([raw_col, occ_prob], dim=1).transpose(1, 2)  # [B, 96, 59]
        tok_n = torch.bmm(w_narrow, tokens)                               # [B, 8, 192]
        tok_w = torch.bmm(w_wide, tokens)                                 # [B, 8, 192]
        raw_n = torch.bmm(w_narrow, raw_plus_occ)                         # [B, 8, 59]
        raw_w = torch.bmm(w_wide, raw_plus_occ)                           # [B, 8, 59]

        rem_plates = n_eff - (s_idx + 0.5)                                # [B, 8, 1]
        in_stack_gate = torch.sigmoid(2.4 * rem_plates)
        rel_pos = (s_idx + 0.5) / n_eff
        fill_rep = sleeve_fill.unsqueeze(1).expand(B, MAX_SLOTS, 1)
        cnt_rep = (plate_count / 8.0).unsqueeze(1).expand(B, MAX_SLOTS, 1)
        u_prob_rep = F.softmax(unit_logits, dim=-1).unsqueeze(1).expand(B, MAX_SLOTS, 2)

        slot_ind = torch.cat([s_idx / 7.0, rem_plates / 3.0, in_stack_gate, rel_pos, fill_rep, cnt_rep, u_prob_rep[:, :, 1:2]], dim=-1)
        slot_h = self.slot_proj(torch.cat([tok_n, tok_w, raw_n, raw_w, slot_ind], dim=-1))
        # Residual Cross-Attention over all 96 axial columns lets slots inspect full-ellipse crescents & ultra-wide stacks!
        ca_out, _ = self.slot_cross_attn(self.slot_cross_norm(slot_h), tokens, tokens, need_weights=False)
        slot_h = slot_h + 0.45 * ca_out
        slot_h = self.slot_refine(slot_h)
        slot_logits = self.slot_cls_head(slot_h)                          # [B, 8, 17]

        if return_aux:
            return slot_logits, unit_logits, style_logits, metrology, seam_prob, occ_logits, torch.cat([u_start, u_end, u_tip], dim=-1)
        return slot_logits, unit_logits, style_logits, metrology, seam_prob


def render_rectified_sample(seed_val: int, augment_kp_jitter: bool = True) -> Dict:
    rng = np.random.default_rng(seed_val)
    sz = 384 if rng.random() < 0.80 else 320
    bg = render_gym_background(sz, sz, rng, add_distractor_rack=True)
    unit, style, specs, _ = sample_realistic_stack(rng)
    view_sign = 1 if rng.random() < 0.68 else -1
    res = render_3d_barbell_sleeve(bg, specs, rng, dist_mm=None, view_sign=view_sign)

    kps_true = np.array(res["keypoints"], dtype=np.float64)
    kps = kps_true.copy()
    if augment_kp_jitter:
        r_scale = max(12.0, float(np.linalg.norm(kps[3] - kps[0])))
        jitter_sd = r_scale * float(rng.uniform(0.015, 0.075))
        k2_scale = float(rng.uniform(0.58, 1.44))
        kps[2] = kps_true[0] + k2_scale * (kps_true[2] - kps_true[0])
        is_outside_in = float(res.get("cam_cz", 200.0 if view_sign == 1 else -200.0)) > 95.0
        if is_outside_in and rng.random() < 0.78:
            shift_frac = float(rng.uniform(-0.15, 0.88))
            kps[0] = kps_true[0] + shift_frac * (kps_true[1] - kps_true[0])
        elif rng.random() < 0.72:
            shift_frac = float(rng.uniform(-1.35, 0.35))
            kps[0] = kps_true[0] + shift_frac * (kps_true[1] - kps_true[0])
        kps = kps + rng.normal(0.0, jitter_sd, kps.shape)

    M, _ = compute_rectification_matrix(kps[0], kps[2], kps[3], out_w=384, out_h=192)
    u_true_0 = float((M[0, 0] * kps_true[0, 0] + M[0, 1] * kps_true[0, 1] + M[0, 2]) / 384.0)
    u_true_1 = float((M[0, 0] * kps_true[1, 0] + M[0, 1] * kps_true[1, 1] + M[0, 2]) / 384.0)
    u_true_2 = float((M[0, 0] * kps_true[2, 0] + M[0, 1] * kps_true[2, 1] + M[0, 2]) / 384.0)
    u_st_gt = float(np.clip(min(u_true_0, u_true_1), 0.03, 0.88))
    u_en_gt = float(np.clip(max(u_true_0 + 0.020, u_true_1), u_st_gt + 0.020, 0.92))
    u_tip_gt = float(np.clip(max(u_en_gt + 0.010, u_true_2), u_en_gt + 0.010, 0.98))

    crop, geom, seam = rectify_sleeve_crop(res["image"], kps.tolist(), res["seam_mask"], out_w=384, out_h=192)
    if augment_kp_jitter and rng.random() < 0.34:
        k = 3 if rng.random() < 0.7 else 5
        crop = cv2.GaussianBlur(crop, (k, k), 0)
    if augment_kp_jitter and rng.random() < 0.22:
        rx = int(rng.integers(16, 340))
        rw = int(rng.integers(6, 22))
        ry = int(rng.integers(0, 140))
        rh = int(rng.integers(20, 75))
        crop[ry:ry + rh, rx:rx + rw, :] = rng.integers(20, 215, (1, 1, 3), dtype=np.uint8)

    x_cols = (np.arange(96, dtype=np.float32) + 0.5) / 96.0
    plate_occ_gt = ((x_cols >= u_st_gt - 0.008) & (x_cols <= u_en_gt + 0.008)).astype(np.float32)
    sleeve_occ_gt = ((x_cols > u_en_gt) & (x_cols <= u_tip_gt + 0.008)).astype(np.float32)
    occ_gt = np.stack([plate_occ_gt, sleeve_occ_gt], axis=0)

    return {
        "crop": crop,
        "geom": geom,
        "seam": seam if seam is not None else np.zeros((24, 96), dtype=np.float32),
        "occ": occ_gt,
        "span": np.array([u_st_gt, u_en_gt, u_tip_gt], dtype=np.float32),
        "slots": np.array(res["slots"], dtype=np.int64),
        "unit_idx": 0 if unit == "kg" else 1,
        "style_idx": STYLE_TO_IDX[style],
        "sleeve_fill": np.float32(res["sleeve_fill"]),
        "num_plates": np.float32(res["num_plates"]),
        "total_load": np.float32(res["total_load"]),
    }


class PreRenderedSleeveDataset(Dataset):
    def __init__(self, n_samples: int, base_seed: int, model: SleeveMetrologyNet, is_train: bool = True):
        self.is_train = is_train
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        cache_p = CKPT_DIR / f"stage2_v7_ds_{n_samples}_{base_seed}.pt"
        if cache_p.exists():
            t0 = time.perf_counter()
            self.samples = torch.load(cache_p, map_location="cpu", weights_only=False)
            print(f"[Stage 2] Loaded cached {n_samples} {'train' if is_train else 'val'} strips from {cache_p.name} in {time.perf_counter()-t0:.2f}s", flush=True)
            return

        self.samples: List[Dict] = []
        t0 = time.perf_counter()
        for i in range(n_samples):
            self.samples.append(render_rectified_sample(base_seed + i, augment_kp_jitter=is_train))
        dt = time.perf_counter() - t0
        print(f"[Stage 2] Rendered {n_samples} {'train' if is_train else 'val'} rectified strips in {dt:.1f}s ({dt*1000/max(1,n_samples):.1f} ms/strip)", flush=True)

        t1 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            for b0 in range(0, n_samples, 48):
                batch_samples = self.samples[b0:b0 + 48]
                imgs = np.stack([s["crop"].astype(np.float32).transpose(2, 0, 1) / 255.0 for s in batch_samples], axis=0)
                x_t = torch.from_numpy(imgs)
                x_norm = (x_t - model.mean) / model.std
                gray = 0.299 * x_t[:, 0:1] + 0.587 * x_t[:, 1:2] + 0.114 * x_t[:, 2:3]
                edges = F.conv2d(gray, model.edge_kernels, padding=1)
                edge_max = F.max_pool2d(torch.abs(edges), kernel_size=(8, 4), stride=(8, 4))
                edge_avg = F.avg_pool2d(edges, kernel_size=(8, 4), stride=(8, 4))
                raw_rgb = F.avg_pool2d(x_t, kernel_size=(8, 4), stride=(8, 4))
                seam_in = torch.cat([raw_rgb, edge_max, edge_avg], dim=1).to(torch.float16)
                fs8 = model.stem_s8(x_norm).to(torch.float16)
                fs16 = model.mid_s16(fs8.float()).to(torch.float16)
                for k_i, s in enumerate(batch_samples):
                    s["fs8"] = fs8[k_i]
                    s["fs16"] = fs16[k_i]
                    s["seam_in"] = seam_in[k_i]
                    del s["crop"]
        torch.save(self.samples, cache_p)
        print(f"[Stage 2] Cached frozen features -> {cache_p.name} in {time.perf_counter()-t1:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        seam_in = s["seam_in"].float().clone()
        geom = s["geom"].copy()

        if self.is_train:
            gain = torch.from_numpy(np.random.uniform(0.82, 1.18, (3, 1, 1)).astype(np.float32))
            bias = torch.from_numpy(np.random.uniform(-0.06, 0.06, (3, 1, 1)).astype(np.float32))
            seam_in[0:3] = torch.clamp(seam_in[0:3] * gain + bias, 0.0, 1.0)
            eg = float(np.random.uniform(0.82, 1.20))
            seam_in[3:9] = seam_in[3:9] * eg

        return (
            s["fs8"].float(),
            s["fs16"].float(),
            seam_in,
            torch.from_numpy(geom),
            torch.from_numpy(s["slots"]),
            torch.tensor(s["unit_idx"], dtype=torch.long),
            torch.tensor(s["style_idx"], dtype=torch.long),
            torch.tensor([s["sleeve_fill"], s["num_plates"]], dtype=torch.float32),
            torch.from_numpy(s["seam"][None, :, :]),
            torch.from_numpy(s["occ"]),
            torch.from_numpy(s["span"]),
            torch.tensor(s["total_load"], dtype=torch.float32),
        )


def compute_decoded_load(slot_logits: torch.Tensor, unit_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    pred_unit = unit_logits.argmax(dim=-1)
    probs = F.softmax(slot_logits, dim=-1)
    B = slot_logits.shape[0]
    pred_totals = []
    for b in range(B):
        is_lb = int(pred_unit[b].item()) == 1
        allowed = [0] + (list(range(10, 17)) if is_lb else list(range(1, 10)))
        sub_p = probs[b][:, allowed]
        chosen = [allowed[int(k)] for k in sub_p.argmax(dim=-1).tolist()]
        per_side = 0.0
        for cls_i in chosen:
            if cls_i == 0:
                break
            per_side += SLOT_WEIGHT_VALUE[cls_i]
        bar = 45.0 if is_lb else 20.0
        pred_totals.append(bar + 2.0 * per_side)
    return torch.tensor(pred_totals, dtype=torch.float32), pred_unit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-val", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--seed", type=int, default=200_000)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    n_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    torch.set_num_threads(max(1, n_cpus))
    torch.manual_seed(42)
    np.random.seed(42)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CKPT_DIR / "plate_metrology_best.pt"
    model = SleeveMetrologyNet()
    if args.resume and Path(args.resume).exists():
        model.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True))
        print(f"[Stage 2] Resumed weights from {args.resume}", flush=True)

    if not args.export_only:
        train_ds = PreRenderedSleeveDataset(args.n_train, base_seed=args.seed, model=model, is_train=True)
        val_ds = PreRenderedSleeveDataset(args.n_val, base_seed=900_000, model=model, is_train=False)

        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1.5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=6e-5)

        def eval_val():
            model.eval()
            v_slot = v_unit = v_exact = v_w1 = v_cnt = v_mae = 0.0
            n_tot = 0
            with torch.no_grad():
                for fs8_t, fs16_t, seam_in_t, geom_t, slots_t, unit_t, style_t, met_t, seam_t, occ_t, span_t, load_t in val_loader:
                    s_log, u_log, _, met_pred, _ = model(fs8_t, geom_t, precomputed_mb=(fs8_t, fs16_t, seam_in_t))
                    pred_Loads, pred_u = compute_decoded_load(s_log, u_log)
                    b_sz = fs8_t.shape[0]
                    n_tot += b_sz
                    v_slot += float((s_log.argmax(dim=-1) == slots_t).float().mean().item()) * b_sz
                    v_unit += float((pred_u == unit_t).float().sum().item())
                    v_cnt += float(torch.abs(met_pred[:, 1] - met_t[:, 1]).sum().item())
                    err = torch.abs(pred_Loads - load_t)
                    same_u = (pred_u == unit_t).float()
                    v_exact += float(((err < 1.0) * same_u).sum().item())
                    tol = torch.where(unit_t == 0, torch.tensor(10.5), torch.tensor(20.5))
                    v_w1 += float(((err <= tol) * same_u).sum().item())
                    v_mae += float(err.sum().item())
            d = max(1, n_tot)
            ex_p, w1_p, sl_p, un_p = 100.0 * v_exact / d, 100.0 * v_w1 / d, 100.0 * v_slot / d, 100.0 * v_unit / d
            sc = ex_p + 0.35 * w1_p + 0.20 * sl_p
            return sc, ex_p, w1_p, sl_p, un_p, v_cnt / d, v_mae / d

        best_score = -1.0
        if args.resume and Path(args.resume).exists():
            best_score, ex0, w10, sl0, _, _, mae0 = eval_val()
            torch.save(model.state_dict(), best_ckpt)
            print(f"[Stage 2] Baseline resumed val score={best_score:.2f} (exact={ex0:.1f}%, ±1chip={w10:.1f}%, slot={sl0:.1f}%, MAE={mae0:.1f})", flush=True)

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tr_loss = 0.0
            for fs8_t, fs16_t, seam_in_t, geom_t, slots_t, unit_t, style_t, met_t, seam_t, occ_t, span_t, _ in train_loader:
                optimizer.zero_grad(set_to_none=True)
                s_log, u_log, st_log, met_pred, seam_pred, occ_log, span_pred = model(
                    fs8_t, geom_t, return_aux=True, precomputed_mb=(fs8_t, fs16_t, seam_in_t)
                )

                loss_slots = F.cross_entropy(s_log.reshape(-1, len(SLOT_CLASSES)), slots_t.reshape(-1), label_smoothing=0.02)
                loss_unit = F.cross_entropy(u_log, unit_t)
                loss_style = F.cross_entropy(st_log, style_t)
                loss_fill = F.smooth_l1_loss(met_pred[:, 0], met_t[:, 0], beta=0.035) * 4.5
                loss_cnt = F.smooth_l1_loss(met_pred[:, 1], met_t[:, 1], beta=0.25) * 1.15
                loss_span = F.smooth_l1_loss(span_pred, span_t, beta=0.03) * 4.0
                loss_occ = F.binary_cross_entropy_with_logits(occ_log, occ_t) * 1.2
                seam_w = 1.0 + 5.0 * seam_t
                loss_seam = (seam_w * ((seam_pred - seam_t) ** 2)).mean() * 2.0

                loss = loss_slots + 0.65 * loss_unit + 0.35 * loss_style + loss_fill + loss_cnt + loss_span + loss_occ + loss_seam
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 2.5)
                optimizer.step()
                tr_loss += float(loss.item())

            scheduler.step()
            score, exact_pct, within1_pct, slot_pct, unit_pct, cnt_mae, mae = eval_val()
            dt = time.perf_counter() - t0
            print(
                f"[Stage 2] Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | loss={tr_loss/len(train_loader):.3f} "
                f"| slotAcc={slot_pct:.1f}% unitAcc={unit_pct:.1f}% cntMAE={cnt_mae:.2f} exactLoad={exact_pct:.1f}% ±1chip={within1_pct:.1f}% MAE={mae:.1f}",
                flush=True,
            )

            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=True))
    model.eval()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw_onnx = CKPT_DIR / "plate_metrology_raw.onnx"
    final_onnx = MODELS_DIR / "plate_metrology_net.onnx"

    dummy_img = torch.rand(1, 3, 192, 384, dtype=torch.float32)
    dummy_geom = torch.tensor([[0.24, 0.42, 0.68, 0.65, 0.41]], dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_img, dummy_geom),
        str(raw_onnx),
        input_names=["image", "geom"],
        output_names=["slot_logits", "unit_logits", "style_logits", "metrology", "seam_map"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    compress_onnx_weights_fp16_cast(raw_onnx, final_onnx)

    sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    ort_inputs = {"image": dummy_img.numpy(), "geom": dummy_geom.numpy()}
    with torch.no_grad():
        pt_outs = model(dummy_img, dummy_geom)
    ort_outs = sess.run(None, ort_inputs)
    max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_outs, ort_outs))

    t0 = time.perf_counter()
    for _ in range(15):
        outs = sess.run(None, ort_inputs)
    ms = ((time.perf_counter() - t0) / 15.0) * 1000.0
    sz_mb = final_onnx.stat().st_size / (1024 * 1024)
    print(f"[Stage 2] Exported {final_onnx} ({sz_mb:.2f} MB), max_diff={max_diff:.5f}, shapes={[o.shape for o in outs]}, ORT latency={ms:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
