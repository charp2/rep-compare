#!/usr/bin/env python3
"""
Stage 1 Training & ONNX Export: Lifted Barbell Sleeve & 4-Keypoint Pose Detector (`YOLOv11n-pose`).

Trains Ultralytics `yolo11n-pose.pt` at `320x320` on domain-randomized 3D barbell sleeve scenes
(plus pure negative gym-rack backgrounds so static weight horns/plate trees are ignored) to predict:
  - `bbox`: Sleeve + loaded plate stack bounding box
  - `K0`: Inner collar flange center (`z = 0 mm` on sleeve axis)
  - `K1`: Outer plate stack face center (`z = L_stack mm` on sleeve axis)
  - `K2`: Outer Olympic sleeve tip center (`z = 415 mm` on sleeve axis)
  - `K3`: Perpendicular `225 mm` full-plate radius anchor at `z = 0 mm`

Exports `models/sleeve_yolo11n_pose.onnx` with FP16-compressed weight initializers (`Cast -> FP32`)
for ~5.6 MB download size and 100% universal `onnxruntime-web` WebGPU & WASM SIMD compatibility.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from ultralytics import YOLO

from synth_barbell import render_3d_barbell_sleeve, render_gym_background, sample_realistic_stack

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data" / "yolo_sleeve"
RUNS_DIR = Path(__file__).resolve().parent / "runs"
MODELS_DIR = ROOT_DIR / "models"


def build_yolo_pose_dataset(n_train: int = 900, n_val: int = 160, imgsz: int = 320, seed: int = 101) -> Path:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    for split in ("train", "val"):
        (DATA_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for split, count, split_seed in (("train", n_train, seed), ("val", n_val, seed + 9999)):
        rng = np.random.default_rng(split_seed)
        for idx in range(count):
            img_path = DATA_DIR / "images" / split / f"{split}_{idx:05d}.jpg"
            lbl_path = DATA_DIR / "labels" / split / f"{split}_{idx:05d}.txt"

            # 22% pure negative hard-distractor scenes (standing lifters, supine bench sweatpants, ceiling LEDs, squat racks)
            if rng.random() < 0.22:
                bg = render_gym_background(imgsz, imgsz, rng, add_distractor_rack=True)
                shirt_col = tuple(np.clip(rng.uniform(22, 135, 3), 18, 185).tolist())
                pants_col = tuple(np.clip(rng.uniform(14, 52, 3), 12, 70).tolist())
                skin_col = tuple(np.clip([rng.uniform(145, 218), rng.uniform(108, 175), rng.uniform(82, 145)], 40, 240).tolist())
                cx_h = int(rng.uniform(0.25 * imgsz, 0.75 * imgsz))
                cy_h = int(rng.uniform(0.35 * imgsz, 0.68 * imgsz))
                if rng.random() < 0.5:
                    # Supine bench + bent black sweatpants legs without barbell
                    cv2.rectangle(bg, (cx_h - 90, cy_h + 18), (cx_h + 90, cy_h + 36), (34.0, 36.0, 40.0), -1)
                    cv2.ellipse(bg, (cx_h - 15, cy_h + 6), (56, 22), 0, 0, 360, shirt_col, -1)
                    cv2.line(bg, (cx_h + 10, cy_h + 10), (cx_h + 52, cy_h - 16), pants_col, 30)
                    cv2.line(bg, (cx_h + 52, cy_h - 16), (cx_h + 68, min(imgsz - 2, cy_h + 75)), pants_col, 24)
                else:
                    # Standing t-shirt torso + arms + dark pants without barbell
                    cv2.ellipse(bg, (cx_h, cy_h), (38, 62), 0, 0, 360, shirt_col, -1)
                    cv2.circle(bg, (cx_h, max(12, cy_h - 76)), 16, skin_col, -1)
                    cv2.line(bg, (cx_h - 32, cy_h - 38), (cx_h - 44, cy_h + 44), skin_col, 13)
                    cv2.line(bg, (cx_h + 32, cy_h - 38), (cx_h + 44, cy_h + 44), skin_col, 13)
                    cv2.line(bg, (cx_h - 18, cy_h + 50), (cx_h - 24, imgsz - 2), pants_col, 22)
                    cv2.line(bg, (cx_h + 18, cy_h + 50), (cx_h + 24, imgsz - 2), pants_col, 22)
                cv2.imwrite(str(img_path), cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                lbl_path.write_text("", encoding="utf-8")
                continue

            # Render across both close-up zooms AND distant full-body bench/deadlift camera distances (680..3350 mm)
            render_sz = 448
            bg = render_gym_background(render_sz, render_sz, rng, add_distractor_rack=True)
            _, _, specs, _ = sample_realistic_stack(rng)
            res = render_3d_barbell_sleeve(bg, specs, rng)

            img = cv2.resize(res["image"], (imgsz, imgsz), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            bx0, by0, bx1, by1 = [v / render_sz for v in res["bbox_xyxy"]]
            cx = np.clip(0.5 * (bx0 + bx1), 0.001, 0.999)
            cy = np.clip(0.5 * (by0 + by1), 0.001, 0.999)
            bw = np.clip(bx1 - bx0, 0.01, 0.998)
            bh = np.clip(by1 - by0, 0.01, 0.998)

            kp_tokens = []
            for kx, ky in res["keypoints"]:
                nx = kx / render_sz
                ny = ky / render_sz
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    kp_tokens.append(f"{nx:.6f} {ny:.6f} 2")
                else:
                    # Clamped slightly inside border with occluded flag v=1
                    kp_tokens.append(f"{np.clip(nx, 0.0, 1.0):.6f} {np.clip(ny, 0.0, 1.0):.6f} 1")

            line = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} " + " ".join(kp_tokens) + "\n"
            lbl_path.write_text(line, encoding="utf-8")

    yaml_path = DATA_DIR / "sleeve_pose.yaml"
    yaml_path.write_text(
        f"path: {DATA_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"kpt_shape: [4, 3]\n"
        f"flip_idx: [0, 1, 2, 3]\n"
        f"names:\n"
        f"  0: barbell_sleeve\n",
        encoding="utf-8",
    )
    dt = time.perf_counter() - t0
    print(f"[Stage 1] Generated {n_train} train + {n_val} val 3D scenes in {dt:.1f}s -> {yaml_path}")
    return yaml_path


def compress_onnx_weights_fp16_cast(src_onnx: Path, dst_onnx: Path) -> None:
    """
    Compresses large float32 weight tensors (>= 512 elements) to float16 initializers followed by
    `Cast(to=FLOAT)` nodes. Cuts file size by ~50% while keeping 100% FP32 graph execution so every
    browser (Safari iOS WASM, Chrome WebGPU, Firefox WASM SIMD) runs natively with zero fp16 ops issues.
    """
    model = onnx.load(str(src_onnx))
    graph = model.graph

    new_inits = []
    cast_nodes = []
    init_names_used = set()
    for node in graph.node:
        for inp in node.input:
            init_names_used.add(inp)

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 512 and init.name in init_names_used:
                fp16_name = init.name + "_fp16_init"
                arr16 = arr.astype(np.float16)
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        name=init.name + "_cast_fp32",
                        to=TensorProto.FLOAT,
                    )
                )
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    old_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + old_nodes)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-val", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=6)
    parser.add_argument("--weights", type=str, default="yolo11n-pose.pt")
    parser.add_argument("--reuse-data", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 2))
    yaml_existing = DATA_DIR / "sleeve_pose.yaml"
    if args.reuse_data and yaml_existing.exists():
        yaml_path = yaml_existing
        print(f"[Stage 1] Reusing existing dataset at {yaml_path}")
    else:
        yaml_path = build_yolo_pose_dataset(args.n_train, args.n_val, imgsz=args.imgsz)

    model = YOLO(args.weights)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        workers=0,
        freeze=args.freeze,
        project=str(RUNS_DIR),
        name="sleeve_yolo11n_pose",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=2.2e-3,
        lrf=0.08,
        cos_lr=True,
        mosaic=0.0,
        close_mosaic=0,
        degrees=0.0,
        translate=0.04,
        scale=0.12,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.30,
        hsv_v=0.25,
        pose=14.0,
        verbose=True,
    )

    best_pt = RUNS_DIR / "sleeve_yolo11n_pose" / "weights" / "best.pt"
    export_model = YOLO(str(best_pt))
    exported_str = export_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=False, dynamic=False)
    exported_path = Path(exported_str)

    final_onnx = MODELS_DIR / "sleeve_yolo11n_pose.onnx"
    compress_onnx_weights_fp16_cast(exported_path, final_onnx)

    # Verify ONNX Runtime execution & latency
    sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    dummy = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(np.float32)
    _ = sess.run(None, {sess.get_inputs()[0].name: dummy})
    t0 = time.perf_counter()
    for _ in range(10):
        out = sess.run(None, {sess.get_inputs()[0].name: dummy})
    ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    sz_mb = final_onnx.stat().st_size / (1024 * 1024)
    print(f"[Stage 1] Exported {final_onnx} ({sz_mb:.2f} MB), output shape={out[0].shape}, ORT latency={ms:.1f} ms")


if __name__ == "__main__":
    main()
