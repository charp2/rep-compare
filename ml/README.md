# RepCompare On-Device Barbell Load ML Pipeline (`YOLOv11n-pose` + `SleeveMetrologyNet` → `onnxruntime-web`)

This directory contains the reproducible **3D Sim-to-Real Synthetic Generator**, **2-Stage Neural Training & FP16-Compressed ONNX Export Pipeline**, **Real-World Held-Out Benchmark**, and **Telemetry Active-Learning Flywheel** powering zero-key, local `<35 ms` barbell weight estimation in [`localLoad.js`](../localLoad.js).

## Architecture

1. **Stage 1 — Lifted Barbell Sleeve & 4-Keypoint Pose Detector ([`train_yolo_sleeve.py`](./train_yolo_sleeve.py) → `models/sleeve_yolo11n_pose.onnx`):**
   - Fine-tunes `YOLOv11n-pose` (`320×320`) with early COCO-pretrained conv layers frozen (`--freeze 6`) so real-world edge/specular filters transfer cleanly without overfitting to synthetic textures.
   - Detects the lifted barbell sleeve bounding box (fused at runtime with temporal motion `|lockout - rest|` and 3D BlazePose wrist height so static background squat-rack pegs & floor plate trees are ignored) and predicts 4 projective 3D keypoints:
     - `K0`: Inner collar flange center (`z = 0 mm` on sleeve axis)
     - `K1`: Outer plate stack face center (`z = L_stack mm` on sleeve axis)
     - `K2`: Outer Olympic sleeve tip center (`z = 415 mm` on sleeve axis)
     - `K3`: Perpendicular `225 mm` full-plate rim radius anchor at `z = 0 mm`
   - Under projective geometry along the sleeve, `||K1 - K0|| / ||K2 - K0|| ≈ L_stack / 415 mm` gives a camera-distance- and camera-yaw-invariant physical sleeve-fill ruler.

2. **Stage 2 — Similarity-Rectified Axial Plate-Stack & Seam Network ([`train_plate_net.py`](./train_plate_net.py) → `models/plate_metrology_net.onnx`):**
   - Uses `(K0, K2, K3)` to similarity-warp Left and Right sleeves (handling both left-pointing and right-pointing sleeves) into canonical horizontal `384×192` metrology strips (`450 mm` plate diameter = `136 px` tall, `K0` at `u0 = 96 px`).
   - Combines frozen ImageNet-pretrained `MobileNetV3-Small` multi-scale features (locked in `eval()` mode for zero synthetic BatchNorm drift) with a High-Resolution Stride-4 Sobel/Laplacian Bevel-Seam Stem (`96` axial columns = `4 px/col`), 6-Band Non-Overlapping Olympic Annulus Pooling (including North/South pole-isolated `185..225 mm` `r_pole` where front-face ellipse overhang `cos(yaw)` vanishes), Raw Opponent Chromaticity & Background-Subtracted Disc Contrast, Projective `(u_end - u_start) / (u_k2 - u_start)` `415 mm` Sleeve-Fill Regression, and a Differentiable Stack-Slice Gaussian RoI Decoder.
   - Decodes Left + Right sleeves across stationary `lockout` & `rest` stills jointly via a monotonic beam search constrained by `415 mm` Olympic sleeve thickness physics.

## Commands

```bash
# 1. Render visual QA sheet of 3D ray-cast barbell scenes + rectified strips
PYTHONPATH=ml python ml/synth_barbell.py

# 2. Train Stage 1 YOLOv11n-pose & export FP16-compressed ONNX (~5.2 MB)
PYTHONPATH=ml python ml/train_yolo_sleeve.py --n-train 640 --n-val 96 --epochs 12 --imgsz 320 --freeze 6

# 3. Train Stage 2 SleeveMetrologyNet & export FP16-compressed ONNX (~3.6 MB)
PYTHONPATH=ml python ml/train_plate_net.py --n-train 1600 --n-val 256 --epochs 18 --batch 32 --lr 1.8e-3

# 4. Evaluate full end-to-end ONNX pipeline on strictly held-out real gym photos & videos
PYTHONPATH=ml python ml/evaluate_real_heldout.py

# 5. Pull user-verified loads from charp2/rep-compare-telemetry for active-learning fine-tuning
node scripts/evals.mjs pull
PYTHONPATH=ml python ml/ingest_telemetry.py
```
