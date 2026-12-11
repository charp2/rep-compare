#!/usr/bin/env python3
"""
Telemetry Active-Learning Flywheel Ingest (`ml/ingest_telemetry.py`).

Scans `.eval-cache/telemetry/` (pulled from private repo `charp2/rep-compare-telemetry` via
`node scripts/evals.mjs pull`) for runs where the lifter verified or manually entered a barbell
load (`load.source == "manual"` or high-confidence flagged/verified runs with `plateSheet` /
`storyboard` imagery), extracts the 1:1 sleeve crops + ground-truth weight labels into
`ml/data/real_verified/manifest.json`, ready for sim+real fine-tuning in `train_plate_net.py`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
TELEMETRY_CACHE = ROOT_DIR / ".eval-cache" / "telemetry"
OUT_DIR = Path(__file__).resolve().parent / "data" / "real_verified"


def ingest_verified_loads() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TELEMETRY_CACHE.exists():
        print(f"[Telemetry Flywheel] No local cache at {TELEMETRY_CACHE}. Run `node scripts/evals.mjs pull` first.")
        return 0

    manifest: List[Dict] = []
    for trace_file in sorted(TELEMETRY_CACHE.glob("**/trace.json")) + sorted(TELEMETRY_CACHE.glob("rc_*.json")):
        try:
            trace = json.loads(trace_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        run_id = trace.get("runId") or trace_file.stem
        for slot in ("clipA", "clipB"):
            clip = trace.get(slot) or {}
            ld = clip.get("load") or {}
            if ld.get("source") != "manual" and not (trace.get("flag") and ld.get("kg")):
                continue
            kg = float(ld.get("kg") or 0.0)
            unit = ld.get("unit") or "kg"
            if kg <= 15.0:
                continue

            # Save associated plate metrology sheet or storyboard if embedded
            b64 = clip.get("plateSheetJpegBase64") or clip.get("storyboardJpegBase64")
            img_out = None
            if isinstance(b64, str) and len(b64) > 200:
                raw = base64.b64decode(b64.split(",")[-1])
                arr = np.frombuffer(raw, dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is not None:
                    img_name = f"{run_id}_{slot}.jpg"
                    cv2.imwrite(str(OUT_DIR / img_name), im)
                    img_out = img_name

            manifest.append({
                "runId": run_id,
                "slot": slot,
                "kg": round(kg, 3),
                "unit": unit,
                "source": ld.get("source"),
                "summary": ld.get("summary"),
                "image": img_out,
            })

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Telemetry Flywheel] Indexed {len(manifest)} user-verified load sample(s) -> {OUT_DIR / 'manifest.json'}")
    return len(manifest)


if __name__ == "__main__":
    ingest_verified_loads()
