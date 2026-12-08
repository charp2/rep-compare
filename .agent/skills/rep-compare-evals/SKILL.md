---
name: rep-compare-evals
description: Pulls and inspects RepCompare flight-recorder telemetry & user-flagged comparisons from charp2/rep-compare-telemetry, promotes verified runs into the strictly deduplicated eval dataset (max 1 appearance per physical video), and enforces continuous eval regression gating on every quality-impacting change.
---

# RepCompare Telemetry & Autonomous Evals Flywheel

Use this skill whenever:
1. The user flags a video comparison issue in RepCompare (or shares a `rc_...` Run ID / `.repcompare-eval.json` bundle).
2. You modify any rep-detection, orientation, barbell tracking, plate-diameter calibration, bar-speed, RPE, or Cloud Vision fusion logic in `engine.js` or `load.js`.

## 1. Looking Up & Inspecting Flagged Comparisons

Every comparison in RepCompare automatically records a `ComparisonTrace` + 20-tile timestamped `#01..#20` storyboards (`_A.jpg`, `_B.jpg`) to device `IndexedDB` (`rc_telemetry_db`) and streams to private GitHub repo `charp2/rep-compare-telemetry` (`runs/YYYY-MM-DD/<runId>.json` and `flags/<runId>.json`).

1. Pull latest flagged & recent runs into gitignored `.eval-cache/telemetry/`:
   ```bash
   node scripts/evals.mjs pull
   ```
2. Inspect the flagged run (or a user-shared `.repcompare-eval.json` bundle):
   ```bash
   node scripts/evals.mjs inspect latest-flagged
   # or: node scripts/evals.mjs inspect <runId_or_bundle_path>
   ```
3. Visually inspect the extracted 20-tile timestamped storyboards saved at `.eval-cache/telemetry/<runId>/storyboard_A.jpg` and `storyboard_B.jpg` using `view_file` to determine exact ground-truth `repStart`, `concentricOnset`, and `lockout` timestamps to ~0.05s precision.

## 2. Promoting Flagged Runs to the Eval Dataset (Strict Per-Video Deduplication)

**Hard Invariant:** Every physical video may appear **at most ONCE** across the entire eval dataset (`evals/dataset.json`), enforced across both `clipA` and `clipB` via cryptographic `SHA-256` AND 320-bit upright spatio-temporal perceptual hash (`vph1`).

- Promote a looked-up run with verified ground-truth timestamps:
  ```bash
  node scripts/evals.mjs promote <runId_or_bundle_path> \
    --id <descriptive-case-id> \
    --gt-a <repStart,concentricOnset,lockout> \
    --gt-b <repStart,concentricOnset,lockout> \
    --notes "<what failed and verified GT>"
  ```
- If either `clipA` or `clipB` already appears anywhere in `evals/dataset.json` (even re-encoded, trimmed/remuxed by iOS Photos, or rotated 90°/180°/270°), `promote` exits with code `2` (`[DEDUP BLOCKED]`). Never bypass per-video deduplication; only use `--replace-existing` when intentionally updating that exact same single case ID in place.

## 3. Running Evals & Enforcing the `2+` Regression Gate

Before committing **any** quality-impacting change to `engine.js` or `load.js`:

1. Run the eval & invariant gate:
   ```bash
   node scripts/evals.mjs run --gate
   ```
   - Audits pairwise unique-video deduplication across all cases (`dedup-check`).
   - Replays all `evals/cases/*.json` through live `engine.js` from raw frame signals.
   - Runs the synthetic biomechanics, same-plate relative speed, and perceptual-hash invariants.
   - Once **`2+` eval sets** exist in `evals/dataset.json`, enforces non-regression against `evals/scorecard.json` (pattern accuracy, faster-rep ranking accuracy, and marker MAE).
2. When an intentional quality improvement strictly improves or expands the passing dataset, refresh `evals/scorecard.json`:
   ```bash
   node scripts/evals.mjs run --gate --update-baseline
   ```
