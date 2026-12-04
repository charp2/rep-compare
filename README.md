# RepCompare (Web & iPhone PWA)

Free, zero-login, 100% on-device app for uploading two barbell lift videos, automatically aligning the reps across **5 alignment modes**, tracking bar path, and comparing speed & RPE.

**Live App:** https://charp2.github.io/rep-compare/

## Install on iPhone (No Mac or App Store Needed)
1. Open **https://charp2.github.io/rep-compare/** in **Safari** on your iPhone.
2. Tap the **Share** button (`⎋`) → **Add to Home Screen**.
3. Open **RepCompare** from your Home Screen, pick two lift videos from Photos (or duplicate one multi-rep set into A & B), and compare immediately.

## Alignment Modes
- **Concentric (`1×` Real Time):** Auto-aligns bottom reversal / deadlift lift-off (`t = 0.00 s`) in true speed so you see the faster rep lock out (`✓`) while the harder rep grinds.
- **Rep Start (`1×` Real Time):** Aligns eccentric descent initiation for tempo & pause comparisons.
- **Lockout (`1×` Real Time):** Aligns top lockout frames working backwards.
- **Phase `0–100%`:** Piecewise-linear sync locking `Start → Bottom → Lockout` together for pure form & bar-path inspection.
- **Manual:** Custom frame-accurate offset (`±1f`).
