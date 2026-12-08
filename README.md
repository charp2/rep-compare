# RepCompare (Web & iPhone PWA)

Free, zero-login, 100% on-device. **Pick two lift videos — that's it.** RepCompare finds the rep, measures the bar, and starts playing both reps synced at the drive, with bar speed and an RPE estimate for each.

**Live App:** https://charp2.github.io/rep-compare/

## Install on iPhone (No Mac or App Store Needed)
1. Open **https://charp2.github.io/rep-compare/** in **Safari** on your iPhone.
2. Tap **Share** → **Add to Home Screen**.
3. Open **RepCompare**, tap **Pick 2 lift videos** to select both clips in one go. The comparison plays automatically.

## What happens automatically
- **Upright orientation:** sideways clips (for example, landscape recordings saved with a portrait tag) are detected from the motion axis and ceiling lighting and turned upright before analysis and playback. When a Gemini key is set, Gemini double-checks the orientation; a one-tap rotate button is also shown whenever a clip was auto-turned or uncertain.
- **Framing & layout:** each video is cropped to the region the lifter, barbell and plates actually move through — never cutting them off — and the screen picks side-by-side or stacked (with per-clip proportions, and a side dock in phone landscape) to give both reps as many pixels as possible.
- **Movement pattern:** bench/squat style (down first) vs. deadlift style (up first) is read from the motion — no lift picker.
- **Rep finding (On-Device SOTA + Cloud Vision AI):**
  - *On-device:* multi-patch sub-pixel barbell/plate tracking ignores pre-rep body setup (walking in, bending down to grip a deadlift, unracking/walking out a squat). Rep start and deadlift lift-off are traced backward on un-smeared velocity from the core movement to the exact pre-rep velocity arrest (never fooled by setup dips, bar rolls, or slack pulls), and lockout is pinpointed from bar-speed arrest at the top.
  - *Cloud Vision AI (optional free Gemini key, one tap on Setup):* sends a 20-tile timestamped storyboard (`#01 0.00s … #20`) + high-res plate frame to Gemini Flash in one fast request per clip to semantically identify the lift, verify upright orientation, localize the outer plate hub, and isolate true rep windows from setup/walkout/slack pull — then fuses those windows with 30-fps local sub-pixel bar kinematics for ~15 ms timing precision.
- **Relative & metric bar speed (matching-plate invariant):** assumes the outer plates have the same physical diameter across A and B, so relative bar speed `((Δy_B / d_B) / T_B) ÷ ((Δy_A / d_A) / T_A)` is mathematically exact across different camera distances, zooms, ROMs, and plate sizes (450 mm competition plates or smaller iron plates), with metric `m/s` scaled from the shared plate diameter.
- **RPE:** estimated from mean drive speed with a velocity profile chosen from range of motion. Optional: enter Rep A's real RPE to calibrate both (remembered for future lifts).
- **Estimated max (e1RM):** load ÷ %1RM from the RTS RPE chart for one rep at the estimated RPE. Barbell weight (lb plates and colour-coded kg plates, bar and collars) is read in the same Gemini Vision call — or you can type/adjust the weight anytime.

## Sync modes (one tap, Drive is the default)
- **Drive:** both reps start the drive together in real time — the harder rep visibly grinds. Best for RPE.
- **Start:** both descents start together (tempo). Deadlifts start exactly when the plates leave the floor (no slack pull, no descent).
- **Lockout:** both finish together.
- **Phase:** time-warped so start → bottom → lockout line up (form & bar path).

## Playback
Every rep plays in full from start to lockout in every mode; the faster rep holds on its first/last frame while the other finishes.
Each rep window is decoded once into memory and both clips are drawn from a single clock, so loops are seamless, both clips stay frame-locked, and slow motion and scrubbing are instant. No `<video>` seeking happens during playback.
