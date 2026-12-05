# RepCompare (Web & iPhone PWA)

Free, zero-login, 100% on-device. **Pick two lift videos — that's it.** RepCompare finds the rep, measures the bar, and starts playing both reps synced at the drive, with bar speed and an RPE estimate for each.

**Live App:** https://charp2.github.io/rep-compare/

## Install on iPhone (No Mac or App Store Needed)
1. Open **https://charp2.github.io/rep-compare/** in **Safari** on your iPhone.
2. Tap **Share** → **Add to Home Screen**.
3. Open **RepCompare**, tap **Rep A** and **Rep B**, pick your videos. The comparison plays automatically.

## What happens automatically
- **Upright orientation:** sideways clips (for example, landscape recordings saved with a portrait tag) are detected from the motion axis and ceiling lighting and turned upright before analysis and playback. When a Gemini key is set, Gemini double-checks the orientation; a one-tap rotate button is also shown whenever a clip was auto-turned or uncertain.
- **Framing & layout:** each video is cropped to the region the lifter, barbell and plates actually move through — never cutting them off — and the screen picks side-by-side or stacked (with per-clip proportions, and a side dock in phone landscape) to give both reps as many pixels as possible.
- **Movement pattern:** bench/squat style (down first) vs. deadlift style (up first) is read from the motion — no lift picker.
- **Rep finding:** start, bottom/lift-off, and lockout are detected per rep, with lockout pinpointed from bar-speed arrest (when upward bar velocity stops) rather than peak height alone — so post-lockout holds, shrugs, or racking don't drag out the rep and slow hip lockouts aren't cut short. Multi-rep clips get a small rep switcher.
- **Bar speed in m/s:** the 450 mm plate is located by computer vision (ellipse fit on moving edges) and used as the scale. If no plate can be measured in both clips, the app compares drive times instead and says so.
- **RPE:** estimated from mean drive speed with a velocity profile chosen from range of motion. Optional: enter Rep A's real RPE to calibrate both (remembered for future lifts).
- **Estimated max (e1RM):** load ÷ %1RM from the RTS RPE chart for one rep at the estimated RPE. The load is read from the plates by Google Gemini (lb plates and colour-coded kg plates, bar and collars) — opt-in: paste a free Gemini API key once in the details sheet. Two still frames per video are sent to Google; the key stays on the device. You can always type or correct the weight with a tap.

## Sync modes (one tap, Drive is the default)
- **Drive:** both reps start the drive together in real time — the harder rep visibly grinds. Best for RPE.
- **Start:** both descents start together (tempo). Deadlifts start exactly when the plates leave the floor (no slack pull, no descent).
- **Lockout:** both finish together.
- **Phase:** time-warped so start → bottom → lockout line up (form & bar path).

## Playback
Every rep plays in full from start to lockout in every mode; the faster rep holds on its first/last frame while the other finishes.
Each rep window is decoded once into memory and both clips are drawn from a single clock, so loops are seamless, both clips stay frame-locked, and slow motion and scrubbing are instant. No `<video>` seeking happens during playback.
