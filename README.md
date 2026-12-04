# RepCompare (Web & iPhone PWA)

Free, zero-login, 100% on-device. **Pick two lift videos — that's it.** RepCompare finds the rep, measures the bar, and starts playing both reps synced at the drive, with bar speed and an RPE estimate for each.

**Live App:** https://charp2.github.io/rep-compare/

## Install on iPhone (No Mac or App Store Needed)
1. Open **https://charp2.github.io/rep-compare/** in **Safari** on your iPhone.
2. Tap **Share** → **Add to Home Screen**.
3. Open **RepCompare**, tap **Rep A** and **Rep B**, pick your videos. The comparison plays automatically.

## What happens automatically
- **Movement pattern:** bench/squat style (down first) vs. deadlift style (up first) is read from the motion — no lift picker.
- **Rep finding:** start of descent, bottom/turnaround, and lockout are detected per rep (multi-rep clips get a small rep switcher).
- **Bar speed in m/s:** the 450 mm plate is located by computer vision (ellipse fit on moving edges) and used as the scale. If no plate can be measured in both clips, the app compares drive times instead and says so.
- **RPE:** estimated from mean drive speed with a velocity profile chosen from range of motion. Optional: enter Rep A's real RPE to calibrate both.

## Sync modes (one tap, Drive is the default)
- **Drive:** both reps start the drive together in real time — the harder rep visibly grinds. Best for RPE.
- **Start:** both descents start together (tempo).
- **Lockout:** both finish together.
- **Phase:** time-warped so start → bottom → lockout line up (form & bar path).

## Playback
Each rep window is decoded once into memory and both clips are drawn from a single clock, so loops are seamless, both clips stay frame-locked, and slow motion and scrubbing are instant. No `<video>` seeking happens during playback.
