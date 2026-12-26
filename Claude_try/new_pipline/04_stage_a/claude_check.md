**Verdict: fix items 1–3 before Stage A.** The algebra in `check.py` is correct for its own objective, but that objective differs from Step 4. I have not run it.

## Blocking

1. **Attenuation contradiction.** Step 4 penalizes only the correction `d`, so unobserved depth gives `d_n=0` and keeps the body model's inflated motion. `check.py` instead adds `z|n·(x+d)|²`, which shrinks total depth. Write this term into the protocol and apply it only to high-frequency motion. On raw positions it would pull real depth toward the origin. Gate it when another camera observes that direction.

2. **Temporal solve missing.** Frequency-dependent priors couple frames, especially with time-varying track weights. The per-frame closed form cannot implement this. Define the temporal filter or operator `Q` and solve the whole sequence (e.g. sparse or conjugate-gradient). Test filtering, gaps (`w=0`), boundaries and multiple cameras.

3. **Track observation model.** A visible-patch centroid is not the segment or sensor position. Visibility changes, surface offsets and 3–7 px calibration errors would become false corrections. Compare each track's displacement with the projected motion of its corresponding mesh points, including rotation.

## Before the affected tests

- **Stage B:** fixed joint rotations generally cannot produce arbitrary segment translations while preserving connectivity and lengths. Either optimize rotations, revising T5, or explicitly allow a nonrigid position model.
- **T3/T4 leakage:** leaving out a task still reuses the same people. Also leave out people, and exclude the five fitting participants from the main T4 estimate or cross-fit them.
- **T4 control:** require improvement over attenuation-only, not just the body model; otherwise success may be smoothing alone.
- **Timing:** specify video-to-worn-IMU alignment, identical across comparators. Camera-to-camera synchronization does not cover it, and offsets can hide 3–6 Hz agreement.

## Caveats

- `check.py` tests orthographic, single-view, independent points only. It does not validate perspective, frequency handling or connectivity.
- With no device argument it exits successfully without testing anything; require at least one.
- Step 2 names CoWTracker2 first, then says to choose AllTracker. Let T2 decide.
- Merely correlated errors across cameras or neighbouring points can make inverse-variance weights overconfident. Check this on development data.
