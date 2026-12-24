# Hypothesis register

Each entry states the limitation it addresses, why it should work, the test, and the outcome.
Outcomes are filled in as experiments finish; failed ideas stay in the list.
Numbers are means over people of each person's median clip, 0.1–6 Hz, unless stated.
"Aligned" means the report's cross-half rotation; "fixed" means no fitting to the test clip.

## Root causes (experiment 01, no fitting)

| # | Hypothesis | Test | Outcome |
|---|---|---|---|
| R1 | The mismatch is a clock offset between video and worn sensors. | Shift the body signal ±0.4 s; pick the lag on one half of a clip, score the other half. | **Rejected as a main cause.** Median absolute lag 16–31 ms in moving tasks. Correcting it raises r by 0.02–0.05 (walking accelerometer 0.35 → 0.38). |
| R2 | Agreement is confined to low frequencies. | Score in 0.1–1, 1–3 and 3–6 Hz. | **Confirmed.** Walking accelerometer r is 0.51 / 0.41 / 0.11 by band; the 3–6 Hz band is 2.1 times too large. The gyroscope is 0.78 / 0.52 / 0.15 and only half as large as worn at 3–6 Hz. |
| R3 | The accelerometer error comes from orientation (gravity seen through a wrong tilt). | Split worn and virtual specific force into gravity and translation with each sensor's orientation; swap in one worn part at a time. | **Rejected for walking, turning and TUG; confirmed for slow standing sway.** With the worn translation and the virtual orientation, trunk r in walking rises from 0.32 to 0.94 (legs 0.90, arms 0.84, feet 0.96). With the worn orientation and virtual translation it stays at 0.34. In sit-to-stand both matter (0.92 and 0.80). In sway below 1 Hz orientation dominates (0.80 against 0.46). |
| R4 | Twice-differentiated position is the dominant error. | Same split: score virtual translation against worn translation. | **Confirmed.** Trunk translation in walking: r 0.31, 2.0 times too large; 3–6 Hz: r 0.08, 2.9 times too large. Feet are the exception (r 0.65, ratio 1.0). |
| R5 | The body model lost image-plane motion that raw 2D keypoints still hold. | Vertical acceleration of hip, shoulder and head keypoints (one camera, scaled by pixel height) against the worn vertical axis. | **Partly confirmed.** Step band (1.5–3 Hz) r: head 0.68 against 0.40 for the body model, sternum 0.65 against 0.53, lumbar 0.53 against 0.55. Keypoint and body estimates agree with each other at only 0.57–0.64, so their errors are partly independent. |
| R6 | The stance leg's joint angles give a better pelvis trajectory than the body model's global track. | Pelvis height above the lower ankle, differentiated twice, against worn vertical lumbar acceleration. | **Rejected.** Step band r 0.45 against 0.52 for the global track, and 1.6 times too large. Joint-angle noise times leg length is worse than the regressed track. |
| R7 | Virtual and worn sensor axes differ by a mounting rotation. | Fixed-frame r against aligned r; one rotation per site fitted on other people. | **Confirmed, with a twist.** Fitted mounts are 20–52° from nominal at thighs, shanks, arms and hands. Fixed-frame wrist accelerometer r in sit-to-stand is 0.10 against 0.73 aligned. The best rotation depends on the task, because the worn frame is defined from the posture in the first seconds of each recording (seated for sit-to-stand and TUG). One rotation per site and task recovers most of it (sit-to-stand arms 0.26 → 0.66, clip-level alignment 0.76). The remainder is how each person's strap sat (median 14–23° person to person), which video cannot know. |

## Solutions

| # | Hypothesis | Limitation addressed | Why it should work | Test | Outcome |
|---|---|---|---|---|---|
| S1 | A mount rotation per site and task, fitted on other people, makes the virtual axes usable without the worn signal. | R7 | The worn frame follows a written rule (gravity at the quiet posture, nominal anterior axis), so it is systematic. | Experiment 02, fixed-frame r on held-out people. | See R7. Kept as stage A of every later method. |
| S2 | Smoothing alone (best cut-off per task, site group and signal). | R2, R4 | The 3–6 Hz band of the trunk and arm accelerometer is noise at 2–3 times the worn amplitude. | Experiment 04, `c_smooth`. Control. | pending |
| S3 | Smoothing plus one gain. | Amplitude | Control for "amplitude correction". | Experiment 04, `c_gain`. | pending |
| S4 | A linear filter per site (±0.5 s, acc and gyro of that site). | R2, R4, R7 | Best linear use of one site's signal: per-frequency gain, axis mixing, fixed delay. | Experiment 04, `c_wiener_site`. Control. | pending |
| S5 | A linear filter across all 15 sites. | R4 | Reliable rotation signals at the legs carry gait phase, which predicts trunk translation. | Experiment 04, `c_wiener_all`. | pending |
| S6 | A temporal network across all sites (first version: width 192, 10 dilated blocks, 3,000 steps). | R4, R2 | Nonlinear whole-body context (e.g. step frequency is twice stride frequency). | Experiment 03, `pilot_v1`, fold 0. | **Failed.** Training loss 0.13, held-out 0.89 in walking. Held-out walking gyroscope r 0.57, below the unprocessed body signal (0.67). About 24 training people cannot constrain this many weights. |
