# Second-round recipe, frozen before the confirmation people were predicted with it

Written 24 Dec 2026, after the explore-fold comparison (`tables/18_recipe_v2/final_choice/explore/`) and before
`run_confirm_v2.sh` and any fall-classification run of experiment 19.

## What changed from the first round (`08_confirm/FROZEN.md`, recipe `hyb5`)

| Step | First round | Second round (`v4a_s_oe`) | Evidence (explore people unless stated) |
|---|---|---|---|
| Training pairs | as aligned by the study | worn targets advanced by the recording's clock offset (`lib/sync.py`); nothing is shifted at inference | 12d–12f: walking accelerometer r at 3–6 Hz 0.39 → 0.53 with the same inputs |
| Translator inputs | body model, routed export, gravity direction, task | + track-anchored translation from 30 Hz full-resolution tracks of every view (`x:tat_all_x1`) | 13a–13d: tracks add 1–6 Hz information in sit-to-stand, turning, TUG; small gain in walking |
| Spectral stages | on the bare clip | on an odd-reflected extension; band power after detrending under a Hann window | 17b: the stages added a little error at clip ends |
| Standing, what is used | translator shape, total power from the tracked tilt | the report's tracked-tilt signal itself, in the worn frame, spectrum set to the worn average | rule below |
| Standing, part below 0.1 Hz | from the body model | clip mean only | 15d: the body model's drift equals the whole sway signal |
| Moving tasks | translator waveform, power per band from calibrated physics; calibrated body-model gyroscope | unchanged logic, new translator | translator gyroscope lowered gait-variability agreement and worn → virtual recognition (0.80 against 0.89) |

Translator settings are unchanged (width 96, six dilated blocks, dropout 0.3, mirroring, 15% hidden channels, 800 steps,
seed 0). Between the two translators trained on synchronised pairs, the one without the extra image-only channel was
taken by the rule set before both were scored (the larger one had to win by 0.01 mean accelerometer r over the four
moving tasks; it was 0.010 lower).

## Rule for the standing signal (written before the last comparison was computed)

Take the option with the highest mean of five rank-agreement numbers across people (Spearman): the report's sway
magnitude features (eyes open, eyes closed), its sway frequency-and-shape features (open, closed), and the plain
descriptors in standing; provided its accelerometer waveform r in standing is not more than 0.03 below the routed
export; within 0.02 the simpler option wins (the report's signal, then the two-source signal, then the others).

| Standing option | Composite | Waveform r | Magnitude ranking (closed / open) | Frequency-and-shape ranking | r at 1–3 Hz |
|---|---:|---:|---:|---:|---:|
| Routed export as it is | 0.454 | 0.39 | 0.77 / 0.67 | 0.20 / 0.27 | 0.09 |
| Round-one hybrid (`hyb5`) | 0.449 | 0.23 | 0.54 / 0.48 | 0.49 / 0.35 | 0.01 |
| Report's signal, worn frame (`o`) | 0.496 | 0.38 | 0.78 / 0.68 | 0.31 / 0.36 | 0.09 |
| **Report's signal, worn frame, spectrum corrected (`oe`)** | **0.521** | 0.37 | 0.79 / 0.70 | 0.38 / 0.38 | 0.09 |
| 30 Hz pendulum, spectrum corrected (`re`) | 0.507 | 0.37 | 0.73 / 0.63 | 0.43 / 0.27 | 0.31 |
| Report's signal below 0.5 Hz + weighted 30 Hz pendulum above (`x`) | 0.507 | 0.38 | 0.77 / 0.66 | 0.42 / 0.31 | 0.32 |
| Translator shape (`v4a_hyb5`) | 0.495 | 0.24 (fails the proviso) | 0.53 / 0.61 | 0.40 / 0.43 | 0.08 |

Chosen: `oe`. The two-source signal `x` is within 0.02 and is carried as the stated alternative (`v4a_s_x`): it has the
same magnitude ranking and adds agreement at 1–3 Hz, with lower absolute agreement because its fast part is weighted
by reliability rather than set to the worn size.

## People and what the numbers will mean

- Everything is fitted on the 23 explore and 5 development people. The 12 confirmation people were scored once before,
  with `hyb5`; this is their second use. No setting of this recipe was chosen on them, but the problems worked on in
  this round were picked partly from their first-round results (standing worse than the export, TUG and sit-to-stand
  not improved). Their numbers are therefore reported as a second look, not as an untouched test.
- Experiments 12c, 13a, 14a and 15c described the unmodified signals and cached tracks on all 35 evaluation people
  without fitting. Two design choices drew on those tables and so on the confirmation people as well: the 0.5 Hz
  cross-over of the alternative `x`, and the decision to build a track channel at all.
- The clock offset is estimated per recording from tracks (moving tasks, pooled with a gyroscope estimate) or from the
  pendulum signal (standing), with the worn sensors of that recording. It is one number, the same for every method
  scored, and unused when a virtual IMU is produced. Recordings with a weak estimate (peak correlation below 0.3) or
  an estimate above 200 ms are left unshifted (rule set before any synchronised model was scored).

## Scored for attribution

`body`, `rout` (the report), `hyb5` (round one), `v4_cal` (round-two calibration only: frame and spectrum, no
network), `tr_v4a` (translator's minimum-error output), `v4a_hyb5` (round-one logic on the new inputs),
`v4a_s_oe` (**recommended**), `v4a_s_x` (alternative standing signal). All scores of this round are computed with the
clock offset removed; `hyb5` and the report's signals are re-scored the same way, so the first-round tables are not
directly comparable with these.

## What would count against the recipe

- Accelerometer r in walking, turning, TUG or sit-to-stand not above `hyb5` (paired interval including zero).
- Accelerometer r in standing not above `hyb5`, or sway-magnitude ranking not above `hyb5`.
- Accelerometer r at 3–6 Hz in walking not above `hyb5`.
- Clinical-feature median ICC or median Spearman below `hyb5`.
- Any of these reversing sign relative to the explore result will be reported as such.

## Command

```bash
bash Claude_try/experiments/18_recipe_v2/run_confirm_v2.sh
```
