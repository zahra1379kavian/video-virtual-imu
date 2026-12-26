# Literature sources for the main feature list

Collected 25 Dec 2026. The research question is whether virtual IMUs reconstructed from video reproduce the
wearable-sensor measures that the literature links to fall risk and frailty in older adults.

## Rule for the main list

A feature is "main" if a review below names it for one of the five tasks of the protocol (standing, walking, 360° turn,
sit-to-stand, TUG) and the study's extractor has a feature of that name. The list was fixed before the numbers in
`feature_status.csv` were computed, and no entry is dropped because of its result. Every other extractor feature is
"secondary".

The list has 54 feature-and-task entries. 48 can currently be computed from the virtual signals; the other 6 are
listed under "Gaps".

## Files

| File | Content |
|---|---|
| `feature_status.csv` | The 54 entries: literature source, relation to the Clinical Frailty Scale (worn and virtual), agreement of each virtual set with the worn sensors. Aggregates only. |
| `feature_status.py` | Holds the list and its sources, and writes the table. |
| `feature_status_same_clips.csv` | The same entries with worn and virtual values taken from the same video clips, and the relation to frailty on those clips. Use this table for agreement. |
| `feature_status_same_clips.py` | Writes it from the study's stored clip-level values. |
| `papers/` | Plain-text copies of the six open-access papers (Creative Commons Attribution licence), converted from the Europe PMC full-text XML. |

Columns of the table: `frailty_*` is the Spearman correlation with the Clinical Frailty Scale over people;
`agreement_*` is the Spearman correlation between the virtual and the worn feature over people; `people_*` is the
number of people with a value. Sets: `body_model` (GVHMR + WIMUSim), `report_pipeline` (the routed export),
`round_two` (`a40v2_oe`). The table is exploratory: every participant has been used before.

**Caution about `feature_status.csv`.** Its virtual features come from the video clips (in walking about 22 passes
of 6 s per person), its worn features from the whole recording (the full 6-minute walk). Agreement in that table
therefore mixes reconstruction error with different time coverage. On the same clips stride-time SD agrees at 0.75
(0.19 in that table), gait speed at 0.87 (0.68) and the TUG 180-degree turn duration at 0.88 (0.44). On those
short windows the worn stride-time SD no longer relates to frailty (-0.05, against 0.63 over the whole walk), so
that gap is one of coverage. `feature_status_same_clips.csv` is the like-for-like table.

## Sources

Read in full:

1. Howcroft J, Kofman J, Lemaire ED. Review of fall risk assessment in geriatric populations using inertial sensors.
   J NeuroEng Rehabil 2013;10:91. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3751184/
   - 40 studies, 130 distinct variables. Table 3 lists every variable with a significant outcome, by sensor location.
   - Of the variables assessed in more than one study, only 13 were significant every time. Those matching the
     protocol: postural sway length and sway velocity, vertical RMS acceleration in gait, gait speed, sit-to-stand
     transition duration, ratio of even to odd harmonics (harmonic ratio).
   - Fallers were defined by prospective falls in 15% of studies; the rest used fall history or clinical scores.
2. Shukla B, Bassement J, Vijay V, Yadav S, Hewson D. Instrumented analysis of the sit-to-stand movement for geriatric
   screening: a systematic review. Bioengineering 2020;7:139. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7711962/
   - 12 studies. Power and velocity parameters showed the largest differences and correlations.
   - Fallers against non-fallers: typically small effects; all fall studies used retrospective history.
   - Frail against pre-frail: large effects for velocity and phase time. Evidence quality rated low.
3. Vavasour G, Giggins OM, Doyle J, Kelly D. How wearable sensors have been utilised to evaluate frailty in older
   adults: a systematic review. J NeuroEng Rehabil 2021;18:112. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8268245/
   - 29 studies. Every report of gait speed relates to frailty. Gait parameters also include step and stride time and
     regularity, stride length, double support and trunk kinematics.
   - Balance: larger anteroposterior sway in frail groups but no significant group difference; one study rates
     balance below gait and activity parameters.
4. Ghislieri M, Gastaldi L, Pastorelli S, Tadano S, Agostini V. Wearable inertial sensors to assess standing balance:
   a systematic review. Sensors 2019;19:4075. https://pmc.ncbi.nlm.nih.gov/articles/PMC6806601
   - 47 papers. Most used parameters: RMS acceleration (21 articles), mean sway velocity (12), jerk index (8), range
     of acceleration (8), centroidal frequency (7), frequency dispersion (6), sway area (5), sway path length (4).
5. Ortega-Bastidas P, Gómez B, Aqueveque P, Luarte-Martínez S, Cano-de-la-Cuerda R. Instrumented timed up and go test
   (iTUG): more than assessing time to predict falls: a systematic review. Sensors 2023;23:3426.
   https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10098780/
   - 40 studies. Features used: sub-phase durations (23 studies), gait parameters (20), total time (19),
     angular-velocity statistics (17), acceleration statistics (9).
6. van Lummel RC, Walgaard S, Maier AB, Ainsworth E, Beek PJ, van Dieën JH. The instrumented sit-to-stand test (iSTS) has greater clinical relevance than the manually
   recorded sit-to-stand test in older adults. PLoS ONE 2016;11:e0157968.
   https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4938439/
   - 63 older adults. Instrumented durations related to health and functional status where manual times did not.
     Background only; no entry of the list rests on it alone.

Abstract only:

7. Montesinos L, Castaldo R, Pecchia L. Wearable inertial sensors for fall risk assessment and prediction in older
   adults: a systematic review and meta-analysis. IEEE Trans Neural Syst Rehabil Eng 2018;26:573-582.
   doi:10.1109/TNSRE.2017.2771383. https://wrap.warwick.ac.uk/id/eprint/97889
   - Higher in fallers: mediolateral RMS acceleration in quiet standing with eyes closed (mean difference 0.01 g),
     number of steps (1.6) and total time (2.3 s) in the TUG, step time in walking (0.053).
   - Best combinations: walking with shin sensors, quiet standing and sit-to-stand with lower-back acceleration.
8. Chiu HL, Tsai CY, Liu YL, Kang CW, Lee SC. Turning assessment for discrimination of frailty syndrome among
   community-dwelling older adults. Gait Posture 2021. doi:10.1016/j.gaitpost.2021.04.004
   - 109 people (12 frail). Frail people took longer and turned at lower angular velocity in 180° and 360° turns.
9. Netukova S, Horakova L, Szabo Z, Krupicka R. Beyond timing and step counting in 360° turning-in-place assessment:
   a scoping review. Biomed Eng Online 2024. doi:10.1186/s12938-024-01208-0
   - 21 papers. Most used: mean angular velocity, turn duration, peak angular velocity, jerkiness.
10. Patel M, Pavic A, Goodwin VA. Wearable inertial sensors to measure gait and posture characteristic differences in
    older adult fallers and non-fallers: a scoping review. Gait Posture 2020;76:110-121.
    doi:10.1016/j.gaitpost.2019.10.039. https://www.pubmed.gov/31756666/
    - 35 papers, 149 characteristic differences; the abstract names no features, so no entry rests on it.

## Gaps

Named in the reviews but not available for the comparison:

- Returned for the worn sensors but not for the virtual signals: TUG total duration (worn: 23 people), TUG chair turn
  and sit duration, step regularity, stride regularity (worn: 20 people).
- Returned for one person even with the worn sensors: sit-to-stand mean concentric power (absolute and relative).
- Not computed by the extractor: sway velocity (Howcroft: significant every time tested; Ghislieri: 12 articles),
  frequency dispersion in standing, sit-to-stand jerk, number of steps in the whole TUG, Lyapunov exponent in gait.

## Wording limits

- The reviews support "linked to fall status or frailty", not "predicts falls": most studies used retrospective fall
  history, and faller differences for chair rise are small.
- This cohort has 6 fallers. Its clinical anchor is frailty (Clinical Frailty Scale, Fried score).

## Retrieval

Full texts and abstracts came from the Europe PMC public API
(`https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML` and `.../rest/search?query=EXT_ID:<PMID>`).
Author lists and volume numbers of sources 1 to 6 were read from those files.
