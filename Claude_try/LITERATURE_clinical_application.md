<!-- Verified web research of 24 Dec 2026 for the question: which clinical application suits a MICCAI submission. Each item was opened on a primary page; unverified items are listed at the end. -->

# Clinical application research for the virtual-IMU pipeline

Every item was opened on a primary page on 24 Dec 2026; the rest is under "Could not verify".

## 1. MICCAI precedent (main conference)

1. Lu et al. "Vision-based Estimation of MDS-UPDRS Gait Scores for Assessing Parkinson's Disease Motor Severity." MICCAI 2020, doi:10.1007/978-3-030-59716-0_61. 30 patients plus 20 public controls, one neurologist's score. 3D skeleton with ordinal classifier; F1 0.83.
2. Endo, Poston, Sullivan, Fei-Fei, Pohl, Adeli. "GaitForeMer: Self-Supervised Pre-Training of Transformers via Human Motion Forecasting for Few-Shot Gait Impairment Severity Estimation." MICCAI 2022, doi:10.1007/978-3-031-16452-1_13. 54 participants, three-neurologist majority vote. Pre-training on public NTU RGB+D; F1 0.76.
3. Zhang, Ho, Zhang, Shum. "Pose-based Tremor Classification for Parkinson's Disease Diagnosis from Video." MICCAI 2022, doi:10.1007/978-3-031-16440-8_47. Public TIM-Tremor only (55 participants, 917 videos, tremor-type labels). Pose-based attention network; balanced accuracy 90.9%.
4. Luo et al. "Weakly Supervised Online Action Detection for Infant General Movements." MICCAI 2022, doi:10.1007/978-3-031-16434-7_69. Cerebral palsy risk; 757 infant videos, video-level labels. Weakly supervised localisation on keypoints.
5. Quan, Zhang, Guo, Qian. "Causality-Informed Fusion Network for Automated Assessment of Parkinsonian Body Bradykinesia." MICCAI 2024, doi:10.1007/978-3-031-72089-5_8. 876 video sets from 293 patients, clinician-scored MDS-UPDRS item (three classes). Causal feature selection over gait and leg-agility skeletons; accuracy 61%.
6. Wang, Yuan, Muller, Blanc, Padoy, Seo. "Enhancing Gait Video Analysis in Neurodegenerative Diseases by Knowledge Augmentation in Vision Language Model." MICCAI 2024, doi:10.1007/978-3-031-72086-4_24. Gait score and dementia subtype; 118 clips (40 patients, 3 controls, 28 Toronto-archive clips) with GAITRite parameters. Knowledge-aware prompt tuning.
7. Zhang, Chung, Park. "Weakly-Supervised Temporal Decomposition with Graph Neural Networks for Parkinsonian Turning Assessment." MICCAI 2026, doi:10.1007/978-3-032-38069-2_61. REMAP study: 1,294 turns, 12 patients and 12 controls, diagnosis labels only. Phase discovery without frame labels; AUC 91%.
8. Koshimoto, Tsukahara, Moriwaki, Isogawa. "Toward Markerless Video-Based Tremor Analysis: Objective Quantification of Pathological Tremor in Mouse Preclinical Models." MICCAI 2026, doi:10.1007/978-3-032-38260-3_57. Preclinical, not human: 28 mice, 30 fps RGB. Tremor score validated against accelerometer spectral peak, r = 0.86.

Pattern: cohorts of 24 to 293 people (one set of 757 videos); labels are clinician ratings or diagnosis; the novelty is nearly always a learning method. Papers 3 and 7 used only an existing dataset; only paper 8 validates video against a sensor.

## 2. Biomarkers needing small or fast motion

- (a) Tremor. Bhatia et al., Mov Disord 2018, doi:10.1002/mds.27121: most pathological tremors are 4-8 Hz; classic Parkinsonian rest tremor 4-7 Hz. Elble, Neurology 2000, doi:10.1212/wnl.55.10.1547: essential tremor averaged 5.79 ± 1.32 Hz in 44 patients. Elble et al., Brain 2006, doi:10.1093/brain/awl190: amplitude (cm) rises logarithmically with the 0-4 rating.
- (b) Freeze index. Moore, MacDougall, Ondo, J Neurosci Methods 2008, doi:10.1016/j.jneumeth.2007.08.023: shank vertical acceleration, 3-8 Hz power divided by 0.5-3 Hz power; 11 patients.
- (c) Sway. Mancini et al., J Neuroeng Rehabil 2012, doi:10.1186/1743-0003-9-59: trunk acceleration low-passed at 3.5 Hz; centre-of-pressure RMS 5.1 mm in controls versus 7.3 mm in untreated Parkinson's. Romberg quotient: van Parys and Njiokiktjien, Agressologie 1976 (PMID 1008169, no abstract); Tjernström et al., Gait Posture 2015, doi:10.1016/j.gaitpost.2014.12.007: eyes-closed over eyes-open ratio, retest ICC below 0.4 in healthy young adults.
- (d) Sit-to-stand. Van Lummel et al., Gait Posture 2013, doi:10.1016/j.gaitpost.2012.10.008: phase durations and peak trunk angular velocity. Zijlstra et al., Gait Posture 2010, doi:10.1016/j.gaitpost.2009.11.003: peak vertical power from trunk acceleration against force plates. Neither abstract states a frequency band.
- (e) Smoothness. Balasubramanian, Melendez-Calderon, Burdet, IEEE Trans Biomed Eng 2012, doi:10.1109/TBME.2011.2179545: spectral arc length over 0-20 Hz. Balasubramanian et al., J Neuroeng Rehabil 2015, doi:10.1186/s12984-015-0090-9: SPARC, adaptive cut-off up to 10 Hz.

## 3. Public datasets

**Raw video AND sensor ground truth**

- **Freezing of gait, turning in place.** Ribeiro De Souza et al., Front Neurosci 2022, doi:10.3389/fnins.2022.832463. 35 patients; two minutes of alternating 360° turns; 30 Hz video, one shank IMU at 128 Hz, freezing marked by two specialists, clinical scales. Open (videos 5.0 GB), doi:10.6084/m9.figshare.14984667.
- **TIM-Tremor.** Pintea et al., "Hand-tremor frequency estimation in videos", ECCV 2018 workshop, arXiv:1809.03218 (TU Delft, not Munich). 55 patients, RGB 960×540, depth, wrist accelerometer. **Its DOI (10.4121/uuid:522d14ed-3019-4206-b49e-a4e674b6440a) now returns HTTP 410 "This resource is gone".** Not downloadable today.
- **Toronto Older Adults Gait Archive.** Mehdizadeh et al., Sci Data 2022, doi:10.1038/s41597-022-01495-z. 14 older adults, walking only; 30 fps video, Xsens lower-body joint positions at 100 Hz, TUG and Berg scores. CC0, doi:10.6084/m9.figshare.c.5515953.
- **OpenCap lab validation.** Uhlrich et al., PLOS Comput Biol 2023, doi:10.1371/journal.pcbi.1011462. 10 healthy adults; squat, sit-to-stand, jump, walk; video, marker capture, force plates, EMG. https://simtk.org/projects/opencap
- **VIDIMU.** Martínez-Zarzuela et al., Sci Data 2023, doi:10.1038/s41597-023-02554-9. 54 healthy young adults, 16 with five IMUs (50 Hz, quaternions only); includes sit-to-stand. Open, doi:10.5281/zenodo.7681316.

**No raw video**

- REMAP Open (Bristol), doi:10.5523/bris.21h9f9e30v9cl2fapjggz4q1x7: coarsened skeletons only; accelerometry on application.
- CARE-PD (Adeli et al., NeurIPS 2025 Datasets and Benchmarks): 362 participants, SMPL meshes only. https://huggingface.co/datasets/vida-adl/CARE-PD
- KINECAL (Maudsley-Barton and Yap, Sci Data 2023, doi:10.1038/s41597-023-02375-w): 90 people, falls-history labels, sway eyes open and closed, TUG, 5x sit-to-stand; depth and skeleton only.
- Zhang et al., Sci Data 2022, doi:10.1038/s41597-022-01713-8 (freezing, 12 patients): video used only for labelling.

**Raw video with labels, no sensors:** PD4T (Dadashzadeh, Duan, Whone, Mirmehdi, WACV 2024): 30 patients, 2,931 videos, UPDRS scores; faculty request form, https://github.com/Plrbear/PECoP.

**Standing balance with raw video plus force plate or IMU:** none found.

**Fallbacks.** Raw video and IMU both released: TotalCapture (5 subjects, licence; https://cvssp.org/data/totalcapture/), MMAct (40 subjects, request form; https://mmact19.github.io/2019/), UTD-MHAD (8 subjects, one sensor; https://personal.utdallas.edu/~kehtar/UTD-MHAD.html), MM-Fit (open; https://zenodo.org/records/7672767). RealWorld: IMU released, video not confirmed.

## 4. Which application

Freezing of gait is the only application where both conditions hold today: the freeze index is defined on the 3-8 Hz band, and the turning-in-place dataset gives open raw video, a synchronised shank IMU and specialist labels in 35 patients, on a task (360° turns) already in the own protocol. Limits: one sensor site; videos not inspected. Tremor (4-8 Hz) is second, with MICCAI precedent (papers 3 and 8), but TIM-Tremor is gone, so it depends on the authors supplying it. Sub-centimetre sway has an accepted measure but no public raw-video dataset; it must rest on the own 40-person data.

## Could not verify

- TIM-Tremor availability (410; no archive snapshot check possible).
- Essential tremor "4-12 Hz" in Deuschl, Bain, Brin 1998 (doi:10.1002/mds.870131303): citation confirmed, band not in abstract.
- Any frequency band for instrumented sit-to-stand.
- Berkeley MHAD: official site unreachable.
- RealWorld paper citation; TotalCapture IMU details; PD4T file format.
- VidSole (AAAI 2025, arXiv:2501.17890; video plus force plates, sit-to-stand): no download location found.
- WearGait-PD, Daphnet, Kaggle freezing data: not checked.
- MICCAI coverage: 2021-2026 lists screened by title keywords; 2019-2020 not screened.
