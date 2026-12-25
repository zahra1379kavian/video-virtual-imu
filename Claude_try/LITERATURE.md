# Published work used in the second round, and how it bears on each finding

Every entry was opened on a primary page (publisher, arXiv, PubMed or the authors' page) on 24 Dec 2026 and its title,
authors, venue and year confirmed. Four classics could be confirmed only as bibliographic records because the
publisher pages were blocked; they are marked "record only" and are cited for the result they are known for, not for
any wording. Where no paper could be found for a point, that is said. Nothing here was written from memory.

## 1. Video-derived virtual IMUs and what limits them

| Paper | What it did | Bearing on this work |
|---|---|---|
| Kwon et al., *IMUTube*, Proc. ACM IMWUT 4(3), 2020. doi:10.1145/3411841 | 2D pose, 3D lifting, camera ego-motion, joint acceleration by differentiation, then a distribution mapping to real data; judged by activity-recognition gains at 30 Hz. | It names the same weak points found here: the axis perpendicular to the image differs most, and the sensor is assumed to move with its joint. It gives no frequency analysis. Experiments 12c and 14a supply one: where the signal falls under the noise, and which axis holds the error. |
| Oishi et al., *WIMUSim*, Front. Comput. Sci. 7:1514933, 2025. doi:10.3389/fcomp.2025.1514933 | Differentiable simulator with body, dynamics, placement and hardware parameters fitted to real IMU data. With video-derived poses, macro-F1 was 0.20 unfitted and 0.80 fitted (0.78 real). | The simulator of this pipeline. Its own result says unfitted video-derived signals transfer poorly and fitting placement to real data is what helps; the mount rotation and spectral calibration of round one are a population-level version of that fit. |
| Shen et al., *GVHMR*, SIGGRAPH Asia 2024. doi:10.1145/3680528.3687565 | Predicts a per-frame root velocity and sums it to a world translation; post-processing holds joints labelled stationary and applies inverse kinematics. World joint error on RICH: 126 mm with, 145 mm without post-processing. | The body model used here. Its translation is an integrated, heuristically corrected velocity with centimetre-level world error, while 12c shows the trunk moves 2 mm at 3–4.5 Hz in walking. The estimator was not built for the quantity this pipeline differentiates twice. |
| Uhlenberg et al., Front. Bioeng. Biotechnol. 11:1104000, 2023. doi:10.3389/fbioe.2023.1104000 | Simulated against worn IMUs in ten walkers from marker-based capture: acceleration r 0.88 (upper leg), 0.44 (lower leg), 0.56 (foot); angular velocity r 0.92–0.98. | Even from optical markers, acceleration agrees far less than angular velocity and depends on the site. This is the closest published reference for a ceiling that is not set by video. |

No paper was found that reports video-versus-real accelerometer agreement by frequency band; experiments 12b–12g are new measurements, not replications.

## 2. Differentiating position twice

| Paper | What it did | Bearing |
|---|---|---|
| Giakas & Baltzopoulos, J. Biomech. 30(8), 1997. doi:10.1016/S0021-9290(97)00043-2 | Simulated marker signals with noise: the best low-pass cut-off is lowest for acceleration, higher for velocity, highest for displacement. | Supports a cut-off for acceleration below the 6 Hz used for position. 12b shows why that alone does not help here: any cut-off removes the gait signal with the noise (round one, S2), and no cut-off restores 3–6 Hz. |
| Lanshammar, J. Biomech. 15(6), 1982. doi:10.1016/0021-9290(82)90082-3 | An error formula for the best attainable precision of derivatives from noisy samples. | The formal source for a floor on acceleration given position noise and sampling rate. 12g is the empirical counterpart on this cohort: 1 mm of white position noise at 30 frames/s still gives r 0.95 at 3–4.5 Hz in walking, 3 mm gives 0.77. |
| Woltring, Hum. Mov. Sci. 4(3), 1985. doi:10.1016/0167-9457(85)90004-1 (record only) | Optimal smoothing and derivative estimation from noisy displacement data. | Cited for the standard result only. Differentiation multiplies amplitude by 2πf, so noise amplitude grows with f per differentiation and with f² for acceleration (power with f⁴). |

## 3. Measuring sub-pixel motion in ordinary video

| Paper | What it did | Bearing |
|---|---|---|
| Lucas & Kanade, IJCAI 1981. https://www.ijcai.org/Proceedings/81-2/Papers/017.pdf | Registers image patches from intensity gradients by iteration; displacements are continuous-valued. | The tracker behind the study's cached 30 Hz full-resolution tracks, which experiments 13a–13d and 15a show hold the 1–6 Hz motion the body model lacks. |
| Liu et al., Sensors 21(9):3140, 2021. doi:10.3390/s21093140 | Gradient-based sub-pixel matching on simulated speckle: errors near 0.01 pixel. | Patch matching can resolve a hundredth of a pixel on ideal texture. Here 0.65 mm at 4.5–6 Hz is about 0.2 pixel, so resolution is not the limit; 14b shows two patches agree with each other at 0.68–0.78 there. |
| Wadhwa et al., ACM TOG 32(4), 2013. doi:10.1145/2461912.2461966; Davis et al., ACM TOG 33(4), 2014. doi:10.1145/2601097.2601119 | Local phase follows motions far below a pixel; the second recovers sound from object vibration. | Evidence that sub-pixel motion is measurable in video in principle. Mostly high-speed video; no pixel figure was confirmed, so these are cited for the principle only. |
| Harley et al., *AllTracker*, ICCV 2025, arXiv:2506.07310 | Dense point tracking, trained at 384×512, features at 1/8 resolution, accuracy reported at thresholds from 1 pixel. | The tracker behind the report's tracks. It makes no sub-pixel claim, and the study ran it at 10 Hz on a 320-pixel crop (one tracker pixel = 3.6–5.5 source pixels), which 13a and 15a show is the binding limit of the track branch above 0.5 Hz. |

## 4. Standing sway

| Paper | What it did | Bearing |
|---|---|---|
| Winter et al., J. Neurophysiol. 80(3), 1998. doi:10.1152/jn.1998.80.3.1211 | Centre of pressure moves in phase with centre of mass in quiet standing, as a spring-like inverted pendulum predicts. | Basis for the pendulum signal in `lib/sway.py`: one horizontal displacement gives both the tilt (gravity term) and the translation term. |
| Moe-Nilssen & Helbostad, Gait Posture 16(1), 2002. doi:10.1016/S0966-6362(01)00200-4 | Trunk accelerometry in quiet standing: the gravity component from tilt dominates the raw signal and has to be handled to see group differences. | Matches 15a: at the lumbar, 70–97% of the power at 0.1–0.5 Hz is gravity seen through tilt, and translation takes over above 0.5 Hz. |
| Mancini et al., *ISway*, J. NeuroEng. Rehabil. 9:59, 2012. doi:10.1186/1743-0003-9-59 | Accelerometer at L5, 3.5 Hz low-pass; against a force plate RMS r 0.74, median frequency r 0.86, mean velocity r 0.12. | Agreement of sway measures depends on the measure even between two instruments on the body. The report's extractor uses the same 3.5 Hz low-pass; 15c shows magnitude and frequency measures want different standing signals. |
| Yeung et al., Gait Posture 40(4), 2014. doi:10.1016/j.gaitpost.2014.06.012; Yan et al., Sensors 25(18):5911, 2025. doi:10.3390/s25185911 | Depth-sensor sway against Vicon: RMSE 4.4 mm, r 0.94. Two phones against a force plate: r 0.39–0.94. | Published camera-based sway accuracy is at the millimetre level; the lumbar sway here is 2.4 mm at 0.5–1 Hz and 0.2 mm at 2–3 Hz (12c), so only the slow part is within reach. |

## 5. ICC against Pearson

| Paper | What it did | Bearing |
|---|---|---|
| Lin, Biometrics 45(1), 1989. doi:10.2307/2532051 | Concordance correlation: agreement about the 45° line; it factorises into Pearson r times a bias-correction term (the factorisation was confirmed in a review, not in Lin's text). | The identity used in 16a: ICC ≈ r × C_b, with C_b depending only on the ratio of spreads and the shift of means. |
| Carrasco & Jover, Biometrics 59(4), 2003. doi:10.1111/j.0006-341X.2003.00099.x | Shows the ICC and Lin's coefficient estimate the same agreement through variance components. | Justifies applying Lin's factorisation to ICC(A,1); in 16a the two differ by 0.011 at the median. |
| McGraw & Wong, Psychol. Methods 1(1), 1996. doi:10.1037/1082-989X.1.1.30 (record only); Koo & Li, J. Chiropr. Med. 15(2), 2016. doi:10.1016/j.jcm.2016.02.012 | Definitions and reporting guidance for ICC forms. | ICC(A,1) as computed in `lib/features.py`; an independent implementation from mean squares agrees to 2 × 10⁻¹⁶. |
| Bland & Altman, Lancet 327, 1986. doi:10.1016/S0140-6736(86)90837-8 | Correlation misleads in method comparison. | Why both numbers are reported, and why a single influential person can carry a Pearson r (16a). |

## 6. Measurement error and classification

| Paper | What it did | Bearing |
|---|---|---|
| Faraggi, Stat. Med. 19(1):61–70, 2000. doi:10.1002/(SICI)1097-0258(20000115)19:1<61::AID-SIM297>3.0.CO;2-A | Normal model for ROC curves under random measurement error; error-adjusted AUC. | Source for the attenuation formula in 19a: AUC_virtual = Φ(ρ·Φ⁻¹(AUC_worn)). It reproduces the fall-classification gap from label-free rank agreement (r 0.88 over six tests). |
| Coffin & Sukhatme, Biometrics 53(3), 1997. doi:10.2307/2533545 | Bias of the nonparametric AUC under measurement error. | Same point without the normal assumption. |
| Hanley & McNeil, Radiology 143(1), 1982. doi:10.1148/radiology.143.1.7063747 | Standard error of the AUC. | With 6 cases among 37–40 people the standard error of one AUC is about 0.1; differences below that cannot be shown. |
| Spearman, Am. J. Psychol. 15(1), 1904. doi:10.2307/1412159 (record only) | Attenuation of correlation by unreliable measurement. | The same idea for correlation. |

## 7. What a strapped sensor feels and a camera does not see

| Paper | What it did | Bearing |
|---|---|---|
| Lafortune et al., J. Biomech. 28(8), 1995. doi:10.1016/0021-9290(94)00150-3 | Tibial shock in running with bone- and skin-mounted transducers: the skin-mounted signal was distorted in three of five runners. | Mounting changes the recorded impact. Relevant to feet and shanks at heel strike (17a). |
| Forner-Cordero et al., Physiol. Meas. 29(4), 2008. doi:10.1088/0967-3334/29/4/N01 | Tissue plus sensor modelled as a mass-spring-damper; its natural frequency depends on sensor mass and attachment. | The strapped sensor has its own resonance, which rigid-segment kinematics from video cannot contain. 14b bounds how much this matters at the trunk: two worn trunk sensors still agree with each other at 0.91 (3–4.5 Hz) and 0.69 (4.5–6 Hz). |
| Leardini et al., Gait Posture 21(2), 2005. doi:10.1016/j.gaitpost.2004.05.002 | Review: soft-tissue artefact exceeds instrument error and is largest at the thigh. | The thigh is among the weaker accelerometer sites here in walking. Skin markers, not accelerometers. |

## 8. Gait event timing

| Paper | What it did | Bearing |
|---|---|---|
| Stenum et al., PLoS Comput. Biol. 17(4):e1008935, 2021. doi:10.1371/journal.pcbi.1008935 | OpenPose on 25 Hz video against motion capture: mean absolute difference 20 ms at heel strike, 30 ms at toe-off; largest 60 and 110 ms. | The published timing error of video gait events is as large as a typical stride-time SD. This is the mechanism behind the walking part of the fall-classification gap (19a): the worn model relies on timing variability, which the virtual signals rank at Spearman 0.03–0.35. |
| Zampier et al., Sensors 25(24):7652, 2025. doi:10.3390/s25247652 | Against force plates: heel-strike RMSE 14–42 ms for markers, 50–61 ms for a sacral IMU. | The worn reference carries its own timing error. |

No direct video-versus-IMU gait-event timing study was found.

## 9. Depth from one camera

| Paper | What it did | Bearing |
|---|---|---|
| Iskakov et al., *Learnable triangulation*, ICCV 2019, arXiv:1905.05754 | Human3.6M: 20.8 mm with four cameras against 49.9 mm for the same model with one. | A second viewpoint more than halves 3D error. |
| Rode et al., Sci. Rep. 15:38767, 2025. doi:10.1038/s41598-025-22626-7 | Monocular 3D models for clinical movement analysis: best model 50 mm horizontal, 58 mm vertical, 108 mm depth. | Depth error two to three times the in-plane error, as in 14a: in walking the body model's trunk acceleration along the viewing direction is 4–6 times the worn amplitude above 1 Hz while the vertical axis is right-sized. |
| Uhlrich et al., *OpenCap*, PLoS Comput. Biol. 19(10):e1011462, 2023. doi:10.1371/journal.pcbi.1011462 | Two phones, triangulated: joint angles 4.5°, markers 32 mm. | Supports the recommendation that the legs and feet in walking need a second, side-on view (14a: frontal-view ceiling 0.6–0.7 for those sites). |

## Could not be verified, and therefore not used as support

- A primary page stating the f and f² rule in words (the rule itself is elementary: differentiation multiplies by 2πf).
- Bouguet's pyramidal Lucas–Kanade report; Winter's residual-analysis method.
- Pixel-scale figures for Wadhwa 2013 and Davis 2014; CoTracker3's venue and training resolution.
