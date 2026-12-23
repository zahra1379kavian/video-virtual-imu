Idea 1. Frequency-aware sway reconstruction ⭐
This is the highest-ranked research opportunity.

Currently, you use approximately the same scaling factor for different movement frequencies.

However, slow and fast movements have different relationships between displacement and acceleration.

For a sinusoidal movement:
\[
a(t)=-(2\pi f)^2x(t)
\]
For the same displacement amplitude, doubling the frequency produces four times the acceleration amplitude.

Therefore, the proposed method is to:
1. Extract body displacement using image tracking.
2. Separate the displacement into different frequency bands.
3. Learn an appropriate conversion factor for each frequency band using training participants.
4. Incorporate physical knowledge from the inverted pendulum model.
5. Reconstruct acceleration and angular velocity from the same underlying movement.
6. Identify which frequency bands can be reliably recovered.


Idea 2. Predict when your reconstruction is trustworthy
Instead of always producing a measurement, develop a model that estimates the reliability of each reconstructed feature.

For example, a hypothetical output could be:
Feature	Prediction	Reliability
Cadence	105 steps/min	High
Gait speed	1.2 m/s	High
Stride variability	0.08 s	Medium
Sway frequency	0.35 Hz	Low
When confidence is too low, the system could decline to report that measurement. This is called abstention.

This could be particularly valuable for clinical applications, where unreliable measurements can be misleading.