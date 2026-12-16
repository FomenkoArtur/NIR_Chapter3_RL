# B4 Path-2 design-only sensitivity audit

**Status:** descriptive in-sample analysis only. No new qualification, learner, or holdout data were used.

Robust-PID tuning artifact SHA-256: `0328b91522ff4bc75e62a024f34121aa154342bba0ed3a7875e55caabd1e28dd`
Unified robust PID gains (one scalar triplet for all 8 channels): `kp=0.168895`, `ki=0.0533945`, `kd=0.108091`.

The 24 profiles and sensor seeds are the same design data used to choose this PID. The values below are selection-biased and cannot qualify a family.

## Baseline distribution on robust-PID design profiles

Ratios are profile-level mean IAE over paired S1–S5 scenarios, summarized as ratio-of-means plus descriptive quantiles of per-profile ratios; no confidence interval is claimed.

| Controller | Scope | Ratio of means | Median profile ratio | Q05–Q95 | Share >1.5 | Diverged profiles |
|---|---|---:|---:|---:|---:|---:|
| fixed_pid | all channels | 1.998 | 1.958 | 1.341–2.506 | 87.5% | 0 |
| fixed_pid | A_lag | 1.208 | 1.229 | 0.960–1.455 | 4.2% | 0 |
| fixed_pid | B_delay | 4.157 | 4.037 | 1.416–6.764 | 87.5% | 0 |
| fixed_pid | C_two_lag | 1.141 | 1.134 | 0.952–1.410 | 4.2% | 0 |
| fixed_pid | D_oscillatory | 2.114 | 1.795 | 0.764–4.903 | 58.3% | 0 |
| unified_robust_pid | all channels | 0.826 | 0.870 | 0.554–1.122 | 0.0% | 0 |
| unified_robust_pid | A_lag | 1.552 | 1.550 | 1.442–1.657 | 70.8% | 0 |
| unified_robust_pid | B_delay | 1.296 | 1.363 | 0.988–1.552 | 12.5% | 0 |
| unified_robust_pid | C_two_lag | 1.019 | 1.022 | 0.919–1.151 | 0.0% | 0 |
| unified_robust_pid | D_oscillatory | 0.356 | 0.413 | 0.186–0.704 | 0.0% | 0 |

## Multiplicative sensitivity around the same design profiles

Each cell reports `fixed PID / retuned expert` and `unified robust PID / retuned expert` ratio-of-means. The retuned expert is recomputed from each modified profile. These are not new family samples and must not be used to select a qualification range.

| Axis | Scale | Fixed/expert | Robust/expert | Status |
|---|---:|---:|---:|---|
| K | 1.5 | 2.804 | 0.851 | DESIGN ONLY |
| K | 3 | 4.594 | 1.930 | DESIGN ONLY |
| K | 6 | 6.753 | 5.100 | DESIGN ONLY |
| K | 10 | 8.273 | 7.425 | DESIGN ONLY |
| theta | 1.5 | 1.954 | 0.696 | DESIGN ONLY |
| theta | 3 | 1.549 | 0.572 | DESIGN ONLY |
| theta | 6 | — | — | NOT REPRESENTABLE: scaled theta max 35.9803 exceeds model history limit 18 |
| theta | 10 | — | — | NOT REPRESENTABLE: scaled theta max 59.9672 exceeds model history limit 18 |
| time_scale | 1.5 | 2.216 | 0.940 | DESIGN ONLY |
| time_scale | 3 | 1.885 | 1.075 | DESIGN ONLY |
| time_scale | 6 | 1.527 | 1.187 | DESIGN ONLY |
| time_scale | 10 | 1.311 | 1.133 | DESIGN ONLY |

## Limits

- The selected common PID is one scalar `(kp,ki,kd)` shared by all channels, not channel-specific gains.
- The robust gains were optimized on these same 24 profiles, so their distribution is optimistically biased. The one-use qualification's aggregate result remains the independent historical result: robust/expert ratio-of-means `0.8161`, one-sided lower bound `0.7763`, qualification `FAIL`.
- Delay multipliers that exceed the model's finite `MAX_DELAY` history are marked unrepresentable; they are not clipped and no rollout is run for those points.
- All 4×/6×/10× sensitivity results are diagnostic transformations, not physical product envelopes and not authorization for a new qualification.
- No CNN, Level 1/2, control/final, N=300, or production checkpoint was accessed.
