# Stage 1–2: SPC shadow protocol and frozen-time modal feasibility

**Run date:** 2026-12-04  
**Scope:** complete Stage 1 and Stage 2 only. Stage 3 (LQI/LQR/observer synthesis) and Stage 4 (CNN residual/training) were not started, as explicitly requested.

## Stage 1 — SPC proposal, report-only

The official acceptance criterion was not changed: a raw measured weighted `K` episode is an exit if any sample leaves `[0.47, 0.53]`; the maximum remains 5% with one-sided 95% Wilson upper bound. EWMA is diagnostic only and does not replace raw `K`.

### Frozen candidate protocol

- Two-sided EWMA on time-varying residuals `(K(t) - mu_K(t)) / max(sigma_K(t), 1e-6)`; finite-run variance correction is applied.
- `lambda` candidates: `0.05, 0.10, 0.20, 0.30`; selected `lambda = 0.30` using only S1–S3 design episodes and a fixed provisional 3-sigma detection threshold, minimizing mean detection delay.
- `L` selected only on a separate S4 calibration set: `L = 3.5315`; the calibration set's one-sided Wilson upper bound is `4.926%` for the target `5%` episode false-alarm rate.
- Recovery requires the EWMA to stay inside the limits for the remainder of the episode after `N_CONS = 9` consecutive in-limit ticks.
- Approximate independent-tick ARL0 orientation for the 100-tick post-start horizon is `1,949.6` ticks. This is only an orientation; calibration uses episode maxima and preserves serial dependence.
- This specification is `PROPOSED_NOT_APPROVED_REPORT_ONLY`; it requires supervisor review before it can become an acceptance rule.

### Data separation and recorded artifacts

All runs used the base shaft profile, sensor noise scale `1.0`, and CPU. Calibration seeds were `720000–720999`; design seeds were `740000–740095` (S1), `750000–750095` (S2), and `760000–760095` (S3); independent evaluation seeds were `770000–770999` (S4), `780000–780999` (S1), `790000–790999` (S2), and `800000–800999` (S3). Noise hashes, per-tick `mu_K/sigma_K`, raw and true `K`, EWMA traces, alarm arrays, controller outputs, and seed arrays are retained in the report/archive. Evaluation data did not select `lambda`, `L`, or the baseline.

Machine-readable evidence:

- [`diagnostics/spc_stage1_report.json`](../diagnostics/spc_stage1_report.json)
- [`diagnostics/spc_stage1_report.npz`](../diagnostics/spc_stage1_report.npz)

### Independent evaluation findings

| S4 controller | EWMA signal episodes | One-sided Wilson UCB95 | Raw measured-K episode exits |
|---|---:|---:|---:|
| None | 4.4% | 5.595% | 75.8% |
| PID | 41.8% | 44.384% | 87.6% |
| MPC | 4.4% | 5.595% | 75.8% |

The `none` S4 evaluation estimate has UCB95 above 5%, despite calibration UCB95 of 4.926%; therefore this run does **not** establish the proposed 5% false-alarm objective on independent evaluation. Do not tune `L` from this evaluation set; discuss the gap with the supervisor and reserve fresh seeds for any later protocol revision. The raw-K gate remains unchanged and is clearly not passed by the tested noisy S4 reference. PID's high shadow alarm rate is also a diagnostic result, not a formal gate.

The following S1–S3 values summarize the shadow signal/recovery diagnostic. Recovery means the EWMA returned inside `±L` and remained there through episode end; this is not a controller acceptance metric.

| Scenario | Controller | Mean signal delay (ticks) | Stayed in limits after recovery |
|---|---|---:|---:|
| S1 | None | 8.439 | 0.0% |
| S1 | PID | 31.596 | 59.0% |
| S1 | MPC | 16.209 | 2.3% |
| S2 | None | 2.025 | 99.6% |
| S2 | PID | 2.071 | 91.4% |
| S2 | MPC | 2.076 | 99.3% |
| S3 | None | 0.000 | 9.1% |
| S3 | PID | 0.001 | 93.2% |
| S3 | MPC | 0.000 | 91.8% |

The shadow EWMA is not sufficient by itself: S1 recovery is poor for the reference and MPC, S3 alarms at or essentially at onset, and PID worsens S4 shadow alarms. Keep `FA`, static error, `Ts`, overshoot, raw/true `K`, and actuator activity as separate diagnostics.

## Stage 2 — stabilizability and detectability

The frozen model was linearized at ticks `40, 70, 85, 100` for all five active products (20 `(A,B,C)` cases). State similarity scaling uses the nominal state range; output rows use normalized output units; the eight actuator columns retain their native normalized command scale `[-1, 1]` and are **not** independently normalized. PBH ranks use relative tolerance `1e-8`; eigenvalues within `1e-9` of the unit circle are treated as not asymptotically stable when deciding stabilizability/detectability.

| Product | Stabilizable points | Detectable points | Minimum PBH control ratio | Minimum PBH observation ratio |
|---|---:|---:|---:|---:|
| shaft | 4/4 | 4/4 | `7.575e-6` | `4.108e-6` |
| flange | 4/4 | 4/4 | `1.931e-6` | `2.716e-6` |
| housing | 4/4 | 4/4 | `1.667e-5` | `3.244e-6` |
| axis | 4/4 | 4/4 | `1.556e-5` | `5.928e-6` |
| new | 4/4 | 4/4 | `1.166e-5` | `4.810e-6` |

At the declared numerical tolerance, all 20 points are stabilizable and detectable; no uncontrollable or unobservable modes were classified, and there is no uncontrollable output-visible mode blocking the requested output radius `<0.999`. The smallest reported normalized PBH singular ratios are above the `1e-8` rank tolerance, but they indicate weak numerical margins and are not control-effort guarantees. Full spectra and per-mode PBH singular ratios are in [`diagnostics/modal_feasibility.json`](../diagnostics/modal_feasibility.json).

**Interpretation boundary:** this establishes structural feasibility only. It does not show that an observer-based LQI/LQR can place the output poles below `0.999` with actuator saturation, noise, `du` limits, model mismatch, or nonlinear S1–S4 behavior. No reduced model was silently used to discard unstable modes. The observed near-unit/unstable open-loop modes are classified as controllable and observable at the stated tolerance, so Stage 3 must test whether their control and estimation effort is practical.

## Stop point and next decision

Stage 1 and Stage 2 are complete as diagnostics. Stage 3 and Stage 4 remain **NOT STARTED**. Do not train or modify `controller_rl.pt` until the supervisor reviews the proposed SPC rule and the user explicitly authorizes proceeding to LQI/LQR synthesis and its output-radius/effort gate.

For the next approved stage, the design must include:

- LQI (integral of measured output error) or an explicitly justified disturbance observer, anti-windup, and a penalty on command increment `du`.
- Both matched LQI/LQR (each new product's model and gains) and mismatched shaft-model LQI/LQR applied to other products, using identical disturbances and seeds.
- Four frozen-time gain sets per product at ticks `40, 70, 85, 100`, with a declared interpolation/switching rule. The proposed rule is linear interpolation between adjacent tick gains; on product change, preserve the absolute state estimate and transform it into the new product's deviation coordinates, then cross-fade the gain schedule bumplessly.
- Explicit checks that any reduced-away uncontrollable/unobservable modes are asymptotically stable, and independent verification of the full closed-loop model, not just the reduced LQI poles.

## Software verification for this delivery

- Full CPU test suite: `187 passed, 1 xfailed`.
- Offscreen `check_gui.py`: exit 0; 10 tabs/components and the existing GUI simulation controls passed smoke checks.
- `pip check`: no broken requirements; `git diff --check`: no whitespace errors (Git emitted only line-ending conversion warnings for existing tracked files).
- Stage 1 command: `python -m tools.validate_spc --episodes 1000 --design-episodes 96 --keys shaft --controllers none,pid,mpc --output diagnostics/spc_stage1_report.json`.
- Stage 2 command: `python -m tools.analyze_modal_feasibility`.
