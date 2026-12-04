# Stage 3 feasibility-first: modal effort and matched incremental LQI

**Run date:** 2026-12-04  
**Scope:** 20 frozen-time product/tick cases, incremental LQI sweep, and active-branch linearizations of the configured PID and MPC. CNN training, nonlinear acceptance, and production checkpoint updates were not performed.

## Decision

**Stage 3 remains FAIL; Stage 4 stays blocked.** The corrected comparison finds output-asymptotically stable exploratory LQI candidates in `10/20` cases, but only `4/20` meet the strict output-radius target `<0.999`. Those four also meet modal `|u|≤1`, `|du|≤1`; their `rho_out` values range `0.997618–0.998804`, maximum modal command demand is `0.0483×` the limit, and maximum increment demand is `2.32e-11×`. The actuator constraints do not reduce the four passes; the other 16 fail at the spectral gate (six have stable output modes but insufficient `<0.999` margin, ten have no candidate meeting `rho_out<1` with hidden modes within the existing `1e-8` tolerance).

These are **not four certified LQI controllers**: the integral-augmented pair fails the PBH stabilizability precondition for a stabilizing discrete algebraic Riccati solution in all 20 cases. Its repeated `λ≈1` cluster has algebraic multiplicity 18 and PBH control nullity 2 on the representative shaft/tick-40 case; DARE results that happen to yield acceptable output poles are therefore exploratory numerical candidates, not a valid infinite-horizon LQI certificate. This does not establish that the physical plant is unreachable: it identifies a structural issue in the chosen full-state integral augmentation and requires a reduced/modified LQI formulation.

Configured active-branch PID and MPC each pass the same output/internal spectral and modal-effort criteria in `0/20` cases. PID failure reasons overlap: output radius fails in `18/20`, hidden internal modes in `10/20`, and modal `u`/`du` limits in `5/20` each; at shaft/tick 40 the phase-swept peaks are `3.07×` and `2.90×`. MPC's output-visible radius fails `<0.999` in `20/20`; its command effort stays within caps in this local mode screen. No conclusion that the plant itself is unreachable follows from these local linear tests.

The earlier report incorrectly attributed large command peaks from **open-loop plant eigenvectors** to the best LQI. That comparison was invalid because effort must be evaluated on the corresponding **closed-loop controller modes**. The report and JSON below replace those old claims; open-loop finite-horizon minimum-energy figures remain diagnostics only.

Machine-readable case results, closed-loop modes, PBH screens, minimum-energy estimates, LQI candidates, and PID/MPC comparisons are in [`diagnostics/stage3_feasibility.json`](../diagnostics/stage3_feasibility.json).

## Method and interpretation

- Five products and frozen ticks `40, 70, 85, 100` were analyzed. The target is strict output-visible `rho_out<0.999`; hidden internal modes may be neutral only within the unchanged `1e-8` tolerance. The configured command limits are `|u|≤1` and `|du|≤1` over a 100-tick modal response.
- The LQI sweep used `Q_integral={1,10,100}` and `R_du={0.01,0.1,1,10}`, with integral normalized output error and `u(t)=u(t−1)+du(t)`. The report separates (1) output stability `<1`, (2) margin `<0.999`, (3) `|u|`, then (4) `|du|`; it records the pole and peak-demand modes responsible for each result.
- Repeated poles are grouped before PBH observability/controllability rank tests; output visibility is assessed on an orthonormal eigenspace basis against a shared projection scale, and hidden unit modes with a Jordan defect are not treated as bounded-neutral. The representative LQI-augmented unit cluster has algebraic multiplicity `18`, control PBH nullity `2`, and observability PBH nullity `10`. Full, output-visible, and hidden-internal radii remain separate. The four output-gate candidates have hidden internal radii `1.000000000108–1.000000000349`, inside the unchanged `1+1e-8` tolerance; the remaining cases fail the spectral gate.
- The configured PID uses the saved per-product profile where available; MPC uses the model for that product. Both are linearized on the active unsaturated branch with the controller deadband disabled for taking the derivative, and include internal controller states and the previous command. This is a local benchmark, not nonlinear closed-loop acceptance.
- The finite-horizon controllability Gramian is represented by its reachability factor over 100 ticks for `[scaled plant deviation, previous u]`, with input `du`. It reports minimum `sum(du²)`, residual, `max|u|`, and `max|du|` for unit-norm modal targets. A minimum-energy peak over a limit is **not proof** that every constrained sequence is infeasible.
- Frozen-time state feedback omits output estimation, measurement noise, saturation, gain scheduling, product switching, and nonlinear S1–S4 acceptance. The 12/20 candidate count is only the predetermined weight sweep, not a global existence proof; the DARE PBH failure means these candidates are not certified LQI designs.

## Rosenbrock static-regulation structure at z=1

An additional diagnostic evaluates `R(1) = [[A-I, B], [C, 0]]` for the same five products and ticks `40, 70, 85, 100` (20 frozen-time cases). State deviations are scaled by the maximum absolute nominal state over the episode (floor 1), outputs by their time-varying tolerances, and normalized command coordinates are unchanged. The reported rank is a **numerical SVD rank** using relative tolerance `1e-8`; singular values and numerical rank depend on scaling and tolerance. The report's rank sensitivity is: at `1e-10`, rank `23` in `11/20` and `24` in `9/20`; at `1e-9` and `1e-8`, rank `23` in `20/20`; at `1e-7`, rank `22` in `10/20` and `23` in `10/20`. Thus the two very small directions are reproducible at the selected `1e-8` tolerance and adjacent `1e-9` tolerance, but the boundary cases at tighter/looser tolerances must be treated as numerically ill-conditioned—not as an exact-arithmetic proof.

| Result | Finding |
|---|---|
| Full 8-output Rosenbrock rank | `23/25` in `20/20` cases; nullity `2` in every case |
| Generic complex-frequency rank check | rank `25/25` at all three sampled generic complex `z` values in `20/20` cases; relative to this full rank, the z=1 matrix loses two ranks in all cases |
| Two smallest singular-value ranges | smallest `7.28e-12–2.82e-10`; second-smallest `9.75e-11–1.66e-8` |
| Largest output subset passing the z=1 servo-rank test | `6/8` in every case: `{x1,x2,x4,x5,x7,x8}`; `x3` and `x6` are excluded from this maximum integral-action candidate set |
| Exact unit modes | algebraic/geometric multiplicity `2/2`; associated right eigendirections are `X_turning` and `X_milling` |
| PBH controllability/observability at z=1 | full on the unit eigenspace in `20/20` cases; both unit modes are controllable and output-visible |
| Modes with `|lambda| >= 0.999` | `80/80` mode instances are `controllable_observable`; no uncontrollable-visible or unobservable-unstable near-unit mode was found |
| Modal amplitude factor over 100 ticks | `0.9999999999–1.0076677787` for the enumerated near-unit modes; this is a normalized eigenmode growth factor, not an absolute physical output-drift bound |

The right null directions involve separate turning and milling state/input blocks (dominantly `X`, `VB`, `TH`, and feed states); the corresponding left-null constraints involve state-balance rows and output combinations in `x1–x3` and `x4–x6`. Individual basis vectors can rotate inside a repeated null subspace, so the invariant conclusions are the nullity, singular values, and subspace participation—not a unique vector-by-vector causal attribution. The complete vectors and all case singular values are in [`diagnostics/rosenbrock_static_feasibility.json`](../diagnostics/rosenbrock_static_feasibility.json).

**Interpretation:** the current numerical evidence does **not** support the proposed explanation that two uncontrollable unit modes make all-channel regulation impossible. The sampled generic Rosenbrock rank is full (`25`), while z=1 has numerical rank `23` at the declared tolerance in all cases; this is evidence for two invariant-zero directions at zero frequency in the linearized model. It prevents certifying an independent eight-output integral servo under this linearization. The maximum six-output subset above is only a structural candidate for a reduced integrator; it is not a certified LQI. This rank result alone also does **not** prove that the particular vector of eight zero static errors is impossible for every disturbance: the nominal zero-error trajectory exists, and scenario-specific disturbance compatibility and finite-horizon nonlinear recovery have not been tested by this matrix calculation.

### Proposed criteria for supervisor review (not approved)

1. Keep all current numeric acceptance thresholds unchanged for now. Report the full Rosenbrock rank, singular values, left/right null subspaces, exact unit modes, and near-unit PBH classifications for each product/tick.
2. In a future reduced LQI candidate, add integral states only for `{x1,x2,x4,x5,x7,x8}` and use `x3`/`x6` in the ordinary performance/error-band objective without integral states. Recheck augmented PBH stabilizability/detectability, DARE existence, actuator and increment limits, then nonlinear S1–S4 response before making any claim.
3. If an output-visible uncontrollable unit/unstable mode is found in a later model or reduction, report its normalized output response over the fixed 100-tick horizon (including Jordan-block polynomial growth where applicable); do not label it harmless neutral drift or silently discard it. No such mode was found in the present 20-case near-unit screen.
4. Only if the fixed-horizon checks establish a structural lower bound for specific channels should channel-specific static criteria be proposed. Any approved threshold change must be frozen once and applied equally to CNN, PID, MPC, and the reference before new training/evaluation.

## SPC recalibration on fresh seeds (report-only)

The same delivery recalibrated the proposed EWMA shadow protocol with a 3% calibration Wilson-UCB target and a separate fresh seed block (`seed_base=2026120400`; 1,000 calibration and independent evaluation S4 episodes; 96 design episodes per S1–S3). The selected `lambda=0.30`, `L=3.7520`; calibration one-sided Wilson UCB95 was `2.985%`. Independent S4 results:

| Controller | EWMA signal episodes | Wilson UCB95 | Raw measured-K episode exits |
|---|---:|---:|---:|
| None | 2.6% | 3.564% | 78.3% |
| PID | 37.2% | 39.745% | 89.7% |
| MPC | 2.6% | 3.564% | 78.3% |

The reference `none` is below the proposed EWMA evaluation objective of 5% on this fresh run, while PID is not. This does **not** make EWMA an approved gate: it remains report-only pending supervisor review. The official raw-`K` criterion and its band/5% limit were not changed; its noisy S4 reference still exceeds that criterion substantially. Raw and true `K`, EWMA traces, alarm arrays, seeds and noise data are retained in [`diagnostics/spc_stage3_fresh_eval.json`](../diagnostics/spc_stage3_fresh_eval.json) and [`diagnostics/spc_stage3_fresh_eval.npz`](../diagnostics/spc_stage3_fresh_eval.npz). Do not use these evaluation seeds to retune `L`.

## Follow-up: bounded DC fit and six-output integral action

This follow-up tests the specific hypothesis that omitting integral action on `x3/x6` resolves the earlier eight-output LQI issue. It also solves a frozen-time steady-state least-squares problem for S1–S3, computes conditioning of the selected six-output Rosenbrock matrix, and repeats local pole calculations for PID/MPC/CNN with the corresponding `x3/x6` integrator/accumulator states disabled. All 20 product/tick cases (`5` products × `40,70,85,100`) are in [`diagnostics/servo_subspace_feasibility.json`](../diagnostics/servo_subspace_feasibility.json); the compact summary is reproducible with `tools/summarize_servo_subspace.py --compact`.

### Static S1–S3 feasibility

Residual norms below are Euclidean norms in normalized output coordinates (each output divided by its time-varying tolerance); `x3/x6` residuals are signed normalized channel errors. The optimization bounds constant normalized command by `|u|≤1`. “Unbounded required `|u|`” is the peak command of the unbounded least-squares solution, not an actuator-feasible command.

| Scenario | Eight-output constrained residual norm | `x3` residual (all 8 / selected 6) | `x6` residual (all 8 / selected 6) | Six-output constrained residual norm | Unbounded peak `|u|` (all 8 / selected 6) |
|---|---:|---:|---:|---:|---:|
| S1, persistent wear-rate disturbance | `50.95–6956.29` | `−95.24…−50.95 / −95.24…−50.95` | `0 / 0` | `8.92e-10–8902.76` | `3.66e4–3.69e7 / 15.28–74.03` |
| S2, one-tick impulse | DC formulation not applicable; impulse response is reported separately | — | — | — | — |
| S3, persistent cooling loss | `2.51e-10–1.51e-8` | `0 / 0` | `0 / 0` | `2.51e-10–1.51e-8` | `≈0.5000 / ≈0.5000` |

The six-output servo matrix has full row rank in `20/20` cases, but its condition number is `4.04e5–5.32e7`. The S1 bounded least-squares solutions also require scaled state deviations with peak magnitude `244–3996`; these are far outside a credible small-signal neighborhood. Therefore, the large S1 residuals and huge unbounded commands are evidence about this frozen linearization/actuator formulation, **not** a validated nonlinear lower bound on real S1 performance. The report field `bounded_input_state_equilibrium_exists` only means a state-balance solution exists under the command bound; it does not assert zero or acceptable output residual.

### Reduced LQI and masked controller poles

| Diagnostic | Result across 20 cases |
|---|---|
| Reduced augmented pair passes DARE stabilizability screen | `20/20` |
| Best reduced-LQI candidate has output radius `<1` | `20/20`, `rho=0.999891–0.999896` |
| Candidate meets unchanged strict `rho<0.999` | `0/20` |
| Best `<1` candidate's `|u|≤1` and `|du|≤1` modal screens | `20/20` each; peak ranges `|u|=0.153–0.706`, `|du|=1.89e-5–6.20e-4` |
| Existing staged `rho<0.999` then actuator gates | blocked in `20/20` at the earlier radius gate; no constrained-margin pass |
| PID, with x3/x6 integral states removed | output radius `1.000002–1.007302`; `<1` in `0/20` |
| MPC, with x3/x6 disturbance-estimator integrators removed | output radius `1.000006–1.000076`; `<1` in `0/20` |
| CNN, with x3/x6 command accumulators removed | output radius `1.071126–1.089817`; `<1` in `0/20` |

This rejects the narrow explanation that x3/x6 accumulators alone caused the PID/MPC/CNN radius failures. The reduced LQI candidate is output-asymptotically stable in the frozen model and its best `<1` candidates pass the modal command screens, but it does not attain the already-fixed `0.999` margin. In this staged procedure, `|u|` and `|du|` are not the blocker; the stricter radius gate is. No threshold was relaxed. The non-integrated x3/x6 objective here is only a zero-centred quadratic penalty, **not** a hard output-band constraint or an outside-band-only penalty.

**Conclusion / proposal for review:** keep Stage 4 and CNN training blocked. Review the poor conditioning and the validity of the S1 frozen-time local model, and decide whether the existing `<0.999` spectral margin remains the approved target; do not infer its infeasibility from this run. Any later band-aware x3/x6 design must be evaluated on the nonlinear plant and against the same frozen criteria before training or promoting weights. Production controllers, checkpoint and acceptance limits remain unchanged.

## Stop condition and next action

Stage 4 (CNN residual or training) remains **blocked**. The reduced six-output LQI counterfactual has now been run, but it misses the unchanged spectral margin in every case and has not been validated as output-feedback or on the nonlinear S1–S4 episodes. The next action is supervisor review of this evidence and of the S1 linearization's conditioning/validity—not more training. Do not treat the six-output subset as a certified controller or the static calculation as a nonlinear impossibility proof. Keep `controller_rl.pt` unchanged and do not revise acceptance limits before supervisor review.

The proposed SPC rule also remains subject to supervisor approval. If changed after review, freeze its parameters first and use a new independent evaluation seed range; continue reporting raw measured `K` separately.

## Reproduction commands (PowerShell)

```powershell
.\.venv-test\Scripts\python.exe tools\stage3_feasibility.py --output diagnostics\stage3_feasibility.json
.\.venv-test\Scripts\python.exe tools\analyze_rosenbrock.py --output diagnostics\rosenbrock_static_feasibility.json
.\.venv-test\Scripts\python.exe tools\servo_subspace_feasibility.py --output diagnostics\servo_subspace_feasibility.json
.\.venv-test\Scripts\python.exe tools\summarize_servo_subspace.py --compact
.\.venv-test\Scripts\python.exe -m tools.validate_spc --keys shaft --episodes 1000 --design-episodes 96 --noise-scale 1.0 --seed-base 2026120400 --calibration-target 0.03 --controllers none,pid,mpc --output diagnostics\spc_stage3_fresh_eval.json
```