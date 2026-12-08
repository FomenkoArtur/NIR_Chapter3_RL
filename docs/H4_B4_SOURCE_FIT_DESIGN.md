# H4 B4 full-ODE source-fit design result

**Date:** 2026-12-09
**Result type:** deterministic design-only source fit; not baseline qualification, learner evaluation, or plant validation.
**Code:** `prereg-B4-20261209-identification-code-v2`, commit `28fd50e`.
**Protocol:** B4.0 with Amendments 1–2; Amendment 2 SHA-256 `03fca5b7c1b9931a6156eb32e0021a3bf27679bb377e8305654630f24647ce8f`.
**Machine-readable report:** `diagnostics/h4_b4_source_ranges_design_20261209.json`.

## Design and provenance

The fit used paired command-step responses from all five products in `plant_equations.PRODUCTS`, operating ticks `40,70,85,100`, command amplitude `±0.05`, and an 80-tick response window. A separate `±0.025` response set was retained as a descriptive amplitude check. The fitter used the preregistered class-to-output map and did not inspect learner, validation, control, or final results. It is a deterministic fit of a synthetic full-ODE model, not calibration against physical measurements.

Source hashes recorded by the fitter:

- `plant_equations.py`: `78c1b5a0635fac97551151c503e12725913075de90a2a8336d647cffb171b1fc`
- `tools/identify_reduced_model.py`: `b94ffec0123fb600a59e37be8b17c5ec7560fcac82e78a6119ed5960914be1d7`
- `tools/identify_b4_source_ranges.py`: `3d96ce2dbfee6264f979cc3458ce60beeb580ac99fad3ff2bf8765531f285100`
- `plant_reduced_b4.py`: `e257bcd8a2598ebebacb5f3791fceac337fde00f5d7954600ca59dfe370828db`

## Observed source fits

| Class / source outputs | Source estimates | Fit diagnostics | Frozen interpretation |
|---|---|---|---|
| A / `x7,x8` | `|K|=0.00496..5.248`, `T=0.25..73.71`, `theta=0..18` | median NRMSE `0.1267`, maximum `0.3121`; `18/40` delays at a grid boundary | Do not treat the full fitted envelope as a well-identified thermal prior; delay and fit quality vary by product/tick. |
| B / `x1,x4` | `|K|=17.838..25.946`, `T=120` in `40/40`, `theta=4` | median NRMSE `0.022925`; all `40/40` time constants hit the estimator's upper bound | `K` and `T` are not separately identified by this finite response window. The fitted behavior is slow/ramp-like, not the preregistered delay-dominant class with starting `T=1..4`. |
| C / `x2,x5` | `|K|=1.147..4.596`, `T1=0.627..3.000`, `T2=0.628..4.043`, `theta=0..1.5` | median NRMSE `0.01485`, maximum `0.30825`; `20/40` delays at a grid boundary | Some fits are good, but the full envelope includes poor fits and boundary-sensitive delays. |
| D / `x3,x6` | Kept at synthetic design prior | `0/40` fits satisfy the frozen oscillatory signature; neither vibration channel meets it | D is an explicit synthetic extension, not a model class identified from this full ODE. |

The response matrix contains the individual per-product/tick results and fit residuals. The `K x3`/`theta x3` expansions are shown in the JSON only as candidate arithmetic; **no source envelope is frozen by this report**.

## Decision status

- Source-response computation: `COMPLETE` for the one registered deterministic design pass.
- Fit-derived B4 training/final ranges: `UNDEFINED / NOT FROZEN`.
- Class-family baseline qualification and cross-tuning matrix: `NOT RUN`.
- Teacher/student, sanity, learner training, validation, control/final, Level-2 transfer, and `N=300`: `NOT RUN`.
- The B4 family remains blocked before qualification because class B's fit hits the time-constant ceiling in every case and conflicts with the registered delay-dominant `T=1..4` characterization; A/C also have substantial boundary/fit-quality issues. No convenient finite range has been inferred from the optimizer ceiling.

The next step requires a hash-bound pre-qualification decision on how class B should be represented: retain a source-relative slow-lag model and revise its physical interpretation, explicitly label the delay-dominant B prior as synthetic rather than ODE-identified, or stop and redesign the reduction. Any choice must remain baseline/design-only, preserve the current results, and be recorded before baseline qualification. No CNN outcomes or holdout profiles may be used for that decision.