# H4 B4 baseline-only family qualification result

**Date:** 2026-12-09
**Status:** `FAIL` — stop before any learner/sanity stage under the frozen B4 rule.
**Pre-run code/tag:** `acdc56ad65ead0b5015bb0704487d1dc5b78b46b`, `prereg-B4-20261209-family-qualification`.
**Protocol:** B4.0 with Amendments 1–5; author DRAFT, supervisor confirmation pending.
**Machine-readable result:** `diagnostics/h4_b4_family_qualification_B4_20261209_run1.json`.

This was one baseline-only qualification run using the preregistered 60 mixed profiles, five paired S1–S5 scenarios, and the 40-profile cross-tuning blocks. It did not use learner results to select profiles or modify ranges. All IAE ratios are ratios of means with a 10,000-replicate profile-cluster bootstrap; scenarios are paired repeats within the profile, not independent samples.

## Overall baseline screen

| Baseline | Mean profile IAE | Mean FA | Diverged profiles |
|---|---:|---:|---:|
| Fixed nominal PID | `206.7002` | `0.2751` | `0/60` |
| Retuned class expert | `99.4244` | `0.3188` | `0/60` |
| Unified CMA-ES family PID | `101.3420` | `0.0047` | `0/60` |
| RLS-PID | `216.6916` | `0.2726` | `0/60` |

The baseline family ratio `mean(IAE_fixed)/mean(IAE_retuned)` is `2.0790`, with one-sided 95% lower bound `1.9582` (`PASS` for that component). The lower bound without B-channel contributions is `1.7421`, also above `1.5`. Matched experts had zero divergence. These facts show a baseline performance gap, but do not override the separate cross-tuning requirement. FA values are descriptive at this stage and are not an additional baseline qualification gate.

## Cross-tuning matrix

Each cell is the one-sided 95% lower bound of the ratio `mean(IAE(source-class PID on target class) / mean(IAE(target expert))` across 40 target-profile clusters. Off-diagonal cells require `>=1.5`; diagonal values are references only.

| Target class ↓ / source PID → | A lag | B delay (synthetic) | C two-lag | D oscillator (synthetic) |
|---|---:|---:|---:|---:|
| A lag | `1.855` (reference) | `1.606` PASS | `1.673` PASS | `1.302` **FAIL** |
| B delay (synthetic) | `4.116` PASS | `1.194` (reference) | `2.066` PASS | `3.639` PASS |
| C two-lag | `3.359` PASS | `1.002` **FAIL** | `1.815` (reference) | `7.566` PASS |
| D oscillator (synthetic) | `1.988` PASS | `0.456` **FAIL** | `1.064` **FAIL** | `1.058` (reference) |

The four defined failures are `D→A` (`1.302`), `B→C` (`1.002`), `B→D` (`0.456`), and `C→D` (`1.064`). There are no undefined cross cells and no cross-profile expert divergences. B is therefore `EXCLUDED_BY_REGISTERED_BASELINE_RULE`. Even the diagnostic A/C/D submatrix retains `D→A` and `C→D` failures, so excluding B does not qualify an alternate three-class family.

## Decision and stop

- B4 baseline family qualification: **FAIL**. The aggregate fixed-versus-retuned gap passed, but the preregistered class cross-tuning gate failed `4/12` off-diagonal cells.
- B class disposition: **EXCLUDED_BY_REGISTERED_BASELINE_RULE**. Its original delay-dominant prior remains labeled synthetic; the ODE `T=120` boundary result is not used as a parameter.
- Privileged teacher/student implementation may exist in the repository, but B4 learner sanity, training, validation selection, Level 1, Level 2, control/final, and `N=300` were **NOT RUN** under this result. A reduced A/C/D learner study needs a new preregistration before any run.
- No gates or parameter ranges were adjusted after seeing qualification outcomes. Production weights were not modified; real equipment and CUDA were not tested.