# C1 H5 — one-run DAgger rescue after G1 overfit FAIL

**Date:** 2026-12-09  
**Status:** author DRAFT, before run 3; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1.md` and G1 Amendments 3–11.  
**Hypothesis:** the run-2 supervised learner fits expert actions on collected windows (`train R²=0.9396`) but fails closed loop (`closure=−5.6395`) because learner-state distribution differs from expert demonstrations; DAgger relabeling on the learner’s own trajectories improves family control.

## Historical results retained

- Run 1 remains `NOT EVALUATED / TECHNICAL FAILURE` after 100/2,000 updates; no checkpoint was saved.
- Run 2 remains a defined G1 overfit `FAIL` (`closure=−5.6395`, mean `IAE_fixed/profile-tuned/CNN=278.40/194.56/751.20`, divergence `0/1`, S4 CNN FA `0.0273`). Its train-window action-fit audit is a diagnostic only; it is not evidence of closed-loop quality.
- G1 family/DAgger did not run under its fail-closed rule. H5 is a separately labelled post-hoc hypothesis and does not change or overwrite G1 results.

## One remaining run and fixed procedure

- Maximum one H5 learner run: registered run identifier `165,003,002`; warm-start from the run-2 BC checkpoint `checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt`; do not initialize from or replace production weights. DAgger update RNG seeds are separately fixed to `178,000,000–178,000,002`, one per round.
- Use only the same eight baseline-qualified train profiles `152,000,000–152,000,007`, the fixed G0 robust PID, and the screen-frozen profile-tuned initial/S5-switch PID teacher. CNN inference remains history-only; teacher receives the privileged S5 gain switch at tick 100 only to generate labels.
- Perform exactly three DAgger rounds, `1,000` optimizer updates/round, batch `128`, same C1 multitask/action/parameter/class/S4-loss weights. Relabel policy-generated histories with the profile-tuned teacher; aggregate the three fresh rounds. No PPO or gain-envelope changes.
- DAgger rollout sensor-noise block: `175,000,000–175,000,479` (8 profiles × 5 scenarios × 3 rounds × 4 repeats). Paired train-only evaluation block: `176,000,000–176,000,159` (8 × 5 × 4); it is disjoint from all prior blocks and from validation/independent-test. Compare run-2 BC and run-3 DAgger on exactly these same paired evaluation seeds.
- Stop after any technical failure or the single H5 run; no run 4. Checkpoints and update summaries are atomic and record run seed, source/parent checkpoint hashes, profile fingerprints, noise seeds, update, wall time and memory.

## H5 decision gates (train-only)

- **Overfit:** on the first selected profile, gap closure `>=0.90`, positive denominator, no divergence.
- **Family:** ratio-of-means gap closure `>=0.70` over all eight profiles; no divergence; maximum per-profile S4 FA `<=0.02`.
- **DAgger rescue:** one-sided 95% profile-cluster bootstrap lower bound of the paired mean IAE improvement `IAE_run2_BC - IAE_run3_DAgger` must be `>0` across the eight profiles, in addition to the registered overfit/family/no-divergence gates. Report all profile-wise differences and S4 FA. If the denominator/CI is undefined, report `UNDEFINED`; do not infer rescue.
- A defined fail at overfit, family, false-action, or paired-improvement gate stops H5 as `FAIL`; an undefined denominator is `UNDEFINED`, not PASS. Do not open validation/test or change thresholds.

## Freeze and post-run sequence

- Before loading run-2 checkpoint for a learner update, create a revision-specific SHA-256 manifest covering this DRAFT, parent protocols, run-1/2 result/checkpoint hashes, C1 plant/rollout/policy/training/evaluator/tests and fresh H5 seed registry. Read-only preflight must confirm the new noise ranges are disjoint and independent-test blocks sealed.
- Only a train-only H5 PASS may proceed to the parent validation selection protocol. A validation-qualified single candidate may then be frozen for the one-use independent test; otherwise stop. This amendment itself neither opens validation/test nor authorizes the statistical certificate.