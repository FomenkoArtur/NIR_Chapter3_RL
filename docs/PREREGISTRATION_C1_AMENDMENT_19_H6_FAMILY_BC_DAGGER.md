# C1 H6 — family BC followed by DAgger

**Date:** 2026-12-10  
**Status:** author DRAFT, fixed before H6 training; supervisor approval pending.  
**Hypothesis:** a fresh cross-family behavior-cloning initialization followed by DAgger on the student’s own trajectories will control the eight baseline-qualified hard profiles, unlike the single-profile BC initialization in G1/H5. This is a new post-hoc hypothesis; prior G1/H5 outcomes remain unchanged.

## Historical controls and model

- G1 run 1 is technical failure after 100 updates; G1 run 2 and H5 recovery run 5 are defined train-only FAILs. Do not overwrite or use them as training targets.
- Train one new C1 shared cross-channel CNN from its registered zero-initialized action head; the deployment actor sees only its history input. Use the same frozen profile-tuned incremental PID experts (initial/S5 tick-100 target-gain switch), G0 fixed PID baseline and run-2 BC as a paired comparator. No production checkpoint is loaded or replaced.
- Use only selected train profiles `152,000,000–152,000,007`; their profile-specific gains are frozen in the G1 screen fit registry. No profile retuning occurs in H6.

## Fixed single-run schedule

- One H6 run, maximum `11,000` optimizer updates: family expert BC `8,000` updates, then three DAgger rounds of `1,000` updates each; batch `128`, learning rate `1e-3`, same C1 action/parameter/class/S4-loss weights. No PPO.
- Run/BC seed `182,000,000`; DAgger update seeds `182,000,001–182,000,003`. No fourth optimizer seed or second H6 run is allowed.
- Family teacher-demonstration noise `181,000,000–181,000,159` (8 profiles × 5 scenarios × 4 repeats); DAgger rollout noise `181,001,000–181,001,479` (8 × 5 × 3 rounds × 4); paired train-only evaluation `181,002,000–181,002,159` (8 × 5 × 4); profile-cluster bootstrap `183,000,000–183,009,999`.
- The run-2 BC and H5 DAgger checkpoints are frozen comparators only; the candidate is evaluated paired against them and against fixed/profile-tuned PID on identical H6 evaluation seeds.

## Train-only decision gates

- Overfit closure on the first selected profile `>=0.90`, with a positive fixed-PID/profile-tuned-PID denominator and no divergence.
- Family ratio-of-means gap closure `>=0.70` across all eight profiles, with no divergence and maximum S4 false-action rate `<=0.02`.
- H6 DAgger must improve paired mean IAE versus run-2 BC: one-sided 95% profile-cluster bootstrap lower bound of `IAE_run2_BC - IAE_H6_DAgger` must be `>0`.
- First defined gate failure is `FAIL`; non-positive/undefined denominator or non-finite metric is `UNDEFINED`. No threshold changes, seed retries, or checkpoint selection from validation/test are permitted.

## Freeze and stop rules

- Before any H6 profile rollout or optimizer update, create a create-only SHA-256 source/protocol/seed manifest and reserved registry. Include G0/G1/H5 outcomes, profiles/gain registry, C1 source/tests and all seed-disjointness checks.
- Checkpoint and per-update summaries are atomic and resumable within this single run; record source/checkpoint hashes, profile IDs, noise seeds, update, wall time and memory. A technical interruption consumes the one H6 run; no second run.
- Validation selection and the one-use `N>=300` independent-test certificate are allowed only after all train-only H6 gates PASS and the sole candidate is frozen. Otherwise keep validation/independent-test sealed.
- No real-equipment, CUDA, or factory-readiness claim follows from this synthetic family.