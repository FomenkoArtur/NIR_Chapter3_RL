# C1 G1: baseline-only train-profile screen

**Status:** `PASS` for the predeclared profile-eligibility screen; no CNN output was read.  
**Protocol:** author DRAFT, supervisor confirmation pending.  
**Seed block:** train profiles `152,000,000–152,000,039`; 4 paired evaluation-noise repeats/profile/scenario.  
**Scope:** baseline-only train profile screening; this document contains no learner results.

## Selection rule and result

The registered rule selects only profiles with per-profile `mean IAE_fixed / mean IAE_switch-aware-profile-tuned >= 1.15`, positive gap and zero matched-PID divergence. The matched PID uses the tuned initial gains and switches to independently tuned target-profile gains at tick 100 in S5; the fixed robust PID gains do not change. Selection is baseline-only, in ascending profile-seed order.

- `39/40` profiles qualified; no matched-PID divergence was observed in the screen.
- The first eight eligible profiles were selected: `152,000,000–152,000,007`. Their fixed/profile-tuned IAE ratios ranged from `1.2229` to `1.4555`.
- On S4, fixed PID `FA=0` for each selected profile. Switch-aware profile-tuned PID S4 FA ranged from `0.0370` to `0.1526`, above the absolute `0.02` reference target on all eight selected profiles.
- The screen provides no CNN result, confidence interval for the target family, validation result, or independent test. It is not the independent C1 G2 assessment.

## Methodological distinction and next action

The G0 baseline qualification used its frozen profile-tuned comparator without a mid-episode gain change. This G1 train-only screen separately evaluates the explicitly registered S5 switch-aware matched comparator. Both results are retained; they answer different baseline questions and neither includes a CNN.

The observed S4 difference is the baseline-only motivation for Amendment 4's quiet-action training loss. It does not change `FA<=0.02`, profile-selection thresholds, G1 closure thresholds, or any result. This screen uses no CNN output. Subsequent overfit/family/DAgger sanity is limited to separately registered train-only data; validation and independent-test profiles are not represented in this screen.

Machine-readable rows, seeds, profile fingerprints and per-scenario metrics are in [`../diagnostics/c1_g1_train_profile_screen.json`](../diagnostics/c1_g1_train_profile_screen.json).