# C1 H8 — scenario-aware DAgger after H7 quiet-stratum stop

**Date:** 2026-12-10  
**Status:** author DRAFT, fixed before H8 profile rollout/training; supervisor approval pending.  
**Hypothesis:** explicit per-window process-scenario provenance allows balanced DAgger to include S4/no-special-cause student states even when the student’s measured output is outside the quiet band; this avoids H7’s empty all-channel-quiet DAgger stratum while retaining the existing per-channel in-band false-action mask.

## H7 result and H8 scope

- H7 remains `NOT EVALUATED / TRAINING PRECONDITION UNDEFINED`, not a controller FAIL/PASS: family BC completed, but its first DAgger corpus had `0/3,840` rows with all eight quiet masks true, so the preregistered H7 sampler could not construct a batch. H7 result/seed history remains immutable.
- H8 is a new author-DRAFT hypothesis, not a retry/reinterpretation of H7. It does not reuse H7/H6 learner checkpoints or their train/evaluation data as H8 training inputs. It reuses only the registered C1 G1 train-profile IDs and frozen PID expert gain registry; old learner checkpoints are paired evaluation comparators only.

## Scenario provenance and sampling

- Add one integer `scenario_id` (`S1..S5`) per history window to C1 training datasets, aligned with the episode/scenario that generated the measured history. This label is training metadata only and is never passed to the deployed actor.
- Keep `quiet_mask` unchanged: false-action loss applies only to channels/scans marked in-band by the original C1 rule. An S4 example outside that band remains a recovery state and receives the incremental-PID teacher label; H8 must never overwrite that label with zero action.
- Train from scratch with zero-initialized action head. Family BC: `8,000` updates on eight screen-qualified train profiles. DAgger: three rounds × `1,000` updates, each on student trajectories with expert relabeling.
- Balanced batches have 50% family-BC expert rows and 50% aggregated DAgger rows. Within each source, sample 50% S4 scenario rows and 50% non-S4 rows; sampling with replacement only inside a source stratum when needed. This replaces H7’s all-output-channel-quiet precondition with explicit cause provenance while preserving quiet-mask loss semantics.
- Loss weights, architecture, PID experts, actuator limits, evaluation gates, and profile set remain unchanged. No PPO or H6/H7 checkpoint initialization.

## One-run seed/budget ledger

- Exactly one H8 run; max `11,000` updates. Run/BC seed `192,000,000`, DAgger optimizer seeds `192,000,001–192,000,003`; no second scientific run.
- Fresh blocks: expert BC noise `191,000,000–191,000,159`; DAgger rollout noise `191,001,000–191,001,479`; train-only paired evaluation `191,002,000–191,002,159`; balanced-sampler RNG `191,003,000–191,003,002`; profile-cluster bootstrap `191,004,000–191,013,999`.
- All H8 blocks must be disjoint from every H5/H6/H7 block, validation, and independent-test blocks. Validation and independent-test stay sealed until all train-only H8 gates pass and one candidate is frozen.

## Gates/stop rules

- Preserve the existing gates: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, and one-sided profile-cluster LCB95 paired IAE improvement versus run-2 BC `>0`.
- Any undefined denominator/metric is `UNDEFINED`; any defined gate failure is `FAIL`. No threshold changes, post-result balancing changes, or second run.
- No validation or independent-test access during H8 training/debugging. A train-only `PASS` authorizes only the separately frozen validation step, not an automatic holdout opening. Real equipment/CUDA readiness is not claimed.