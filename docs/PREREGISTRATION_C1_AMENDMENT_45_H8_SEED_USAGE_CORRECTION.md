# C1 H8 sampler-seed usage correction amendment 45

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 round-3 balanced sampling; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_44_H8_DETERMINISTIC_RECONSTRUCTION.md`

## Correction to H8 run-8 history

- The frozen H8 run-8 traceback is `IndexError: tuple index out of range` at `H8.BALANCED_SAMPLER_SEEDS[round_index]` for round index 2. Python raised while evaluating the sampler argument, before `scenario_balanced_replay()` was called.
- Therefore the round-3 balanced dataset was **not** generated in memory, no balanced-sampler draw occurred, and seed `191,003,001` remains reserved. Amendments 43/44 incorrectly described a NameError/constructed sample; preserve them unchanged as superseded drafts and use this correction for the active protocol.
- DAgger round-3 rollout data was saved; optimizer seed `192,000,003`, H8 train-only evaluation and bootstrap remain unused. No validation/independent-test data were opened.

## Revision-3 same-run continuation

- Correct the sampler mapping to the already frozen block: rounds 1/2 retain seeds `191,003,000` / `191,003,002`; round 3 uses the still-reserved seed `191,003,001` exactly once.
- Revision 3 preserves the same run-8 checkpoints/data and adds this correction/source hash. It must not require a precomputed balanced-round-3 dataset; the resumed learner creates it once from the saved family-BC and DAgger sources, saves hashes atomically, then trains only DAgger round 3 with optimizer seed `192,000,003`.
- No gates, thresholds, training data, or budgets change; evaluation/holdouts remain closed until round 3 is complete.