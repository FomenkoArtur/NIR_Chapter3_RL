# C1 H7 resume G1-screen binding amendment 33

**Date:** 2026-12-10  
**Status:** author DRAFT, before H7 round-1 recovery rollout; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_32_H7_RESUME_VERIFY.md`

## Record

- H7 resume revision 3 stopped before family-profile loading because `tools/freeze_c1_h7_resume.py` did not export `G1_SCREEN`, although the runner requires the frozen screen registry.
- No H7 profile was loaded for rollout, no DAgger dataset or optimizer update was created, and recovery block `186,000,000–186,000,159` remains reserved. The revision-3 technical result/manifest/registry are preserved.

## Revision-4 continuation

- Export the exact existing `diagnostics/c1_g1_train_profile_screen.json` path from the resume-freezer and include it in revision-4 frozen hashes.
- Preserve H7 run id/count, completed 8,000-update family-BC checkpoint/dataset, and all prior technical results. Do not retrain family BC.
- Revision-4 preflight must verify the screen/profile fingerprints and holdout-closed state before any DAgger rollout. Then use only the fresh round-1 recovery seed block; do not reuse the retired original round-1 block.
- No gates, budgets, or training objectives change. Another H7 technical stop consumes the only continuation; no third run is allowed.