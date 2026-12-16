# C1 H7 run-7 DAgger collector recovery amendment 31

**Date:** 2026-12-10  
**Status:** author DRAFT, before H7 DAgger round-1 collection/update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_30_H7_BALANCED_DAGGER.md`

## H7 run-7 technical state

- Family BC completed at `8,000` updates and its checkpoint/dataset/update ledger are saved.
- The run stopped before any DAgger environment rollout because the collector was passed a seed matrix but treated it as a scalar round index. No DAgger dataset or optimizer update was produced.
- The first planned round-1 block `185,001,000–185,001,159` was marked consumed before collection began; retire it permanently and do not replay it. DAgger optimizer seed `188,000,001` remains unused.

## Same-run continuation

- Correct the collector API to accept the already generated per-profile/scenario/repeat seed matrix. H7 revision-1 manifest/registry and run-7 technical result remain immutable.
- Create H7 revision-2 manifest/registry containing the H7 run-1 failure, completed BC checkpoint/dataset, and exact update ledger. Preserve `run_id=7`, `run_count=1`, and the completed `8,000` BC updates.
- Allocate a fresh round-1 rollout block `186,000,000–186,000,159`; round-2/3 rollout blocks remain `185,001,160–185,001,479`. Reuse only the saved BC model state; do not rerun BC or alter the zero-head initialization history.
- Continue the same H7 run with DAgger update seeds `188,000,001–188,000,003`; evaluation block `185,002,000–185,002,159` and bootstrap `185,004,000–185,013,999` remain reserved until training completes.
- Read-only revision-2 preflight must pass before H7 round-1 rollout. Another technical failure consumes run 7; no second scientific run is allowed by this amendment.