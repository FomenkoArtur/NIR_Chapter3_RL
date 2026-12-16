# C1 G1 provenance recovery amendment 6

**Date:** 2026-12-09  
**Status:** author DRAFT, before fresh parity/precheck/learner activity; supervisor approval pending.  
**Purpose:** replace an unverifiable screen-report file hash in G1 revision 3 without changing any observed baseline data or scientific rules.

## Record

- Read-only verification of the create-only G1 revision-3 manifest found a mismatch for `docs/C1_G1_TRAIN_SCREEN.md`; all other frozen source, test, profile-fit, baseline-screen and parity hashes matched.
- Git reports this report as untracked, so its exact bytes at revision-3 freeze cannot be restored from Git history. Revision-3 manifest/registry remain immutable history; no existing hash is rewritten or represented as verified.
- Revision-3 fresh PID parity did run and passed on `171,003,000–171,003,004`; its output is in the consumed revision-3 registry. No baseline precheck, CNN output, learner update, validation result or independent-test metric was produced.

## Revision-4 continuation

- Create a new create-only G1 revision-4 manifest and registry from the current source/report bytes. Include revision-3 manifest/registry and all original G0/G1 baseline screen, profile-fit and parity evidence.
- Preserve the same G1 `attempt_id`, `attempt_count=1`, baseline screen `39/40 PASS`, selected profile IDs `0–7`, and G0 `PASS`; do not rerun or retune those baselines.
- Revision-3 parity block `171,003,000–171,003,004` is consumed and retained as historical PASS. Revision 4 reserves a fresh parity-only block `171,004,000–171,004,004` and fresh baseline-precheck evaluation blocks `171,000,000–171,002,159`. The superseded `161,002,020–161,002,039`, `161,003,000–161,003,159`, and `161,005,000–161,005,159` ranges remain closed and are never reused.
- The updated report is documentation of the already-recorded train-only screen, not an outcome used for profile selection. No gate, objective, budget, architecture, split or seed value changes.
- Only after revision-4 hashes and registry preflight pass may the already-authorized same G1 sanity attempt run. Independent validation/test remain sealed until later registered gates.