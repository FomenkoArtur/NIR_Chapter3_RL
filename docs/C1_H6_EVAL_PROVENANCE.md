# C1 H6 evaluation provenance

**H6 train-only aggregation status:** `FAIL`; see [`C1_H6_EVAL_RECOVERY_RESULT.md`](C1_H6_EVAL_RECOVERY_RESULT.md). No validation or independent-test block was opened.

- Evaluation manifest SHA-256: `e57f13c4daa0e82b522978b3bb790eacb831b663a6f6cd8406abb25b622b7a25`.
- Candidate checkpoint SHA-256: `c4328fc8ddc1218f9e38b6841d8c870d09f75b04cc0f61fa0bf00ebc5f25c77d`.
- All eight paired profile rows use fresh train-only noise `184,000,000–184,000,159` and match the frozen manifest/seed ledger.
- The evaluation runner saved all profile rows, then stopped at final gate aggregation with `NameError: H6 is not defined`. The missing gate summary was reconstructed deterministically from the saved rows using the already registered bootstrap seed; no rollout or controller was rerun.
- Source audit reports `POST_RUN_TEST_CHANGE` for `ensemble/acceptance/test_c1_h6_eval_recovery.py`, whose CLI smoke assertion was added after the evaluation freeze. The evaluation runner, model, plant, training, and metric code still match the frozen manifest.