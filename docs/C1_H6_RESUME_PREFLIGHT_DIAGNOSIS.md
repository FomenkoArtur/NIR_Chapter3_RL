# C1 H6 run-6 resume preflight

**Status:** read-only provenance check PASS; no optimizer update or held-out evaluation occurred.

- The completed family-BC checkpoint is at update `8,000`, seed `182,000,000`, and its source-hash map exactly matches the original H6 manifest.
- The checkpoint, saved family-BC dataset, and registry all agree on dataset SHA-256 `224f43b72b9b775164baba199e0224bf8e30392b8c3d3cfba92bbe1fff6b77f8`; the NPZ file hash also matches.
- The DAgger-round-1 dataset contains `3,840` validated windows; file hash and registry hash match. No DAgger-round-1 optimizer checkpoint/update summary exists yet.
- The initial H6 technical failure remains recorded (missing seed constant); validation and independent-test blocks remain unopened.

Machine-readable evidence: [`../diagnostics/c1_h6_resume_preflight_audit.json`](../diagnostics/c1_h6_resume_preflight_audit.json).