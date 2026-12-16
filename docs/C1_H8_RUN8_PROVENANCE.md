# C1 H8 run-8 provenance

- Protocol status: author DRAFT; supervisor approval pending. H8 was evaluated only on the registered train-profile block; validation/independent-test remained sealed.
- Train-only result: [`../diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json`](../diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json), status `FAIL`.
- Pre-run H8 manifest SHA-256: `ffe84fcea288af0094cb86bef754d233b83d6047e325c35acfe7a381e2cbb051`; registry/result manifest bindings both match.
- Candidate checkpoint SHA-256 recorded/current: `97cbb6c4f3723b6d7cc7aa3c7e4c83c6c80defbe8e86ce5abc07c33f9202f926`; match confirmed.
- Read-only source audit verified all `10,076` frozen inputs: `0` mismatches and `0` missing files. JSON evidence: [`../diagnostics/c1_h8_run8_manifest_audit.json`](../diagnostics/c1_h8_run8_manifest_audit.json).
- A later post-run audit also verified all `10,076` inputs against the recorded manifest with `0` changed and `0` missing, and matched the checkpoint hash; holdout flags remain false. Evidence: [`../diagnostics/c1_h8_run8_manifest_postrun_audit.json`](../diagnostics/c1_h8_run8_manifest_postrun_audit.json).
- Final working-tree audit repeated the revision-6 comparison and again found `0` changed/missing inputs with the candidate checkpoint hash matching. Evidence: [`../diagnostics/c1_h8_run8_manifest_postrun_audit_revision2.json`](../diagnostics/c1_h8_run8_manifest_postrun_audit_revision2.json).
- Paired train-only evaluation seeds: `191,002,000–191,002,159`; profile-cluster bootstrap seed `191,004,000`, `10,000` replicates. The checkpoint is a research artifact only and did not pass H8 gates; production `controller_rl.pt` was not changed. CUDA and real equipment were not tested.