# C1 H6 run-6 failure diagnosis

**Scope:** read-only analysis of frozen train-only H6 results and update summaries. No rollout, optimizer, validation or independent-test data were run.

## H6 result

- The family-BC stage completed `8,000` updates. Its action loss fell from `0.2365` to `0.0674`; final parameter/class/quiet-action losses were `0.0630/0.00076/0.5437`.
- Three DAgger rounds completed `1,000` updates each. End-of-round action losses were `0.1323`, `0.1683`, `0.2095`; quiet-action losses were `0.8576`, `1.3547`, `0.4857`. The action loss rose across DAgger rounds relative to family BC, a warning of imitation drift/forgetting; this is a correlation, not a proved cause.
- In paired train-only evaluation, DAgger IAE improved over the family-BC policy on all eight profiles, but the mean H6 DAgger IAE was `641.68` versus fixed PID `289.41` and profile-tuned PID `223.50`. Thus DAgger helped its BC initialization but did not make the plant controlled by the preregistered gates.
- Compared with run-2 BC, mean paired IAE improvement was `54.61`, but its profile-cluster one-sided LCB95 was `−7.82`; only six of eight profile differences were positive. H6 DAgger S4 FA exceeded `0.02` on seven profiles, maximum `0.0651`; no divergence was observed.
- H6 closures were overfit `−4.4774` and family `−5.3444`; H6 is a defined train-only **FAIL**. Holdouts remain sealed.

## Diagnostic interpretation for H7

H6 DAgger reduces IAE versus its own family-BC starting point, but it is still substantially worse than fixed/matched PID and produces excessive quiet-channel actuation. The H6 DAgger training pool contains the original family-BC corpus plus up to three aggregated policy-trajectory corpora; by the last round, DAgger data numerically dominate the expert demonstrations. Balanced replay and explicit sampling of all-quiet windows are a plausible H7 intervention, but the H6 evidence does not prove that imbalance caused the failure. H7 must remain a new author-DRAFT hypothesis with unchanged acceptance gates, one fresh run and no holdout access until train-only gates pass.

Machine evidence: [`c1_h6_eval_recovery_result.json`](../diagnostics/c1_h6_eval_recovery_result.json) and update summaries under `checkpoints/c1_h6_family_bc_dagger_run6/`.