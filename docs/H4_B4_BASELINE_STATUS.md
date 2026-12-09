# H4 B4 expert and baseline implementation status

**Protocol:** B4.0 with Amendments 1–5; author DRAFT, supervisor approval pending.
**Status:** implementation is prepared; design-only CMA tuning and the one-use baseline qualification are `NOT RUN`.

## Implemented baseline path

- `h4_b4_experts.py` supplies the class-specific incremental SIMC PI/PID laws, frozen nominal PID gains, class-specialist gains for cross-tuning, and the bounded RLS gain-scaling PID. The request is incremental; the B4 environment alone applies `|u|<=1` and `|du|<=0.25`.
- `h4_b4_rollouts.py` supplies paired seeded profile/scenario rollouts, reference excitation, AR(1) sensor noise, the exact S1–S5 disturbances, profile fingerprints, divergence detection, and the registered quiet-exposure FA definition.
- `tools/tune_b4_baselines.py` uses the 24 design profiles and the fixed CMA-ES budget to tune one common PID triplet, then writes a hash-bound expert registry. It is development-only and refuses to overwrite an existing registry/report.
- `tools/qualify_b4_family.py` evaluates fixed, retuned, robust, and RLS PID baselines; it reports the profile-cluster ratio-of-means CI, the 4×4 class cross-tuning matrix, and paired summaries excluding B. It validates protocol/source hashes, refuses report overwrite, and only accepts the qualification split; control/final are sealed by the environment.

## Gates and access status

- The one-use baseline family gate is the lower one-sided 95% profile-cluster-bootstrap bound of `mean(IAE_fixed)/mean(IAE_retuned)>=1.5`, with zero matched-expert divergence and all 12 off-diagonal class cross-tuning lower bounds `>=1.5`.
- B is explicitly synthetic. A defined B-involved cross-tuning failure excludes B and stops the registered four-class learner gate; an undefined estimate remains `UNDEFINED`, not PASS.
- Robust-PID tuning, expert-registry generation, baseline qualification, learner sanity/training, control/final, Level-2 transfer, and `N=300` are all `NOT RUN` at this status snapshot. No production checkpoint is modified.
- Before any run, the current code/config/protocol commit must be pushed and tagged with a unique `prereg-B4-*` tag; generated registry/qualification JSON records exact source and protocol hashes.