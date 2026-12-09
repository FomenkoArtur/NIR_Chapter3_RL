# H4 B4 expert and baseline implementation status

**Protocol:** B4.0 with Amendments 1–5; author DRAFT, supervisor approval pending.
**Status:** expert/rollout implementation and design-only robust-PID tuning are complete; the registered one-use baseline qualification is `FAIL`, so learner sanity and later stages are stopped.

## Implemented baseline path

- `h4_b4_experts.py` supplies the class-specific incremental SIMC PI/PID laws, frozen nominal PID gains, class-specialist gains for cross-tuning, and the bounded RLS gain-scaling PID. The request is incremental; the B4 environment alone applies `|u|<=1` and `|du|<=0.25`.
- `h4_b4_rollouts.py` supplies paired seeded profile/scenario rollouts, reference excitation, AR(1) sensor noise, the exact S1–S5 disturbances, profile fingerprints, divergence detection, and the registered quiet-exposure FA definition.
- `tools/tune_b4_baselines.py` uses the 24 design profiles and the fixed CMA-ES budget to tune one common PID triplet, then writes a hash-bound expert registry. It is development-only and refuses to overwrite an existing registry/report.
- `tools/qualify_b4_family.py` evaluates fixed, retuned, robust, and RLS PID baselines; it reports the profile-cluster ratio-of-means CI, the 4×4 class cross-tuning matrix, and paired summaries excluding B. It validates protocol/source hashes, refuses report overwrite, and only accepts the qualification split; control/final are sealed by the environment.

## Gates and access status

- The one-use baseline family gate is the lower one-sided 95% profile-cluster-bootstrap bound of `mean(IAE_fixed)/mean(IAE_retuned)>=1.5`, with zero matched-expert divergence and all 12 off-diagonal class cross-tuning lower bounds `>=1.5`.
- B is explicitly synthetic. A defined B-involved cross-tuning failure excludes B and stops the registered four-class learner gate; an undefined estimate remains `UNDEFINED`, not PASS.
- The one-use qualification's aggregate ratio passed (`fixed/expert mean IAE=206.7002/99.4244`, LCB95 `1.9582`, expert divergence `0/60`), but 4/12 off-diagonal cross-tuning cells failed. B is excluded by the registered rule; the A/C/D diagnostic submatrix also has two failures. Full matrix and exact intervals: [`H4_B4_BASELINE_QUALIFICATION_RESULT.md`](H4_B4_BASELINE_QUALIFICATION_RESULT.md).
- Robust-PID design tuning used 24 profiles × S1–S5 and the full 1,000-evaluation CMA-ES budget. The selected common triplet is `kp=0.3719395746`, `ki=0.04300220035`, `kd=0.1236569095`; design mean IAE was `101.7855192`, divergence `0/120` scenario episodes. This is a comparator selected only on design data, not evidence that B4 qualifies.
- Frozen registry SHA-256: `46d2ce8b18e060e5a57a9055fee678d09470a46097a2fd6b2a27dda6650c0573`; machine-readable tuning result: `diagnostics/h4_b4_baseline_tuning_design_20261209.json`.
- The first direct-file launcher invocation failed at import before profile generation (`ModuleNotFoundError: h4_b4_experts`); no profile/optimizer seed was consumed. The successful tagged invocation used the module entry point. Both launch outcomes are recorded in `diagnostics/h4_b4_baseline_tuning_attempts_20261209.json`.
- Learner sanity/training, control/final, Level-2 transfer, and `N=300` remain `NOT RUN` after the defined baseline FAIL. No production checkpoint is modified.
- Before any run, the current code/config/protocol commit must be pushed and tagged with a unique `prereg-B4-*` tag; generated registry/qualification JSON records exact source and protocol hashes.
- Software verification on the hash-restored tree: `pytest 508 passed, 1 xfailed`; offscreen `check_gui.py` passed with 11 tabs/components; `pip check` reported no broken requirements. These results validate software only and do not override the baseline qualification FAIL.