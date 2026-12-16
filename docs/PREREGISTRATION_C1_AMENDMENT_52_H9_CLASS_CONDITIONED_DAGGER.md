# C1 H9 — history-inferred class-conditioned DAgger

**Date:** 2026-12-11  
**Status:** author DRAFT, before H9 data collection/training; supervisor approval pending.  
**Hypothesis:** an auxiliary per-channel class estimator learned from deployment history, whose predicted class probabilities condition the action head, improves generalization across process classes without feeding privileged class labels to the deployed actor.

## H8 evidence motivating the new hypothesis

- H8 scenario-aware balanced DAgger completed one train-only run but failed its unchanged gates: overfit/family closure `−3.7608/−5.7604`, paired-IАE LCB95 `−32.7146`, S4 FA max `0.0596`, divergence `0/8`.
- H8 action loss rose from family-BC `0.0723` through DAgger rounds to `0.1570`; the class head was trained only as an auxiliary output and its predictions did not condition action selection. This motivates H9’s distinct class-conditioned action architecture; causality is a hypothesis, not a proven H8 failure cause.
- H5/H6/H7/H8 checkpoints and datasets are evaluation comparators/provenance only; H9 starts from a fresh zero-action head and does not use any prior learner output or prior learner data for training.

## H9 policy and training procedure

- Deployment input remains history-only `(measured output, error, applied input)`; no true `scenario_id`, plant parameters, expert gains, or privileged class labels are actor inputs.
- `C1H9CNN` keeps the shared temporal encoder, parameter/class auxiliary heads, and a zero-initialized action head. The action head receives the temporal latent plus the model’s own predicted per-channel class probabilities (`softmax(class_logits)`); supervised `class_target` is used only in the auxiliary training loss.
- Add one integer `scenario_id` label to each training sequence for scenario-aware sampling. It is metadata for replay selection only. H8’s balanced replay procedure is retained: 50% expert-BC rows / 50% aggregated student-DAgger rows, with 50% S4 / 50% non-S4 within each source; the existing per-channel `quiet_mask` and loss weights remain unchanged.
- Train fresh family expert BC for `8,000` updates, then three DAgger rounds of `1,000` updates each. One H9 run only; no PPO and no H6/H7/H8 checkpoint initialization.

## Fresh seed ledger, unchanged gates, stops

- Fresh non-overlapping blocks: H9 BC noise `193,000,000–193,000,159`; DAgger rollout noise `193,001,000–193,001,479`; train-only paired evaluation `193,002,000–193,002,159`; balanced-sampler seeds `193,003,000–193,003,002`; profile-cluster bootstrap `193,004,000–193,013,999`; initialization/optimizer seeds `194,000,000–194,000,003`.
- Keep H8 train gates unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, max S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- Freeze protocol, source, tests, inputs, seed disjointness and one-run registry before collecting H9 episodes. Defined FAIL/UNDEFINED or technical failure stops H9; no second scientific run.
- Validation and independent-test remain sealed until all train-only H9 gates PASS and one candidate is frozen. No production checkpoint replacement, real-equipment claim, or CUDA claim is authorized.