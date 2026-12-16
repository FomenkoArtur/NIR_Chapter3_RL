# C1 H16 run 16 — technical failure record

**Status:** `NOT EVALUATED / TECHNICAL FAILURE`; no H16 controller gate was computed. The single registered H16 run attempt is exhausted.

- The family-BC stage completed `8,000` updates and saved its checkpoint.
- DAgger round 1 used the registered first-round noise block `209,001,000–209,001,159` and produced the in-memory rollout dataset, then stopped because `collect_dagger_repeatwise` returns `(dataset, gain_targets, collector_stats)` but the H16 runner unpacked only two values.
- The DAgger block is treated as consumed and is not reused. No balanced replay, DAgger optimizer update, H16 candidate, paired train-only metric, validation, or independent-test metric exists.
- H16 was a run attempt only; production `controller_rl.pt` is unchanged. H17 must use new seed blocks and add a regression asserting the collector’s three-value interface.