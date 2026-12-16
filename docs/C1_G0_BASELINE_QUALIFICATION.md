# C1 G0 baseline qualification result

**Status:** `PASS` — baseline need only; not a CNN result.
**Protocol status:** author DRAFT; supervisor confirmation pending.

- Profiles: `200` independent profile clusters.
- Mean fixed PID IAE: `299.026`.
- Mean profile-tuned PID IAE: `221.46`.
- Ratio of means fixed/profile-tuned: `1.35025`.
- One-sided profile-cluster bootstrap 95% LCB: `1.32814`; gate `>= 1.15`.
- Profile-tuned PID divergences: `0`.
- Manifest SHA-256: `65fb6e15b18aef04a74488f9a05bbcec909ed1cca6a60f88ff1ff32caaaa6da8`.

This result neither trains nor evaluates a CNN. If G0 is not PASS, C1 learner training stays stopped.
