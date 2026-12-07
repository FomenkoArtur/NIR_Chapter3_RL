# B3 preliminary baseline qualification

**Date:** 2026-12-07  
**Status:** baseline-only diagnostic PASS on the existing FOPDT family; not the final B3 family qualification.  
**Scope:** no CNN checkpoint was loaded, no network was trained, and no control/final data were accessed.

## Expert/interface change

B3 uses `IncrementalFOPDTSIMCExpert`: `du = kp * (e_t - e_(t-1)) + ki * Ts * e_t`; it returns `u_prev + du` without hidden integral, deadband, command clipping, or slew limiting. The environment is responsible for amplitude clipping followed by actuator slew limiting. Deterministic expert/policy parity, including a saturated/slew-limited case, passed at `1e-6` command and IAE tolerances; see the B3 regression tests in `ensemble/acceptance/test_h4_policy.py`.

## Baseline-only qualification

| Item | Result |
|---|---:|
| Qualification family | Existing level-0 FOPDT family (`K/K0=0.3..3`, `tau/tau0=0.5..2`, `theta/theta0=0.5..3`, `theta0=1` tick) |
| Scenarios | S1, S2, S3 |
| Profile clusters | 120 (40 per scenario) |
| Paired sensor-noise replicates | 4 per profile |
| Fixed-base PI mean IAE | 39.4453 |
| Incremental PI expert mean IAE | 23.0105 |
| Mean IAE ratio, fixed/expert | 1.7142 |
| One-sided 95% profile-clustered lower bound for ratio | 1.6059 |
| Fixed PI divergent profiles | 0/120 |
| Incremental expert divergent profiles | 0/120 |
| Qualification status | **PASS** under the registered baseline-only rule |

The report is `diagnostics/h4_b3_family_qualification_initial_20261207.json`. It records the fresh profile seed `64400000`, disturbance seed `64410000`, sensor seeds `64420000`–`64420003`, and expert-registry SHA-256 `9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d`. Code hashes at execution: `h4_experts.py` `8ee6225fce2aece65d5bf8edace3bda62a2d495d7672c2fa76bba68ee16502c`; `h4_sanity.py` `d5af7765216b6a7edbb8a9c0d9b35236b10d9762ba2a44829ad2f3bc426b5cd1`; `h4_family_qualification.py` `cd47d8901f18ce7153ba1e35c1af55a6efb72c77acad3fecad79a59d4f6aaeed`; qualification CLI `tools/qualify_h4_family.py` `ff7448e8e93434e8bee399a7a96b2de0a1054b9aef3f1d6fdd2fcdf3f3bacf4e`.

This qualification is preliminary because its family was defined before the B3 step-response identification. It does not replace the required new family qualification using the identified full-ODE parameter ranges and a frozen B3 profile manifest. No B3 learning sanity, main budget, Level-2 transfer, control/final evaluation, or `N=300` certification was run.

Reproduce the preliminary result with:

```powershell
.\.venv\Scripts\python.exe -m tools.qualify_h4_family --level 0 --incremental-fopdt --seed 64400000 --output diagnostics\h4_b3_family_qualification_initial_20261207.json
```
