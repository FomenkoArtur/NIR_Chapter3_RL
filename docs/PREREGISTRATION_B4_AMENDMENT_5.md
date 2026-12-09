# B4 Amendment 5 — disjoint per-profile and optimizer seed assignments

**Date:** 2026-12-09
**Status:** Author DRAFT, recorded before CMA-ES baseline tuning and before baseline qualification; supervisor confirmation is pending.
**Parent:** B4.0 and Amendments 1–4.
**Scope:** Clarify how the already frozen master seed blocks map to individual profile, sensor, optimizer, and bootstrap RNGs. No B4 baseline or learner outcome was inspected when preparing this amendment.

This amendment changes no parameter distributions, profile counts, controller formulas, criteria, or run budgets. Each profile is sampled independently with its own `numpy.default_rng(profile_seed)`; sensor noise for each profile/scenario has a separate seed. Robust-PID optimizer randomness never reuses a profile or sensor seed.

## Exact seed allocation

- **CMA-ES design:** 24 profile seeds `80,000,000..80,000,023`, each evaluated on S1–S5. Sensor seeds are `80,100,000..80,100,119` in profile-major/scenario-minor order. CMA-ES optimizer seed is `80,000,100`; it is not a profile seed. All are within the design block and disjoint.
- **Mixed-family qualification:** 60 profile seeds `81,000,000..81,000,059`; five paired scenario sensor seeds per profile are `81,200,000..81,200,299` in profile-major/scenario-minor order.
- **Cross-tuning qualification:** target class `j=0..3` uses 40 profile seeds beginning at `81,100,000 + 40*j`, covering `81,100,000..81,100,159`. Its five paired scenario sensor seeds begin at `81,300,000 + 200*j`, covering `81,300,000..81,300,799` in profile-major/scenario-minor order. The same 40 target profiles/noise streams are reused across source controllers within the cross-tuning matrix, as required for pairing.
- **Bootstrap RNGs:** mixed-family ratio seed `81,400,001`; without-B diagnostic seed `81,400,002`; cross-cell seeds `81,400,011..81,400,026` in target-major/source-minor order. Bootstrap seeds are not used to generate profiles, disturbances, or sensor noise.

All profile/scenario seed vectors are recorded in the machine-readable qualification report. A failed/interrupted qualification attempt consumes its entire allocated block; a permitted requalification uses only a new preregistered block and amendment.