# B3 reduced-model identification from the detailed ODE

## Scope and status

This is a numerical reduction of the existing synthetic `plant_equations.py` digital twin, not identification from factory measurements. B3 is a separate, deliberately idealized research line started after the negative H2/H3/H4 outcomes on the full ODE. Those historical outcomes remain unchanged. The full ODE is retained as Level 2 for descriptive transfer only; no Level-2 acceptance claim follows from this report.

The identification used five products and four frozen operating ticks (`40, 70, 85, 100`), for 20 product/regime combinations. At each point, all eight command channels were excited by paired `+0.05/-0.05` steps; the response window was 80 ticks. A two-cascade first-order model was fit per diagonal channel, while off-diagonal step responses were projected to an absolute row-sum coupling bound of `0.30`. The fixed fit bounds were `T1,T2 ∈ [0.25,120]` ticks and effective delay `theta ∈ [0,12]` ticks on a `0.25`-tick grid. Robust ranges are expanded by `1.5×` from observed parameter extrema.

The separate amplitude check uses `0.025` steps at the same frozen product/regime points. It tests local amplitude scaling, not generalization to independent products or operating regimes.

## Results

The full machine-readable output, including every product/regime/channel, signed gain matrices, raw and projected coupling, ranges, and source hashes, is [`diagnostics/h4_b3_reduced_model_identification_20261207_run4.json`](../diagnostics/h4_b3_reduced_model_identification_20261207_run4.json).

| Output | In-sample median NRMSE | Held-out-amplitude median R² | Held-out NRMSE median / maximum | Interpretation |
|---|---:|---:|---:|---|
| x1 turning size | 0.0195 | 0.9986 | 0.0072 / 0.0181 | Good amplitude check; fitted `T2` reaches its upper bound in multiple regimes, so the long lag is censored. |
| x2 turning roughness | 0.0143 | 0.9994 | 0.0051 / 0.0636 | Good median; some regimes are less accurate. |
| x3 turning vibration | 0.0092 | 0.9998 | 0.0049 / 0.1073 | Good median; response can be regime-sensitive. |
| x4 milling size | 0.0195 | 0.9987 | 0.0071 / 0.0094 | Good amplitude check; fitted long time constants reach the upper bound in multiple regimes. |
| x5 milling roughness | 0.1170 | 0.9005 | 0.0406 / 0.1083 | Materially weaker fit; not uniformly validated. |
| x6 milling vibration | 0.0818 | 0.9612 | 0.0309 / 0.0889 | Moderate fit with regime-dependent error. |
| x7 furnace temperature | approximately 0 | approximately 1.0000 | approximately 0.000002 / 0.0043 | Near-exact local amplitude response in this model and window. |
| x8 quench cooling rate | 0.2847 | 0.0463 | 0.1006 / 0.1232 | Poor fit; delay is pinned at the `12`-tick boundary in every regime and is not identified. |

Across the 20 operating points, the median held-out-amplitude NRMSE is `0.00726` and median R² is `0.99373`. These aggregate values are dominated by the better-fitted channels and must not hide the x5/x6/x8 failures or censored long constants. The coupling projection bound is a construction constraint, not evidence that every raw full-ODE coupling is naturally below `0.30`; raw and projected matrices are both retained in the JSON.

## Identification limits

- The detailed ODE has no independent measurement-delay state. `theta` is only an effective command-to-output response-delay proxy, not a sensor-delay measurement. In particular, x8 reaching the maximum delay bound with held-out median R² `0.0463` means its delay and two-lag shape are unresolved under this design.
- An 80-tick response window cannot identify a time constant much longer than the observation window. Boundary fits at `T2=120` for x1/x4 are censored estimates, not measured constants.
- The reduced two-lag form is therefore a useful starting model for the well-fit channels, not a validated full-process substitute. The x5/x6/x8 errors remain explicit; they are not removed from the eight-output problem or replaced with hand-picked values.
- All evidence is from the synthetic twin and fixed design points. No claim is made about factory equipment or physical parameter calibration.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m tools.identify_reduced_model --output diagnostics\h4_b3_reduced_model_identification_20261207_run4.json
.\.venv\Scripts\python.exe -m pytest -q ensemble\acceptance\test_h4_reduced_model.py
```

This report is an identification diagnostic only. It does not open control/final, run the B3 overfit/family/DAgger sanity gates, start the main training budget, or perform `N=300` certification.