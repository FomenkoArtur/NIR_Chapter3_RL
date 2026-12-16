# C1 G1 run-2 train-data diagnosis

**Status:** train-data diagnostic only; run-2 overfit remains a defined FAIL.
**Scope:** existing teacher trajectories only; no closed-loop replay, validation, or independent test was run.

- Run-2 closed-loop closure: `-5.6395` (historical run result; not recalculated).
- Dataset hash/size: `160b6f9e8ae25ce66df738d855fc6878c067bb72cb0e78cc995af4868a5bbab7` / `480` windows.
- In-sample action regression: R² `0.9396`, normalized RMSE `0.1111`, MAE `0.0707`.
- Target saturation fraction: `9.6094%`.
- Training loss: `0.471016` at update 1 to `0.012664` at update 2000; action loss `0.011200`, quiet-action penalty `0.000791`.

These in-sample numbers diagnose the existing BC fit only. They do not change the overfit gate or authorize family/DAgger/validation/test evaluation.

- Class A_lag: n=`960`, R² `0.9619832159839212`; normalized RMSE `0.12914528595268768`.
- Class B_delay: n=`960`, R² `0.7390137938453988`; normalized RMSE `0.06409135173949104`.
- Class C_two_lag: n=`960`, R² `0.9172421950473061`; normalized RMSE `0.11889087352568016`.
- Class D_oscillatory: n=`960`, R² `0.9244164159551455`; normalized RMSE `0.12008719470079393`.
