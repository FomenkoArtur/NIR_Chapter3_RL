# C1 H9 run-9 failure diagnosis

**Status:** `FAIL`; read-only H9 frozen train-only artifacts; no new rollout, optimizer, or evaluation.
Mean IAE fixed/run-2 BC/H9-BC/H9-DAgger: `289.375` / `699.357` / `844.861` / `579.313`.
DAgger improved IAE over H9 BC on `8/8` profiles and over run-2 BC on `6/8`; S4 FA exceeded `0.02` on `8/8`; divergence `0/8`.
| Profile | Fixed | Run-2 BC | H9 BC | H9 DAgger | S4 FA | BC→DAgger IAE gain |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 278.546 | 721.963 | 847.684 | 576.191 | 0.0412 | 271.492 |
| 1 | 286.935 | 705.182 | 724.666 | 542.451 | 0.0273 | 182.215 |
| 2 | 296.359 | 589.329 | 813.382 | 546.046 | 0.0672 | 267.336 |
| 3 | 302.416 | 451.724 | 701.185 | 507.252 | 0.0633 | 193.933 |
| 4 | 291.781 | 646.777 | 777.004 | 511.394 | 0.0428 | 265.610 |
| 5 | 289.253 | 782.398 | 1022.850 | 812.734 | 0.0213 | 210.116 |
| 6 | 288.178 | 860.641 | 1041.021 | 628.075 | 0.0391 | 412.945 |
| 7 | 281.530 | 836.838 | 831.094 | 510.364 | 0.0470 | 320.731 |

Final action-loss values (BC, DAgger 1–3): `[0.06489717215299606, 0.10702206939458847, 0.11236831545829773, 0.12870296835899353]`.
Final class-loss values (BC, DAgger 1–3): `[0.0008282597991637886, 0.01469113677740097, 0.0555865503847599, 0.05865294113755226]`.
H9 is a defined train-only FAIL. DAgger action loss rose from `0.0649` after BC to `0.1287` after round 3, while auxiliary class loss rose from `0.00083` to `0.0587`; this is an observed trend, not proof of cause. H9-class-conditioned action used predicted probabilities, not privileged class labels; the positive paired improvement secondary gate does not override the failed closure and S4 false-action gates. H10’s distinct proposal is to condition action on both the history-inferred class and normalized parameter estimates, with no true labels entering the actor. These observations do not establish a unique cause or general impossibility.
