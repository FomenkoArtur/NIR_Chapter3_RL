# C1 H8 saved-result diagnosis

**Scope/status:** `read-only H8 saved train-only outputs; no rollout/training/holdout`; H8 controller gates `FAIL`.
Mean primary IAE: fixed `289.221`, matched PID `223.771`, H8 family-BC `839.410`, H8 DAgger `666.235`.
H8 DAgger improved over its family-BC model on `8/8` profiles, but over run-2 BC on only `6/8`; paired LCB95 was `-32.7146`.
S4 FA exceeded `0.02` on `7/8` profiles; divergence `0/8`.
| Profile | Fixed PID | Matched PID | Run-2 BC | H5 DAgger | H6 DAgger | H7 BC | H8 BC | H8 DAgger | S4 FA | BC→H8 IAE gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 278.241 | 193.228 | 738.197 | 606.184 | 663.869 | 793.739 | 788.674 | 597.958 | 0.0381 | 190.716 |
| 1 | 286.965 | 236.345 | 707.039 | 553.552 | 592.576 | 857.723 | 830.133 | 694.580 | 0.0276 | 135.553 |
| 2 | 296.568 | 224.849 | 586.980 | 561.166 | 561.617 | 728.852 | 697.137 | 547.093 | 0.0567 | 150.043 |
| 3 | 302.576 | 242.188 | 470.792 | 483.484 | 538.484 | 622.528 | 618.287 | 577.817 | 0.0586 | 40.470 |
| 4 | 291.687 | 235.713 | 633.033 | 517.222 | 566.402 | 631.994 | 773.511 | 594.940 | 0.0596 | 178.571 |
| 5 | 288.696 | 217.915 | 766.238 | 749.138 | 903.031 | 1111.671 | 1144.567 | 911.920 | 0.0147 | 232.646 |
| 6 | 287.727 | 223.511 | 838.145 | 659.362 | 729.196 | 984.173 | 986.420 | 789.508 | 0.0449 | 196.912 |
| 7 | 281.306 | 216.423 | 840.062 | 540.274 | 673.171 | 906.607 | 876.555 | 616.064 | 0.0360 | 260.490 |

Last update action-loss trajectory: `[0.07225322723388672, 0.11075986176729202, 0.1305353045463562, 0.15701079368591309]`; quiet-action loss: `[0.25403472781181335, 1.1425175666809082, 0.8476849794387817, 1.242600440979004]`.
Diagnostic interpretation only: a high H8 DAgger action loss/FA and a negative paired improvement are consistent with a failed imitation/adaptation path; they do not prove a unique causal mechanism. Holdouts remain sealed.
