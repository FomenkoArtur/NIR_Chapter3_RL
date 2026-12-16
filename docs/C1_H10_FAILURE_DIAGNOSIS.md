# C1 H10 run-10 saved-result diagnosis

**Status:** `FAIL`; read-only H10 train-only result/update logs; no rollout or metric recomputation.
Mean IAE fixed/matched/H10-BC/H10-DAgger `289.484` / `223.755` / `844.540` / `682.736`.
H10 DAgger improved over H10 BC on `8/8` profiles and over run-2 BC on `5/8`; S4 FA exceeded `0.02` on `7/8`.
| Profile | Fixed | Matched | Run-2 BC | H10 BC | H10 DAgger | S4 FA | BC→H10 IAE gain | H10 divergence |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 278.677 | 191.945 | 748.626 | 860.037 | 711.282 | 0.0412 | 148.755 | False |
| 1 | 287.426 | 236.748 | 690.650 | 889.728 | 590.848 | 0.0373 | 298.880 | False |
| 2 | 296.332 | 225.737 | 579.053 | 686.308 | 649.142 | 0.0231 | 37.165 | False |
| 3 | 302.752 | 241.846 | 461.373 | 659.029 | 549.946 | 0.0591 | 109.083 | False |
| 4 | 291.995 | 236.877 | 651.407 | 750.644 | 583.552 | 0.0404 | 167.092 | False |
| 5 | 288.604 | 218.205 | 768.863 | 1034.074 | 1011.510 | 0.0186 | 22.564 | False |
| 6 | 288.285 | 222.282 | 851.219 | 1062.446 | 748.501 | 0.0381 | 313.944 | False |
| 7 | 281.799 | 216.398 | 834.554 | 814.052 | 617.107 | 0.0412 | 196.946 | False |

Final action-loss values (BC, DAgger 1–3): `[0.07482707500457764, 0.12460784614086151, 0.14685946702957153, 0.17952711880207062]`.
Final class-loss values (BC, DAgger 1–3): `[0.001161790220066905, 0.033612098544836044, 0.08090122044086456, 0.16575607657432556]`.
Final parameter-loss values (BC, DAgger 1–3): `[0.056316714733839035, 0.11498366296291351, 0.11242175102233887, 0.11951196193695068]`.
The evaluation is a defined train-only FAIL. H10 did not meet closure or S4 FA; this is a result for the registered single run, not proof that all class/parameter-conditioned policies fail. H9 remains a separate experiment.
