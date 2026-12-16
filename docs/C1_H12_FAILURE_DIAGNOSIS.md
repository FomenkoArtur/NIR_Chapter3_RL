# C1 H12 run-12 failure diagnosis

**Status:** `FAIL`; read-only H12 saved train-only metrics/update summaries; no rollout or metric recomputation.
Mean IAE fixed/matched/H12-BC/H12-DAgger `289.440` / `224.127` / `448.033` / `377.617`.
H12 DAgger improved over H12 BC on `6/8` profiles; S4 FA exceeded `0.02` on `4/8`; divergence `0/8`.
| Profile | Fixed | Matched | Run-2 BC | H12 BC | H12 DAgger | S4 FA | BC→H12 IAE gain | Divergence |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 278.568 | 193.327 | 731.163 | 365.842 | 312.216 | 0.0252 | 53.626 | False |
| 1 | 287.236 | 239.329 | 697.134 | 443.727 | 351.363 | 0.0189 | 92.365 | False |
| 2 | 296.344 | 228.058 | 580.706 | 337.892 | 402.129 | 0.0013 | -64.237 | False |
| 3 | 302.350 | 241.841 | 462.179 | 332.513 | 301.113 | 0.0184 | 31.399 | False |
| 4 | 291.823 | 235.089 | 659.366 | 408.846 | 405.452 | 0.0215 | 3.394 | False |
| 5 | 289.312 | 218.599 | 781.899 | 735.809 | 415.988 | 0.0362 | 319.821 | False |
| 6 | 288.069 | 221.224 | 862.724 | 507.229 | 516.549 | 0.0200 | -9.321 | False |
| 7 | 281.821 | 215.548 | 837.387 | 452.407 | 316.122 | 0.0381 | 136.286 | False |

Final action-loss values (BC, DAgger 1–3): `[0.020620891824364662, 0.1442749798297882, 0.15076801180839539, 0.15101158618927002]`.
Final class-loss values (BC, DAgger 1–3): `[0.0006067847134545445, 1.2294726371765137, 1.035298466682434, 1.0002187490463257]`.
Final parameter-loss values (BC, DAgger 1–3): `[0.01439889520406723, 0.137719988822937, 0.14915283024311066, 0.15711669623851776]`.
Interpretation is limited to this one registered train-only H12 run; no general claim follows. Holdouts remain sealed.
