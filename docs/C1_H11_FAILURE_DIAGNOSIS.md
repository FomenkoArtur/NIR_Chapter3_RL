# C1 H11 run-11 failure diagnosis

**Status:** `FAIL`; read-only H11 saved train-only metrics and update summaries. No rollout/metric was recomputed.
Mean IAE fixed/matched/run-2/H11-BC/H11-Dagger: `289.518` / `224.386` / `702.804` / `466.967` / `378.344`.
H11 DAgger improved over H11 BC on `8/8` profiles and over run-2 BC on `8/8`; S4 FA exceeded 0.02 on `6/8`.
| Profile | Fixed | Matched | Run-2 BC | H11 BC | H11 DAgger | S4 FA | BC→H11 IAE gain | Divergence |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 278.497 | 192.429 | 762.815 | 375.758 | 371.436 | 0.0194 | 4.323 | False |
| 1 | 287.367 | 240.039 | 701.778 | 413.423 | 385.573 | 0.0428 | 27.850 | False |
| 2 | 296.439 | 227.231 | 583.080 | 451.616 | 381.539 | 0.0105 | 70.076 | False |
| 3 | 302.748 | 242.562 | 480.991 | 360.187 | 337.696 | 0.0504 | 22.491 | False |
| 4 | 291.964 | 234.450 | 648.318 | 373.044 | 346.673 | 0.0706 | 26.370 | False |
| 5 | 289.279 | 217.926 | 759.212 | 844.813 | 432.110 | 0.0307 | 412.703 | False |
| 6 | 288.023 | 222.797 | 848.549 | 409.585 | 408.943 | 0.0425 | 0.642 | False |
| 7 | 281.825 | 217.654 | 837.688 | 507.314 | 362.784 | 0.0228 | 144.530 | False |

Final action-loss values (BC, DAgger 1–3): `[0.024137791246175766, 0.1457337588071823, 0.140301913022995, 0.15820161998271942]`.
Final class-loss values (BC, DAgger 1–3): `[0.0012075027916580439, 1.878137230873108, 1.9245952367782593, 2.3706841468811035]`.
Final parameter-loss values (BC, DAgger 1–3): `[0.032288484275341034, 0.18647368252277374, 0.16490082442760468, 0.20830944180488586]`.
The H11 candidate is a defined train-only FAIL. Secondary paired improvement does not compensate for failed closure and S4 false-action gates; this is evidence for the registered run, not proof all structured gain schedulers fail.
