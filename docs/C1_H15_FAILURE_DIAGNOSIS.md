# C1 H15 run-15 failure diagnosis

**Status:** `FAIL`; read-only H15 saved train-only metrics and update summaries.
Mean IAE fixed/matched/H15-BC/H15-DAgger `289.292` / `224.166` / `415.408` / `330.588`.
DAgger improved versus H15 BC on `8/8` profiles and versus run-2 BC on `8/8`; S4 FA exceeded `0.02` on `8/8`; divergence `0/8`.
| Profile | Fixed | Matched | Run-2 BC | H15 BC | H15 DAgger | S4 FA | BC→H15 IAE gain | Divergence |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 278.237 | 193.684 | 735.778 | 411.005 | 308.398 | 0.0596 | 102.606 | False |
| 1 | 286.855 | 237.560 | 699.730 | 401.912 | 327.689 | 0.0562 | 74.223 | False |
| 2 | 296.864 | 228.968 | 587.437 | 423.500 | 363.382 | 0.0509 | 60.118 | False |
| 3 | 302.661 | 242.342 | 458.621 | 354.559 | 284.427 | 0.0704 | 70.133 | False |
| 4 | 291.806 | 233.843 | 630.669 | 363.163 | 289.717 | 0.1043 | 73.446 | False |
| 5 | 288.388 | 217.693 | 791.711 | 632.579 | 386.938 | 0.0528 | 245.642 | False |
| 6 | 287.565 | 223.297 | 841.582 | 393.760 | 385.233 | 0.0872 | 8.526 | False |
| 7 | 281.964 | 215.942 | 832.069 | 342.786 | 298.922 | 0.0814 | 43.864 | False |

Action loss (BC, DAgger 1–3): `[0.022150740027427673, 0.035940006375312805, 0.02453024685382843, 0.022455617785453796]`.
Gain loss (BC, DAgger 1–3): `[0.03718439117074013, 0.06283731758594513, 0.04351082816720009, 0.03894689306616783]`.
H15 is a defined FAIL under unchanged gates. Its positive paired secondary comparison does not overcome negative closure and S4 false-action failures; no general claim follows.
