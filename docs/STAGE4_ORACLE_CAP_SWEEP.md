# Stage 4: sweep пределов bounded PID-difference oracle

Дата: 2026-12-05; commit `7e0400cc15dad27efb9263f8183447dd2175cd45`.
Только train и validation-extrapolation; control/final не открывались. Обучение не запускалось.
Результат — потолок конкретного command-matching oracle, не глобальная верхняя граница для всех residual-политик.

Базовые caps: amplitude `0.1`, local gain `0.25`, alpha `0.25`; масштабы `0.5, 1.0, 2.0, 4.0`.
Stability — active unsaturated frozen-time локальная модель PID-пары; amplitude cap не меняет её infinitesimal rho, но влияет на нелинейные rollout-команды. Rho рассчитана по output-visible модам; full/internal радиусы сохранены в JSON. Oracle small-gain ниже — диагностическая величина, не CNN-сертификат.

| Cap × | Амплитуда | Local gain | Max output Δrho | Max oracle small-gain* | Rho selection | Train median closure (95% CI) | Validation median closure (95% CI) |
|---:|---:|---:|---:|---:|:---:|---:|---:|
| 0.5 | 0.050 | 0.125 | 0.0000 | 48.9845 | PASS | 0.0762 (-0.0953, 0.1989) | 0.1964 (0.1482, 0.2812) |
| 1 | 0.100 | 0.250 | 0.0000 | 97.9690 | PASS | 0.1232 (-0.0252, 0.2571) | 0.3554 (0.2896, 0.4312) |
| 2 | 0.200 | 0.500 | 0.0000 | 195.9380 | PASS | 0.2661 (0.1032, 0.4142) | 0.6639 (0.5663, 0.8059) |
| 4 | 0.400 | 1.000 | 0.0000 | 391.8759 | PASS | 0.4867 (0.3033, 0.6955) | 0.8365 (0.7885, 0.9587) |

## Семейные оценки

| Split | Cap × | S1 closure (95% CI; lower one-sided 95%) | S2 | S3 |
|---|---:|---:|---:|---:|
| train | 0.5 | 0.0351 (-0.4044, 0.3070; L95=-0.2926; n=7) | 0.1007 (0.0116, 0.2156; L95=0.0239; n=8) | 0.0762 (-0.2784, 0.3302; L95=-0.1997; n=7) |
| train | 1 | 0.0241 (-0.4836, 0.3392; L95=-0.3559; n=7) | 0.1232 (0.0324, 0.2480; L95=0.0458; n=8) | 0.1680 (-0.0996, 0.4681; L95=-0.0474; n=7) |
| train | 2 | 0.1747 (-0.3232, 0.5676; L95=-0.1876; n=7) | 0.2661 (0.1721, 0.3933; L95=0.1865; n=8) | 0.2876 (0.0232, 0.6267; L95=0.0671; n=7) |
| train | 4 | 0.4867 (0.0128, 0.7863; L95=0.1249; n=7) | 0.3637 (0.2582, 0.5180; L95=0.2738; n=8) | 0.6058 (0.3839, 0.9268; L95=0.4224; n=7) |
| validation | 0.5 | 0.2204 (0.1100, 0.3885; L95=0.1242; n=8) | 0.1828 (0.1426, 0.2318; L95=0.1480; n=8) | 0.1964 (0.1255, 0.4357; L95=0.1350; n=7) |
| validation | 1 | 0.3099 (0.2047, 0.4692; L95=0.2198; n=8) | 0.3554 (0.2950, 0.4216; L95=0.3039; n=8) | 0.3895 (0.2722, 0.6373; L95=0.2892; n=7) |
| validation | 2 | 0.6639 (0.5050, 0.8844; L95=0.5291; n=8) | 0.6070 (0.5343, 0.6812; L95=0.5466; n=8) | 0.7354 (0.5465, 1.0676; L95=0.5729; n=7) |
| validation | 4 | 0.8365 (0.6917, 1.0037; L95=0.7172; n=8) | 0.8245 (0.7724, 0.8817; L95=0.7793; n=8) | 0.9346 (0.8583, 1.1083; L95=0.8677; n=7) |

## Решение по текущему правилу

Наибольший rho-допустимый cap multiplier: `4.0`.
Validation median closure при этом пределе: `0.8365`; `q_min=0.3` reached: `True`.
Вывод: eligible_for_pre-registered A2 amendment; no training authorization implied.
* Diagnostic only; it is not the preregistered CNN small-gain result because the oracle is a stateful PID-difference controller.
A2 требуется отдельная поправка протокола с датой/hash; любой обученный CNN-кандидат обязан пройти собственный frozen-time small-gain gate.

Control/final outcomes отсутствуют; production checkpoint не менялся.
