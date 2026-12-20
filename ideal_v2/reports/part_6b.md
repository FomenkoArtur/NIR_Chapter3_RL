# Отчёт запасной гибридной ветки B

## Простыми словами

После провала прямой CNN-регуляции проверена согласованная запасная схема: CNN оценивает параметры объекта по истории, а коэффициенты PID выбираются детерминированной таблицей, а не напрямую сетью. Для снижения риска расчёт коэффициентов ограничен train-диапазонами и проходит конечную проверку устойчивости и максимума чувствительности на возмущённых параметрах. Чем больше оценённая неопределённость, тем шире проверяемый диапазон модели. Результаты сопоставлены с тем же CNN→KNN без safety-filter и с индивидуально настроенным PID на двух validation-выборках. Это проверка только на синтетических объектах; тестовая выборка не открывалась. Отрицательный результат не скрывается, а конечные проверки не называются доказательством робастности.

## Протокол и входы

- Правила до запуска: `ideal_v2/reports/part_6b_protocol.md`; CMA-ES train метки: `ideal_v2\results\part_4a_cma_labels.npz`.
- Seed evaluation из Части 4б; bootstrap — `20261217`, 10 000 кластерных повторов.
- `v2_test_opened=false`; prereg-файлы не изменены: `True`.
- Полный прогон занял 1183.8 с; входные hashes приведены в JSON.
- Uncertainty — локальная NLS covariance, а не neural ensemble uncertainty; finite corner screen и частотная сетка не являются формальным сертификатом.

## P1: стабилизация без шума

Доли агрегированы по трём профилям; критерий P1 неизменен: ≥97% суммарно и ≥95% в каждом типе.

| Split | Метод | Тип | Доля [95% ДИ] | Порог | Точечный критерий | Нижняя граница ДИ проходит |
|---|---|---|---:|---:|---|---|
| `v2_val` | `cnn_knn_unscaled` | `overall` | 95.4% [93.7%; 96.9%] | 97% | нет | нет |
| `v2_val` | `cnn_knn_unscaled` | `unstable` | 92.7% [89.2%; 95.8%] | 95% | нет | нет |
| `v2_val` | `cnn_knn_unscaled` | `oscillatory` | 95.8% [93.3%; 98.0%] | 95% | да | нет |
| `v2_val` | `cnn_knn_unscaled` | `sign` | 100.0% [100.0%; 100.0%] | 95% | да | да |
| `v2_val` | `individual_pid` | `overall` | 98.8% [97.9%; 99.6%] | 97% | да | да |
| `v2_val` | `individual_pid` | `unstable` | 99.5% [98.5%; 100.0%] | 95% | да | да |
| `v2_val` | `individual_pid` | `oscillatory` | 97.5% [95.5%; 99.0%] | 95% | да | да |
| `v2_val` | `individual_pid` | `sign` | 100.0% [100.0%; 100.0%] | 95% | да | да |
| `v2_val` | `robust_hybrid` | `overall` | 66.5% [64.1%; 69.0%] | 97% | нет | нет |
| `v2_val` | `robust_hybrid` | `unstable` | 21.5% [16.3%; 27.0%] | 95% | нет | нет |
| `v2_val` | `robust_hybrid` | `oscillatory` | 94.8% [91.7%; 97.5%] | 95% | нет | нет |
| `v2_val` | `robust_hybrid` | `sign` | 100.0% [100.0%; 100.0%] | 95% | да | да |
| `v2_valb` | `cnn_knn_unscaled` | `overall` | 93.7% [91.7%; 95.7%] | 97% | нет | нет |
| `v2_valb` | `cnn_knn_unscaled` | `unstable` | 92.5% [88.8%; 95.8%] | 95% | нет | нет |
| `v2_valb` | `cnn_knn_unscaled` | `oscillatory` | 91.8% [88.3%; 95.0%] | 95% | нет | нет |
| `v2_valb` | `cnn_knn_unscaled` | `sign` | 100.0% [100.0%; 100.0%] | 95% | да | да |
| `v2_valb` | `individual_pid` | `overall` | 99.3% [98.7%; 99.9%] | 97% | да | да |
| `v2_valb` | `individual_pid` | `unstable` | 100.0% [100.0%; 100.0%] | 95% | да | да |
| `v2_valb` | `individual_pid` | `oscillatory` | 98.3% [96.7%; 99.7%] | 95% | да | да |
| `v2_valb` | `individual_pid` | `sign` | 100.0% [100.0%; 100.0%] | 95% | да | да |
| `v2_valb` | `robust_hybrid` | `overall` | 66.7% [64.1%; 69.4%] | 97% | нет | нет |
| `v2_valb` | `robust_hybrid` | `unstable` | 24.8% [19.3%; 30.5%] | 95% | нет | нет |
| `v2_valb` | `robust_hybrid` | `oscillatory` | 92.0% [88.3%; 95.3%] | 95% | нет | нет |
| `v2_valb` | `robust_hybrid` | `sign` | 100.0% [100.0%; 100.0%] | 95% | да | да |

## P3: шум измерений

Пороговые уровни остаются 95%, 90% и 85% при σy=0.5%, 1% и 2% соответственно.

| Split | Метод | σy | Доля [95% ДИ] | Порог | Точечный критерий | Нижняя граница ДИ проходит |
|---|---|---:|---:|---:|---|---|
| `v2_val` | `cnn_knn_unscaled` | 0.50% | 85.8% [83.6%; 87.9%] | 95% | нет | нет |
| `v2_val` | `individual_pid` | 0.50% | 98.8% [97.9%; 99.5%] | 95% | да | да |
| `v2_val` | `robust_hybrid` | 0.50% | 66.3% [63.8%; 68.7%] | 95% | нет | нет |
| `v2_val` | `cnn_knn_unscaled` | 1.00% | 77.1% [74.5%; 79.7%] | 90% | нет | нет |
| `v2_val` | `individual_pid` | 1.00% | 98.8% [97.9%; 99.6%] | 90% | да | да |
| `v2_val` | `robust_hybrid` | 1.00% | 62.5% [59.9%; 65.0%] | 90% | нет | нет |
| `v2_val` | `cnn_knn_unscaled` | 2.00% | 64.1% [61.3%; 67.0%] | 85% | нет | нет |
| `v2_val` | `individual_pid` | 2.00% | 98.5% [97.5%; 99.3%] | 85% | да | да |
| `v2_val` | `robust_hybrid` | 2.00% | 53.4% [50.8%; 56.1%] | 85% | нет | нет |
| `v2_valb` | `cnn_knn_unscaled` | 0.50% | 86.4% [84.2%; 88.5%] | 95% | нет | нет |
| `v2_valb` | `individual_pid` | 0.50% | 99.3% [98.7%; 99.9%] | 95% | да | да |
| `v2_valb` | `robust_hybrid` | 0.50% | 64.1% [61.5%; 66.7%] | 95% | нет | нет |
| `v2_valb` | `cnn_knn_unscaled` | 1.00% | 75.7% [72.9%; 78.3%] | 90% | нет | нет |
| `v2_valb` | `individual_pid` | 1.00% | 99.3% [98.7%; 99.8%] | 90% | да | да |
| `v2_valb` | `robust_hybrid` | 1.00% | 59.3% [56.7%; 62.0%] | 90% | нет | нет |
| `v2_valb` | `cnn_knn_unscaled` | 2.00% | 59.7% [56.7%; 62.5%] | 85% | нет | нет |
| `v2_valb` | `individual_pid` | 2.00% | 99.1% [98.4%; 99.7%] | 85% | да | да |
| `v2_valb` | `robust_hybrid` | 2.00% | 50.5% [47.8%; 53.3%] | 85% | нет | нет |

## P2: отношение IAE к индивидуальному PID

Медиана считается на общих стабилизированных эпизодах; P2 требует ≤1.30 и верхнюю границу 95% ДИ ≤1.50.

| Split | Метод | Профиль | Тип | N общих settled | Медиана [95% ДИ] | P2 |
|---|---|---|---|---:|---:|---|
| `v2_val` | `cnn_knn_unscaled` | `setpoint_step` | `unstable` | 184 | 1.278 [1.148; 1.448] | да |
| `v2_val` | `cnn_knn_unscaled` | `setpoint_step` | `oscillatory` | 183 | 1.063 [0.929; 1.175] | да |
| `v2_val` | `cnn_knn_unscaled` | `setpoint_step` | `sign` | 100 | 1.008 [0.969; 1.053] | да |
| `v2_val` | `cnn_knn_unscaled` | `input_disturbance` | `unstable` | 183 | 1.292 [1.152; 1.465] | да |
| `v2_val` | `cnn_knn_unscaled` | `input_disturbance` | `oscillatory` | 187 | 1.070 [0.946; 1.256] | да |
| `v2_val` | `cnn_knn_unscaled` | `input_disturbance` | `sign` | 100 | 1.009 [0.969; 1.055] | да |
| `v2_val` | `cnn_knn_unscaled` | `linear_trend` | `unstable` | 188 | 1.242 [1.090; 1.448] | да |
| `v2_val` | `cnn_knn_unscaled` | `linear_trend` | `oscillatory` | 196 | 1.029 [0.945; 1.111] | да |
| `v2_val` | `cnn_knn_unscaled` | `linear_trend` | `sign` | 100 | 0.985 [0.948; 1.034] | да |
| `v2_val` | `robust_hybrid` | `setpoint_step` | `unstable` | 37 | 6.112 [4.689; 8.121] | нет |
| `v2_val` | `robust_hybrid` | `setpoint_step` | `oscillatory` | 185 | 1.310 [1.124; 1.463] | нет |
| `v2_val` | `robust_hybrid` | `setpoint_step` | `sign` | 100 | 3.339 [2.949; 3.790] | нет |
| `v2_val` | `robust_hybrid` | `input_disturbance` | `unstable` | 38 | 6.009 [4.943; 7.926] | нет |
| `v2_val` | `robust_hybrid` | `input_disturbance` | `oscillatory` | 186 | 1.276 [1.108; 1.422] | да |
| `v2_val` | `robust_hybrid` | `input_disturbance` | `sign` | 100 | 3.357 [2.985; 3.784] | нет |
| `v2_val` | `robust_hybrid` | `linear_trend` | `unstable` | 54 | 4.319 [3.617; 5.393] | нет |
| `v2_val` | `robust_hybrid` | `linear_trend` | `oscillatory` | 192 | 1.619 [1.480; 1.746] | нет |
| `v2_val` | `robust_hybrid` | `linear_trend` | `sign` | 100 | 2.379 [2.229; 2.575] | нет |
| `v2_valb` | `cnn_knn_unscaled` | `setpoint_step` | `unstable` | 183 | 1.201 [1.081; 1.434] | да |
| `v2_valb` | `cnn_knn_unscaled` | `setpoint_step` | `oscillatory` | 175 | 1.030 [0.949; 1.171] | да |
| `v2_valb` | `cnn_knn_unscaled` | `setpoint_step` | `sign` | 100 | 1.016 [0.979; 1.059] | да |
| `v2_valb` | `cnn_knn_unscaled` | `input_disturbance` | `unstable` | 184 | 1.239 [1.080; 1.400] | да |
| `v2_valb` | `cnn_knn_unscaled` | `input_disturbance` | `oscillatory` | 175 | 1.024 [0.940; 1.150] | да |
| `v2_valb` | `cnn_knn_unscaled` | `input_disturbance` | `sign` | 100 | 1.013 [0.973; 1.060] | да |
| `v2_valb` | `cnn_knn_unscaled` | `linear_trend` | `unstable` | 188 | 1.094 [0.986; 1.301] | да |
| `v2_valb` | `cnn_knn_unscaled` | `linear_trend` | `oscillatory` | 193 | 1.047 [0.969; 1.136] | да |
| `v2_valb` | `cnn_knn_unscaled` | `linear_trend` | `sign` | 100 | 0.960 [0.904; 1.038] | да |
| `v2_valb` | `robust_hybrid` | `setpoint_step` | `unstable` | 45 | 6.333 [4.563; 8.403] | нет |
| `v2_valb` | `robust_hybrid` | `setpoint_step` | `oscillatory` | 177 | 1.284 [1.121; 1.536] | нет |
| `v2_valb` | `robust_hybrid` | `setpoint_step` | `sign` | 100 | 3.364 [2.977; 3.810] | нет |
| `v2_valb` | `robust_hybrid` | `input_disturbance` | `unstable` | 44 | 5.608 [4.609; 7.385] | нет |
| `v2_valb` | `robust_hybrid` | `input_disturbance` | `oscillatory` | 178 | 1.294 [1.135; 1.447] | да |
| `v2_valb` | `robust_hybrid` | `input_disturbance` | `sign` | 100 | 3.370 [2.996; 3.801] | нет |
| `v2_valb` | `robust_hybrid` | `linear_trend` | `unstable` | 60 | 3.821 [3.028; 4.535] | нет |
| `v2_valb` | `robust_hybrid` | `linear_trend` | `oscillatory` | 190 | 1.690 [1.503; 1.748] | нет |
| `v2_valb` | `robust_hybrid` | `linear_trend` | `sign` | 100 | 2.318 [2.124; 2.586] | нет |

## Работа safety-filter

Доля `feasible` означает прохождение всех проверенных возмущённых объектов и Ms; при отсутствии допустимого масштаба применялся fallback scale 0.5, помеченный как infeasible.

| Split | Шум | Профиль | Тип | Feasible | Средний scale | Медиана Ms p95 | Медиана uncertainty |
|---|---:|---|---|---:|---:|---:|---:|
| `v2_val` | 0.00% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 169.947 | 1.64e-08 |
| `v2_val` | 0.00% | `setpoint_step` | `oscillatory` | 20.0% | 0.525 | 23.015 | 1.27e-08 |
| `v2_val` | 0.00% | `setpoint_step` | `sign` | 0.0% | 0.500 | 12.333 | 1.9e-08 |
| `v2_val` | 0.00% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 169.947 | 1.64e-08 |
| `v2_val` | 0.00% | `input_disturbance` | `oscillatory` | 20.0% | 0.525 | 23.015 | 1.27e-08 |
| `v2_val` | 0.00% | `input_disturbance` | `sign` | 0.0% | 0.500 | 12.333 | 1.9e-08 |
| `v2_val` | 0.00% | `linear_trend` | `unstable` | 0.0% | 0.500 | 169.947 | 1.64e-08 |
| `v2_val` | 0.00% | `linear_trend` | `oscillatory` | 20.0% | 0.525 | 23.015 | 1.27e-08 |
| `v2_val` | 0.00% | `linear_trend` | `sign` | 0.0% | 0.500 | 12.333 | 1.9e-08 |
| `v2_val` | 0.50% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 140.742 | 0.122 |
| `v2_val` | 0.50% | `setpoint_step` | `oscillatory` | 6.5% | 0.500 | 47.126 | 0.23 |
| `v2_val` | 0.50% | `setpoint_step` | `sign` | 0.0% | 0.500 | 35.187 | 0.129 |
| `v2_val` | 0.50% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 128.147 | 0.115 |
| `v2_val` | 0.50% | `input_disturbance` | `oscillatory` | 7.5% | 0.500 | 29.502 | 0.238 |
| `v2_val` | 0.50% | `input_disturbance` | `sign` | 0.0% | 0.500 | 38.716 | 0.124 |
| `v2_val` | 0.50% | `linear_trend` | `unstable` | 0.0% | 0.500 | 119.572 | 0.118 |
| `v2_val` | 0.50% | `linear_trend` | `oscillatory` | 5.0% | 0.500 | 42.633 | 0.26 |
| `v2_val` | 0.50% | `linear_trend` | `sign` | 0.0% | 0.500 | 34.433 | 0.129 |
| `v2_val` | 1.00% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 142.876 | 0.253 |
| `v2_val` | 1.00% | `setpoint_step` | `oscillatory` | 1.5% | 0.500 | 78.912 | 0.477 |
| `v2_val` | 1.00% | `setpoint_step` | `sign` | 0.0% | 0.500 | 112.239 | 0.234 |
| `v2_val` | 1.00% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 111.836 | 0.241 |
| `v2_val` | 1.00% | `input_disturbance` | `oscillatory` | 1.5% | 0.500 | 59.819 | 0.492 |
| `v2_val` | 1.00% | `input_disturbance` | `sign` | 0.0% | 0.500 | 302.487 | 0.233 |
| `v2_val` | 1.00% | `linear_trend` | `unstable` | 0.0% | 0.500 | 140.923 | 0.219 |
| `v2_val` | 1.00% | `linear_trend` | `oscillatory` | 0.5% | 0.500 | 51.902 | 0.502 |
| `v2_val` | 1.00% | `linear_trend` | `sign` | 0.0% | 0.500 | 172.426 | 0.238 |
| `v2_val` | 2.00% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 152.775 | 0.467 |
| `v2_val` | 2.00% | `setpoint_step` | `oscillatory` | 0.0% | 0.500 | 78.931 | 0.822 |
| `v2_val` | 2.00% | `setpoint_step` | `sign` | 0.0% | 0.500 | 259.070 | 0.394 |
| `v2_val` | 2.00% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 168.076 | 0.442 |
| `v2_val` | 2.00% | `input_disturbance` | `oscillatory` | 0.0% | 0.500 | 76.049 | 0.889 |
| `v2_val` | 2.00% | `input_disturbance` | `sign` | 0.0% | 0.500 | 367.349 | 0.343 |
| `v2_val` | 2.00% | `linear_trend` | `unstable` | 0.0% | 0.500 | 127.487 | 0.472 |
| `v2_val` | 2.00% | `linear_trend` | `oscillatory` | 0.0% | 0.500 | 83.787 | 0.705 |
| `v2_val` | 2.00% | `linear_trend` | `sign` | 0.0% | 0.500 | 233.295 | 0.389 |
| `v2_valb` | 0.00% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 144.753 | 1.45e-08 |
| `v2_valb` | 0.00% | `setpoint_step` | `oscillatory` | 20.0% | 0.519 | 19.424 | 1.46e-08 |
| `v2_valb` | 0.00% | `setpoint_step` | `sign` | 0.0% | 0.500 | 12.333 | 1.9e-08 |
| `v2_valb` | 0.00% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 144.753 | 1.45e-08 |
| `v2_valb` | 0.00% | `input_disturbance` | `oscillatory` | 20.0% | 0.519 | 19.424 | 1.46e-08 |
| `v2_valb` | 0.00% | `input_disturbance` | `sign` | 0.0% | 0.500 | 12.333 | 1.9e-08 |
| `v2_valb` | 0.00% | `linear_trend` | `unstable` | 0.0% | 0.500 | 144.753 | 1.45e-08 |
| `v2_valb` | 0.00% | `linear_trend` | `oscillatory` | 20.0% | 0.519 | 19.424 | 1.46e-08 |
| `v2_valb` | 0.00% | `linear_trend` | `sign` | 0.0% | 0.500 | 12.333 | 1.9e-08 |
| `v2_valb` | 0.50% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 98.745 | 0.122 |
| `v2_valb` | 0.50% | `setpoint_step` | `oscillatory` | 7.5% | 0.500 | 29.054 | 0.314 |
| `v2_valb` | 0.50% | `setpoint_step` | `sign` | 0.0% | 0.500 | 28.532 | 0.122 |
| `v2_valb` | 0.50% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 128.026 | 0.126 |
| `v2_valb` | 0.50% | `input_disturbance` | `oscillatory` | 11.0% | 0.500 | 28.394 | 0.299 |
| `v2_valb` | 0.50% | `input_disturbance` | `sign` | 0.0% | 0.500 | 31.841 | 0.124 |
| `v2_valb` | 0.50% | `linear_trend` | `unstable` | 0.0% | 0.500 | 132.212 | 0.124 |
| `v2_valb` | 0.50% | `linear_trend` | `oscillatory` | 9.0% | 0.500 | 25.603 | 0.301 |
| `v2_valb` | 0.50% | `linear_trend` | `sign` | 0.0% | 0.500 | 28.947 | 0.127 |
| `v2_valb` | 1.00% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 127.882 | 0.254 |
| `v2_valb` | 1.00% | `setpoint_step` | `oscillatory` | 1.0% | 0.500 | 68.560 | 0.583 |
| `v2_valb` | 1.00% | `setpoint_step` | `sign` | 0.0% | 0.500 | 126.383 | 0.241 |
| `v2_valb` | 1.00% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 104.082 | 0.245 |
| `v2_valb` | 1.00% | `input_disturbance` | `oscillatory` | 1.0% | 0.500 | 33.600 | 0.532 |
| `v2_valb` | 1.00% | `input_disturbance` | `sign` | 0.0% | 0.500 | 249.266 | 0.257 |
| `v2_valb` | 1.00% | `linear_trend` | `unstable` | 0.0% | 0.500 | 121.065 | 0.254 |
| `v2_valb` | 1.00% | `linear_trend` | `oscillatory` | 1.0% | 0.500 | 51.060 | 0.611 |
| `v2_valb` | 1.00% | `linear_trend` | `sign` | 0.0% | 0.500 | 106.345 | 0.246 |
| `v2_valb` | 2.00% | `setpoint_step` | `unstable` | 0.0% | 0.500 | 153.487 | 0.469 |
| `v2_valb` | 2.00% | `setpoint_step` | `oscillatory` | 0.0% | 0.500 | 73.024 | 0.771 |
| `v2_valb` | 2.00% | `setpoint_step` | `sign` | 0.0% | 0.500 | 355.482 | 0.345 |
| `v2_valb` | 2.00% | `input_disturbance` | `unstable` | 0.0% | 0.500 | 184.739 | 0.447 |
| `v2_valb` | 2.00% | `input_disturbance` | `oscillatory` | 0.0% | 0.500 | 59.986 | 0.761 |
| `v2_valb` | 2.00% | `input_disturbance` | `sign` | 0.0% | 0.500 | 220.511 | 0.396 |
| `v2_valb` | 2.00% | `linear_trend` | `unstable` | 0.0% | 0.500 | 135.078 | 0.467 |
| `v2_valb` | 2.00% | `linear_trend` | `oscillatory` | 0.0% | 0.500 | 91.309 | 0.832 |
| `v2_valb` | 2.00% | `linear_trend` | `sign` | 0.0% | 0.500 | 222.622 | 0.33 |

## Вывод и ограничения

- Результаты `v2_val` и `v2_valb` не являются финальной оценкой и не открывают право на тест автоматически.
- В таблице отдельно показано, сколько случаев прошло конечную safety-проверку; fallback на 0.5 при infeasible не считается безопасным решением.
- Это фильтр по дискретной сетке углов, а не сертификат для всех параметров; дополнительно uncertainty получена из локального NLS fit, который может быть некалиброван.
- PREREG и amendment 2 не менялись; критерии P1/P2/P3 не переопределялись.

## Файлы и воспроизведение

- Код: `ideal_v2/hybrid_v2.py`, `ideal_v2/run_part6b.py`; тесты: `ideal_v2/tests/test_part6b.py`.
- Smoke: `python -m ideal_v2.run_part6b --smoke`; полный прогон: `python -m ideal_v2.run_part6b --full`; пересборка markdown из результата: `python -m ideal_v2.run_part6b --render-report`.
- Результаты и кэши находятся в `ideal_v2/results/`; `v2_test_opened=false`.
