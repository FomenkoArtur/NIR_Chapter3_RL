# Добавка к Части 3: ранняя проверка P2 и компромисс Ms–IAE

## Простыми словами

На двух новых validation-выборках сопоставлены индивидуально перенастроенный PID, существующий учитель по истинным параметрам и PID с эмпирическим запасом по возмущению собственных коэффициентов. Для каждой комбинации типа объекта и профиля рассчитано отношение IAE к индивидуальному PID только на эпизодах, стабилизированных обоими регуляторами. Одновременно проверено, насколько этот робастный подбор теряет качество на номинальном объекте. Отдельно построена кривая, показывающая связь частотного показателя Ms и медианного IAE при масштабировании индивидуальных коэффициентов. Интервалы получены повторной выборкой объектов, сохраняя три профиля внутри одного кластера. Это ранняя проверка на validation, а не финальный тест и не доказательство робастности. Запечатанный `v2_test` не загружался.

## Протокол

- Данные: `v2_val, v2_valb`; профили: `setpoint_step, input_disturbance, linear_trend`; `v2_test_opened=false`.
- Робастный PID: `ideal.step5_adapt._robust_teacher_rung`; углы одновременных возмущений коэффициентов ±10%/±25%; выбор max margin, затем min IAE.
- Bootstrap: кластерный percentile, 10,000 повторов, seed `20261215`.
- `Ms`: точная ZOH-модель с задержкой и PID-фильтром производной `α=0.90`, сетка 16 385 частот. Это частотная диагностическая мера для номинальной модели, не сертификат устойчивости.

## Ранний тест P2

Отношение — медиана IAE кандидата, делённая на медиану IAE индивидуального PID на общей подвыборке стабилизированных эпизодов. ДИ — 95%-й кластерный bootstrap.

| Split | Кандидат | Профиль | Тип | Медианное отношение [95% ДИ] | Общих стабильных эпизодов |
|---|---|---|---|---:|---:|
| `v2_val` | `individual_pid` | `setpoint_step` | `unstable` | 1.000 [1.000; 1.000] | 199 |
| `v2_val` | `individual_pid` | `setpoint_step` | `oscillatory` | 1.000 [1.000; 1.000] | 193 |
| `v2_val` | `individual_pid` | `setpoint_step` | `sign` | 1.000 [1.000; 1.000] | 100 |
| `v2_val` | `individual_pid` | `input_disturbance` | `unstable` | 1.000 [1.000; 1.000] | 199 |
| `v2_val` | `individual_pid` | `input_disturbance` | `oscillatory` | 1.000 [1.000; 1.000] | 193 |
| `v2_val` | `individual_pid` | `input_disturbance` | `sign` | 1.000 [1.000; 1.000] | 100 |
| `v2_val` | `individual_pid` | `linear_trend` | `unstable` | 1.000 [1.000; 1.000] | 199 |
| `v2_val` | `individual_pid` | `linear_trend` | `oscillatory` | 1.000 [1.000; 1.000] | 199 |
| `v2_val` | `individual_pid` | `linear_trend` | `sign` | 1.000 [1.000; 1.000] | 100 |
| `v2_val` | `legacy_teacher` | `setpoint_step` | `unstable` | 1.710 [1.489; 2.047] | 199 |
| `v2_val` | `legacy_teacher` | `setpoint_step` | `oscillatory` | 2.669 [2.273; 2.880] | 190 |
| `v2_val` | `legacy_teacher` | `setpoint_step` | `sign` | 3.011 [2.988; 3.165] | 100 |
| `v2_val` | `legacy_teacher` | `input_disturbance` | `unstable` | 1.748 [1.517; 2.095] | 199 |
| `v2_val` | `legacy_teacher` | `input_disturbance` | `oscillatory` | 2.467 [1.926; 2.616] | 191 |
| `v2_val` | `legacy_teacher` | `input_disturbance` | `sign` | 3.221 [2.655; 3.274] | 100 |
| `v2_val` | `legacy_teacher` | `linear_trend` | `unstable` | 2.248 [1.914; 2.611] | 199 |
| `v2_val` | `legacy_teacher` | `linear_trend` | `oscillatory` | 4.927 [4.212; 5.603] | 181 |
| `v2_val` | `legacy_teacher` | `linear_trend` | `sign` | 5.319 [5.121; 5.673] | 100 |
| `v2_val` | `robust_pid` | `setpoint_step` | `unstable` | 1.843 [1.543; 2.282] | 199 |
| `v2_val` | `robust_pid` | `setpoint_step` | `oscillatory` | 2.733 [2.435; 2.891] | 183 |
| `v2_val` | `robust_pid` | `setpoint_step` | `sign` | 3.044 [3.020; 3.195] | 100 |
| `v2_val` | `robust_pid` | `input_disturbance` | `unstable` | 1.961 [1.575; 2.341] | 199 |
| `v2_val` | `robust_pid` | `input_disturbance` | `oscillatory` | 2.473 [2.061; 2.662] | 183 |
| `v2_val` | `robust_pid` | `input_disturbance` | `sign` | 3.256 [2.679; 3.307] | 100 |
| `v2_val` | `robust_pid` | `linear_trend` | `unstable` | 2.604 [2.086; 2.941] | 199 |
| `v2_val` | `robust_pid` | `linear_trend` | `oscillatory` | 5.054 [4.453; 5.731] | 183 |
| `v2_val` | `robust_pid` | `linear_trend` | `sign` | 5.384 [5.198; 5.743] | 100 |
| `v2_valb` | `individual_pid` | `setpoint_step` | `unstable` | 1.000 [1.000; 1.000] | 200 |
| `v2_valb` | `individual_pid` | `setpoint_step` | `oscillatory` | 1.000 [1.000; 1.000] | 195 |
| `v2_valb` | `individual_pid` | `setpoint_step` | `sign` | 1.000 [1.000; 1.000] | 100 |
| `v2_valb` | `individual_pid` | `input_disturbance` | `unstable` | 1.000 [1.000; 1.000] | 200 |
| `v2_valb` | `individual_pid` | `input_disturbance` | `oscillatory` | 1.000 [1.000; 1.000] | 195 |
| `v2_valb` | `individual_pid` | `input_disturbance` | `sign` | 1.000 [1.000; 1.000] | 100 |
| `v2_valb` | `individual_pid` | `linear_trend` | `unstable` | 1.000 [1.000; 1.000] | 200 |
| `v2_valb` | `individual_pid` | `linear_trend` | `oscillatory` | 1.000 [1.000; 1.000] | 200 |
| `v2_valb` | `individual_pid` | `linear_trend` | `sign` | 1.000 [1.000; 1.000] | 100 |
| `v2_valb` | `legacy_teacher` | `setpoint_step` | `unstable` | 1.581 [1.387; 1.866] | 200 |
| `v2_valb` | `legacy_teacher` | `setpoint_step` | `oscillatory` | 2.409 [2.133; 2.701] | 189 |
| `v2_valb` | `legacy_teacher` | `setpoint_step` | `sign` | 3.122 [2.989; 3.153] | 100 |
| `v2_valb` | `legacy_teacher` | `input_disturbance` | `unstable` | 1.637 [1.434; 1.911] | 200 |
| `v2_valb` | `legacy_teacher` | `input_disturbance` | `oscillatory` | 2.047 [1.732; 2.329] | 192 |
| `v2_valb` | `legacy_teacher` | `input_disturbance` | `sign` | 2.675 [2.620; 3.228] | 100 |
| `v2_valb` | `legacy_teacher` | `linear_trend` | `unstable` | 1.948 [1.690; 2.243] | 200 |
| `v2_valb` | `legacy_teacher` | `linear_trend` | `oscillatory` | 4.219 [3.805; 4.951] | 163 |
| `v2_valb` | `legacy_teacher` | `linear_trend` | `sign` | 5.334 [5.014; 5.545] | 100 |
| `v2_valb` | `robust_pid` | `setpoint_step` | `unstable` | 1.788 [1.484; 2.097] | 200 |
| `v2_valb` | `robust_pid` | `setpoint_step` | `oscillatory` | 2.308 [2.177; 2.710] | 165 |
| `v2_valb` | `robust_pid` | `setpoint_step` | `sign` | 3.151 [3.021; 3.186] | 100 |
| `v2_valb` | `robust_pid` | `input_disturbance` | `unstable` | 1.758 [1.548; 2.082] | 200 |
| `v2_valb` | `robust_pid` | `input_disturbance` | `oscillatory` | 2.189 [1.997; 2.469] | 165 |
| `v2_valb` | `robust_pid` | `input_disturbance` | `sign` | 2.699 [2.644; 3.260] | 100 |
| `v2_valb` | `robust_pid` | `linear_trend` | `unstable` | 2.155 [1.852; 2.498] | 200 |
| `v2_valb` | `robust_pid` | `linear_trend` | `oscillatory` | 4.356 [3.988; 5.391] | 166 |
| `v2_valb` | `robust_pid` | `linear_trend` | `sign` | 5.391 [5.072; 5.603] | 100 |

### Решение по заранее заданному критерию

Число ячеек с медианой выше 1.30: `v2_val=9`, `v2_valb=9`. Остановка с передачей решения человеку: **да**.

## Эмпирический запас робастного PID

Маржа — максимальный проверенный радиус совместного углового возмущения PID-коэффициентов; это не запас по параметрам объекта.

| Split | Тип | Медиана радиуса [95% ДИ] |
|---|---|---:|
| `v2_val` | `unstable` | 0.10 [0.10; 0.10] |
| `v2_val` | `oscillatory` | 0.25 [0.25; 0.25] |
| `v2_val` | `sign` | 0.10 [0.10; 0.10] |
| `v2_valb` | `unstable` | 0.10 [0.10; 0.10] |
| `v2_valb` | `oscillatory` | 0.25 [0.25; 0.25] |
| `v2_valb` | `sign` | 0.10 [0.10; 0.10] |

## Таблица Ms–IAE по типам и масштабам

График: [`ideal_v2\reports\part_3_ms_iae_tradeoff.svg`](part_3_ms_iae_tradeoff.svg). Таблица содержит значения по каждому split и масштабу; интервалы указаны отдельно для Ms и IAE.

| Split | Масштаб | Тип | Медиана Ms [95% ДИ] | Медиана IAE среди стабильных [95% ДИ] | Стабилизация [95% ДИ] |
|---|---:|---|---:|---:|---:|
| `v2_val` | 0.5 | `unstable` | 6.463 [5.944; 7.489] | 4.744 [3.743; 5.871] | 36.0% [29.7%; 42.5%] |
| `v2_val` | 0.5 | `oscillatory` | 1.500 [1.479; 1.514] | 1.623 [1.533; 1.759] | 97.5% [95.5%; 99.2%] |
| `v2_val` | 0.5 | `sign` | 3.260 [3.103; 3.473] | 4.889 [4.730; 5.093] | 100.0% [100.0%; 100.0%] |
| `v2_val` | 0.7 | `unstable` | 3.828 [3.280; 4.286] | 4.932 [4.002; 5.804] | 78.5% [73.0%; 83.7%] |
| `v2_val` | 0.7 | `oscillatory` | 1.766 [1.733; 1.820] | 1.354 [1.239; 1.512] | 97.5% [95.5%; 99.2%] |
| `v2_val` | 0.7 | `sign` | 2.349 [2.273; 2.374] | 2.554 [2.482; 2.604] | 100.0% [100.0%; 100.0%] |
| `v2_val` | 1 | `unstable` | 4.343 [4.130; 4.520] | 3.372 [3.030; 4.102] | 99.5% [98.5%; 100.0%] |
| `v2_val` | 1 | `oscillatory` | 2.335 [2.242; 2.419] | 1.227 [1.127; 1.370] | 97.5% [95.5%; 99.2%] |
| `v2_val` | 1 | `sign` | 3.444 [3.343; 3.523] | 1.685 [1.657; 1.766] | 100.0% [100.0%; 100.0%] |
| `v2_val` | 1.4 | `unstable` | 16.605 [13.890; 19.990] | 3.395 [2.871; 3.930] | 32.8% [26.5%; 39.3%] |
| `v2_val` | 1.4 | `oscillatory` | 3.503 [3.301; 3.706] | 1.355 [1.252; 1.509] | 95.0% [92.3%; 97.3%] |
| `v2_val` | 1.4 | `sign` | 14.322 [12.380; 19.392] | 3.278 [2.954; 3.485] | 72.0% [62.7%; 80.3%] |
| `v2_val` | 2 | `unstable` | 3.392 [3.203; 3.708] | н/д | 0.0% [0.0%; 0.0%] |
| `v2_val` | 2 | `oscillatory` | 6.663 [5.646; 7.906] | 1.752 [1.594; 1.949] | 77.8% [72.2%; 83.3%] |
| `v2_val` | 2 | `sign` | 3.663 [3.300; 4.170] | н/д | 0.0% [0.0%; 0.0%] |
| `v2_valb` | 0.5 | `unstable` | 7.125 [6.135; 7.769] | 4.721 [4.166; 5.547] | 33.0% [26.8%; 39.5%] |
| `v2_valb` | 0.5 | `oscillatory` | 1.484 [1.471; 1.511] | 1.821 [1.664; 2.051] | 98.7% [97.3%; 99.7%] |
| `v2_valb` | 0.5 | `sign` | 3.034 [2.876; 3.238] | 4.647 [4.481; 4.859] | 100.0% [100.0%; 100.0%] |
| `v2_valb` | 0.7 | `unstable` | 4.206 [3.569; 4.761] | 5.254 [4.559; 6.241] | 76.5% [71.0%; 82.0%] |
| `v2_valb` | 0.7 | `oscillatory` | 1.746 [1.706; 1.782] | 1.497 [1.403; 1.718] | 98.7% [97.3%; 99.7%] |
| `v2_valb` | 0.7 | `sign` | 2.339 [2.253; 2.374] | 2.512 [2.433; 2.581] | 100.0% [100.0%; 100.0%] |
| `v2_valb` | 1 | `unstable` | 4.479 [4.227; 4.706] | 3.793 [3.242; 4.400] | 100.0% [100.0%; 100.0%] |
| `v2_valb` | 1 | `oscillatory` | 2.275 [2.177; 2.357] | 1.354 [1.227; 1.491] | 98.3% [96.7%; 99.7%] |
| `v2_valb` | 1 | `sign` | 3.531 [3.409; 3.644] | 1.696 [1.655; 1.789] | 100.0% [100.0%; 100.0%] |
| `v2_valb` | 1.4 | `unstable` | 15.980 [13.914; 18.771] | 3.481 [2.873; 4.232] | 32.3% [26.2%; 38.7%] |
| `v2_valb` | 1.4 | `oscillatory` | 3.363 [3.122; 3.656] | 1.528 [1.382; 1.675] | 95.8% [93.5%; 98.0%] |
| `v2_valb` | 1.4 | `sign` | 16.525 [14.525; 21.436] | 3.185 [3.035; 3.613] | 66.3% [57.0%; 75.3%] |
| `v2_valb` | 2 | `unstable` | 3.447 [3.240; 3.601] | н/д | 0.0% [0.0%; 0.0%] |
| `v2_valb` | 2 | `oscillatory` | 5.816 [5.197; 6.895] | 1.819 [1.644; 2.068] | 72.3% [66.2%; 78.2%] |
| `v2_valb` | 2 | `sign` | 3.584 [3.213; 4.036] | н/д | 0.0% [0.0%; 0.0%] |

## Ограничения и сомнения

- Робастный baseline проверяет угловые возмущения PID-коэффициентов, а не возмущения параметров объекта `K,T,ωn,ζ,θ`.
- `Ms` рассчитывается по линейной частотной модели, а IAE — по ограниченной нелинейной симуляции; это сопоставление разных свойств, не критерий выбора одного показателя вместо другого.
- Результаты только на validation-данных; доверительные интервалы не включают неопределённость повторного обучения учителя.

## Что дальше

По предварительно зафиксированному правилу P2 в этой постановке недостижим для проверенных кандидатов в заметной части ячеек. Новое обучение учителя остановлено; решение принять провал P2 или запросить отдельную поправку к PREREG остаётся за человеком.

## Воспроизводимость

- Seed профилей: base `20261715` с индексом профиля; bootstrap `20261215`; robust helper использует детерминированную сетку без случайного выбора.
- Время: 345.0 с.
- Созданы: `ideal_v2/run_part3_pretest.py`, `ideal_v2/reports/part_3_protocol.md`, `ideal_v2/reports/part_3_pretest.md`, `ideal_v2/reports/part_3_ms_iae_tradeoff.svg`, `ideal_v2/results/part_3_pretest.json`.
- Команды: `& '.venv\Scripts\python.exe' '-m' 'ideal_v2.run_part3_pretest' '--smoke'`; затем при оценке менее 2 часов — `& '.venv\Scripts\python.exe' '-m' 'ideal_v2.run_part3_pretest'`.
