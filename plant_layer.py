"""
Устаревший legacy-модуль. Его ``PlantODESystem`` не входит в активный пакетный
контур; используйте ``plant_equations`` и ``plant_batch``.

Импорт этого модуля намеренно завершается понятной ошибкой вместо попытки
загрузить отсутствующий класс старой модели.

ЕДИНИЦА ВРЕМЕНИ (важно!)
-----------------------
Один такт управления равен ``PLANT_DT`` секундам (по умолчанию 2.0 с).
Все постоянные времени ``PlantODESystem.tau`` заданы в СЕКУНДАХ, а горизонт
эпизода в GUI/RL равен ``T_TOTAL = 140`` тактов. Поэтому:

    один такт = PLANT_DT = 2.0 с,  140 тактов = 280 с процесса.

При таком выборе полный цикл закалки (heat_end = 40 с, hold_end = 85 с,
cool_end = 150 с) укладывается внутрь эпизода, а скачок S2 величиной 1.6 ед.
карты по каналу 6 восстанавливается быстрее 20 тактов:
1.6 / (dt * |b6| / tau6) = 1.6 / (2 * 0.9 / 10) ~= 9 тактов при u = 1.
Отношение dt / tau_min = 2 / 7 ~= 0.29 оставляет RK4 глубоко внутри области
устойчивости.

Что делает модуль
-----------------
``ode_params_for(key)`` переводит физические параметры номенклатуры (масса,
жёсткость, скорость износа, теплоотдача) в переопределения параметров
``PlantODESystem``. ``PlantLayer`` инкапсулирует ОДУ, шаг RK4, линеаризацию
дискретного шага и соглашения о знаках управления.

Соглашения
----------
* Состояние ``x`` и управление ``u`` — массивы ``(8,)`` или ``(B, 8)``.
* ``d = x - g(t)`` — отклонение от программы; ``d = 0`` при ``u = 0`` есть
  программная траектория.
* ``static_gain()`` возвращает ``b_ii`` — непрерывный коэффициент передачи
  ``d_i / u_i`` (знак сохраняется: при ``b_ii < 0`` положительное ``u_i``
  уменьшает ``d_i``).
* ``control_sign()`` возвращает ``-sign(B_d[i, i])``: ``+1`` означает, что
  положительное управление уменьшает отклонение канала, ``-1`` — наоборот.
* Шум и возмущение задаются в единицах ``dx/dt``; ``step_rate`` принимает
  темп в единицах состояния за такт и делит его на ``dt``.
"""

from __future__ import annotations

raise RuntimeError(
    "Legacy plant_layer не поддерживается; используйте plant_equations и plant_batch."
)

import numpy as np

from gui.nomenclature import physical_params
from plant import plant as _twin_plant

#: Длительность одного такта управления, с.
PLANT_DT = 2.0

# Опорные физические значения (номинал "вал"). Через них нормируются
# масштабы массы, жёсткости, износа и теплоотдачи.
MASS_REF = 12.5            # кг
STIFF_REF = 2.4e7          # Н/м
HEAT_REF = 18.0            # Вт/(м2*K)
TOOL_WEAR_REF = 3.3e-3     # 1/с
T_WEAR_REF = 300.0         # с, номинальная постоянная износа

# Допустимый диапазон удельной эффективности управления |b_ii| / tau_i, 1/с.
AUTHORITY_MIN = 0.005
AUTHORITY_MAX = 0.2

#: Центр шкалы контрольных карт из цифрового двойника (для chart_state).
X_CHART = np.asarray(_twin_plant.x_bar, dtype=float).copy()

# Номинальный экземпляр нужен только для чтения структурных матриц b и tau:
# так мы не дублируем числовые коэффициенты в этом модуле.
_DEFAULT_ODE = PlantODESystem()
_DIAG = np.diag_indices(PlantODESystem.N_STATES)


def _validate_control_authority(ode: PlantODESystem) -> None:
    """Проверить, что каждый канал остаётся управляемым по порядку величины.

    Условие ``0.005 <= |b_ii| / tau_i <= 0.2`` (1/с) означает, что канал
    реагирует на управление за единицы-десятки секунд: не «заморожен» и не
    «взрывается» при выбранном шаге PLANT_DT.
    """
    rate = np.abs(np.diag(ode.b)) / np.asarray(ode.tau, dtype=float)
    bad = (rate < AUTHORITY_MIN) | (rate > AUTHORITY_MAX)
    if np.any(bad):
        ch = np.where(bad)[0].tolist()
        raise AssertionError(
            "Нарушена управляемость PlantODESystem: |b_ii|/tau_i вне "
            f"[{AUTHORITY_MIN}, {AUTHORITY_MAX}] 1/с для каналов {ch}; "
            f"значения = {np.round(rate, 6).tolist()}"
        )


# Проверка физики уже на импорте: номинальная модель обязана быть управляемой.
_validate_control_authority(_DEFAULT_ODE)


def _ode_params_from_physics(phys: dict) -> dict:
    """Перевести физические параметры в переопределения PlantODESystem.

    Физический смысл отображений:

    * ``mass`` -> масштаб постоянных времени: ``tau_factor =
      clamp((mass / MASS_REF) ** 0.5, 0.5, 2.5)``. Собственная частота
      колебаний растёт как ``sqrt(k/m)``, поэтому более массивный узел
      инерционнее (больше tau).
    * ``stiffness`` -> запас управляющего воздействия: диагональ ``b``
      умножается на ``clamp(stiffness / STIFF_REF, 0.6, 1.6)``. Жёсткая
      система сильнее откликается на ту же команду.
    * ``tool_wear_rate`` -> постоянная износа:
      ``t_wear = T_WEAR_REF * (TOOL_WEAR_REF / tool_wear_rate)``. Быстрее
      изнашивается — раньше насыщается (меньше t_wear).
    * ``heat_transfer`` -> тепловые каналы 3 и 7 (индексы 2 и 6): ``rad7`` и
      соответствующие ``tau`` умножаются на
      ``clamp(HEAT_REF / heat_transfer, 0.5, 2.0)``. Лучше теплоотвод —
      быстрее тепловая динамика (меньше tau) и сильнее излучение.
    """
    mass = float(phys["mass"])
    stiffness = float(phys["stiffness"])
    wear_rate = float(phys["tool_wear_rate"])
    heat_transfer = float(phys["heat_transfer"])

    tau_factor = float(np.clip((mass / MASS_REF) ** 0.5, 0.5, 2.5))
    authority = float(np.clip(stiffness / STIFF_REF, 0.6, 1.6))
    heat_factor = float(np.clip(HEAT_REF / heat_transfer, 0.5, 2.0))

    tau = _DEFAULT_ODE.tau.copy() * tau_factor
    # Каналы 2 (температура резания) и 6 (температура заготовки) — тепловые.
    tau[[2, 6]] *= heat_factor

    # b собираем из эталонной матрицы, масштабируя только диагональ.
    b = _DEFAULT_ODE.b.copy()
    b[_DIAG] = b[_DIAG] * authority

    t_wear = T_WEAR_REF * (TOOL_WEAR_REF / wear_rate)
    rad7 = float(_DEFAULT_ODE.params["rad7"]) * heat_factor

    return {"tau": tau, "b": b, "t_wear": t_wear, "rad7": rad7}


def ode_params_for(key: str) -> dict:
    """Параметры PlantODESystem для номенклатуры ``key``.

    Возвращает только те ключи, которые понимает ``PlantODESystem``:
    ``tau`` (8,), ``b`` (8x8), ``t_wear`` и ``rad7``. Легаси-параметры
    ``a, c, k, tau, delay`` находятся в legacy-метаданных номенклатуры.
    """
    return _ode_params_from_physics(physical_params(key))


def make_plant(nomenclature: str = "shaft", dt: float | None = None) -> "PlantLayer":
    """Создать PlantLayer для номенклатуры (dt по умолчанию PLANT_DT)."""
    return PlantLayer(nomenclature, PLANT_DT if dt is None else dt)


def layer_from_physics(phys: dict, dt: float | None = None,
                       key: str = "shaft") -> "PlantLayer":
    """PlantLayer по АБСОЛЮТНЫМ физическим параметрам (mass, stiffness, ...).

    Нужен доменной рандомизации: параметры эпизода уже пересчитаны из
    базового изделия, поэтому номенклатура key служит только меткой.
    """
    params = _ode_params_from_physics(phys)
    return PlantLayer(key, PLANT_DT if dt is None else dt, params=params)


class PlantLayer:
    """Обёртка над PlantODESystem с фиксированным тактом и линеаризацией."""

    def __init__(self, key: str = "shaft", dt: float = PLANT_DT,
                 params: dict | None = None):
        self.key = str(key)
        self.dt = float(PLANT_DT if dt is None else dt)
        if self.dt <= 0.0:
            raise ValueError(f"dt должен быть > 0, получено {self.dt}")

        base = ode_params_for(self.key)
        if params:
            base = dict(base)
            base.update(params)
        self.ode = PlantODESystem(base)
        #: Псевдоним для кода, который ожидает «plant»-объект.
        self.plant = self.ode

        _validate_control_authority(self.ode)

    # ------------------------------------------------------------------
    # Состояние и уставка
    # ------------------------------------------------------------------
    def initial_state(self, batch: int = 1) -> np.ndarray:
        """Начальное состояние: ``(8,)`` при batch == 1, иначе ``(batch, 8)``."""
        x0 = self.ode.initial_state()
        if int(batch) == 1:
            return x0
        return np.repeat(x0[None, :], int(batch), axis=0)

    def setpoint(self, t) -> np.ndarray:
        """Уставка программы g(t), делегируется в PlantODESystem."""
        return self.ode.setpoint(t)

    def tolerance(self) -> np.ndarray:
        """Допуски ±delta_i, shape (8,)."""
        return self.ode.tolerance()

    def chart_state(self, x, t) -> np.ndarray:
        """Перевести отклонение в шкалу контрольной карты: x - g(t) + X_CHART.

        Форма сохраняется для согласованных x и t: ``(8,)`` + скаляр -> ``(8,)``,
        ``(B, 8)`` + скаляр/``(B,)`` -> ``(B, 8)``.
        """
        x_arr = np.asarray(x, dtype=float)
        g = np.asarray(self.ode.setpoint(t), dtype=float)
        return x_arr - g + X_CHART

    # ------------------------------------------------------------------
    # Интегрирование
    # ------------------------------------------------------------------
    def _substeps(self, x_arr, t):
        """Число подшагов на такт по локальной жёсткости чаттер-канала (5).

        Кубический член ``mu*d*(1-(d/chat_amp)^2)`` при ``|d| > chat_amp``
        даёт сильное возвращающее действие: производная растёт как
        ``3*(d/chat_amp)^2``. При ``dt = 2`` с RK4 теряет устойчивость уже при
        ``|d5| ~ 4``, поэтому шаг дробится на столько частей, чтобы
        ``h * |lambda| <= 1.5`` (предел RK4 ~ 2.78). Возвращает массив (B,)
        целых чисел подшагов.
        """
        p, dt = self.ode.params, float(self.dt)
        x5 = np.asarray(x_arr, dtype=float)
        if x5.ndim == 1:
            x5 = x5[None, :]
        d5 = x5[:, 5] - np.asarray(self.ode.setpoint(t), dtype=float)[..., 5]
        amp = float(p["chat_amp"])
        wear = float(np.max(self.ode._wear(t)))
        mu = float(p["chat_mu"]) + float(p["chat_wear"]) * wear
        lam = mu * np.maximum(3.0 * (d5 / amp) ** 2 - 1.0, 0.0) / float(self.ode.tau[5])
        n = np.ceil(dt * lam / 1.5).astype(int)
        return np.clip(n, 1, 16)

    def step(self, x, u, t, noise=None, disturbance=None) -> np.ndarray:
        """Один такт RK4, векторизованный по batch, с адаптивными подшагами.

        x, u: ``(8,)`` или ``(B, 8)``. noise/disturbance: аддитивные добавки
        к dx/dt (той же формы или broadcast). Входные массивы не изменяются.
        Формально это по-прежнему один такт ``dt``: подшаги нужны только там,
        где кубический член чаттера делает шаг численно жёстким.
        """
        x_arr = np.asarray(x, dtype=float)
        u_arr = np.asarray(u, dtype=float)
        dt = float(self.dt)
        single = x_arr.ndim == 1
        x_b = x_arr.reshape(1, -1) if single else x_arr
        u_b = np.asarray(u_arr, dtype=float)
        if u_b.ndim == 1:
            u_b = np.broadcast_to(u_b, x_b.shape).copy()

        extra = np.zeros_like(x_b, dtype=float)
        if noise is not None:
            extra = extra + np.asarray(noise, dtype=float)
        if disturbance is not None:
            extra = extra + np.asarray(disturbance, dtype=float)
        if extra.ndim == 1:
            extra = np.broadcast_to(extra, x_b.shape)

        def deriv(state, time):
            return self.ode.derivatives(state, u_arr, time) + extra

        n_sub = self._substeps(x_b, t)
        out = np.array(x_b, dtype=float, copy=True)
        for n in np.unique(n_sub):
            idx = np.where(n_sub == n)[0]
            xs, ex, us = out[idx], extra[idx], u_b[idx]
            h = dt / int(n)
            def f(state, time, e=ex):
                return self.ode.derivatives(state, us, time) + e
            for j in range(int(n)):
                ts = t + j * h
                k1 = f(xs, ts)
                k2 = f(xs + 0.5 * h * k1, ts + 0.5 * h)
                k3 = f(xs + 0.5 * h * k2, ts + 0.5 * h)
                k4 = f(xs + h * k3, ts + h)
                xs = xs + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            out[idx] = xs
        return out[0] if single else out

    def step_rate(self, x, u, t, rate=None, noise=None) -> np.ndarray:
        """Шаг с возмущением, заданным в единицах состояния за такт.

        В scenarios.py темпы rate заданы как приращение состояния за такт,
        поэтому в ОДУ они переводятся делением на dt.
        """
        disturbance = None if rate is None else np.asarray(rate, dtype=float) / self.dt
        return self.step(x, u, t, noise=noise, disturbance=disturbance)

    # ------------------------------------------------------------------
    # Линеаризация
    # ------------------------------------------------------------------
    def linearize(self, x0=None, u0=None, t0: float = 0.0,
                  eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """Дискретные A_d (8x8), B_d (8x8) центральными разностями step().

        A_d[:, j] = d step / d x_j, B_d[:, j] = d step / d u_j в точке
        (x0, u0, t0). Возвращаются float64-матрицы.
        """
        if x0 is None:
            x0 = self.ode.initial_state()
        if u0 is None:
            u0 = np.zeros(PlantODESystem.N_STATES, dtype=float)
        x0 = np.asarray(x0, dtype=float).reshape(PlantODESystem.N_STATES)
        u0 = np.asarray(u0, dtype=float).reshape(PlantODESystem.N_STATES)

        n = PlantODESystem.N_STATES
        a_d = np.zeros((n, n), dtype=float)
        b_d = np.zeros((n, n), dtype=float)
        for j in range(n):
            dx = np.zeros(n, dtype=float)
            dx[j] = eps
            a_d[:, j] = (self.step(x0 + dx, u0, t0)
                         - self.step(x0 - dx, u0, t0)) / (2.0 * eps)
            b_d[:, j] = (self.step(x0, u0 + dx, t0)
                         - self.step(x0, u0 - dx, t0)) / (2.0 * eps)
        return a_d, b_d

    # ------------------------------------------------------------------
    # Соглашения о знаках
    # ------------------------------------------------------------------
    def static_gain(self) -> np.ndarray:
        """Статический коэффициент передачи ``d_i / u_i = b_ii``, shape (8,).

        Знак b_ii сохраняется: отрицательное значение означает, что
        положительное u_i уменьшает отклонение d_i (см. CONTROL_MAP).
        """
        return np.diag(self.ode.b).astype(float).copy()

    def control_sign(self) -> np.ndarray:
        """Знак управления по каналам: ``-sign(B_d[i, i])``, shape (8,).

        ``+1`` — положительное u_i уменьшает отклонение канала i;
        ``-1`` — уменьшает отрицательное u_i.
        """
        _, b_d = self.linearize()
        s = -np.sign(np.diag(b_d)).astype(float)
        s[s == 0.0] = 1.0
        return s

    # ------------------------------------------------------------------
    # Доменная рандомизация
    # ------------------------------------------------------------------
    def with_variants(self, variants: list[dict]) -> "VariantPlant":
        """Построить набор вариантов объекта для доменной рандомизации.

        Каждый словарь может содержать:
        * ``key`` — другая номенклатура;
        * физические поля ``mass``, ``stiffness``, ``tool_wear_rate``,
          ``heat_transfer`` — вариация физики;
        * ``params`` или произвольные ключи PlantODESystem — прямая замена.
        """
        layers = []
        for variant in variants:
            v = dict(variant or {})
            key = str(v.pop("key", self.key))

            phys = physical_params(key)
            for name in ("mass", "stiffness", "tool_wear_rate", "heat_transfer"):
                if name in v:
                    phys[name] = v.pop(name)

            overrides = dict(v.pop("params", {}) or {})
            overrides.update(v)

            params = _ode_params_from_physics(phys)
            params.update(overrides)
            layers.append(PlantLayer(key, self.dt, params=params))
        return VariantPlant(layers)


class VariantPlant:
    """Набор PlantLayer-вариантов; groups задаёт вариант для каждого env."""

    def __init__(self, layers: list[PlantLayer]):
        if not layers:
            raise ValueError("VariantPlant требует хотя бы один вариант")
        self.layers = list(layers)

    def __len__(self) -> int:
        return len(self.layers)

    def initial_state(self, batch: int) -> np.ndarray:
        """Начальное состояние первого варианта: (8,) или (batch, 8)."""
        x0 = self.layers[0].initial_state()
        if int(batch) == 1:
            return x0
        return np.repeat(x0[None, :], int(batch), axis=0)

    def step_groups(self, x, u, t, noise=None, disturbance=None,
                    groups=None) -> np.ndarray:
        """Шаг по группам: env с ``groups == g`` считается вариантом g.

        x, u: ``(8,)`` или ``(B, 8)``; groups: ``(B,)`` или скаляр.
        Возвращает форму, совпадающую с x.
        """
        x_arr = np.asarray(x, dtype=float)
        single = x_arr.ndim == 1
        x_batch = x_arr.reshape(1, -1) if single else x_arr
        if x_batch.shape[-1] != PlantODESystem.N_STATES:
            raise ValueError(
                f"x должен иметь последнюю размерность {PlantODESystem.N_STATES}, "
                f"получено {x_arr.shape}"
            )

        u_arr = np.asarray(u, dtype=float)
        if u_arr.ndim == 1:
            u_arr = np.broadcast_to(u_arr, x_batch.shape).copy()

        batch = x_batch.shape[0]
        if groups is None:
            grp = np.zeros(batch, dtype=int)
        else:
            grp = np.asarray(groups, dtype=int).reshape(-1)
            if grp.size == 1:
                grp = np.full(batch, int(grp[0]), dtype=int)
        if grp.size != batch:
            raise ValueError(f"groups должен иметь длину {batch}, получено {grp.size}")
        if np.any(grp < 0) or np.any(grp >= len(self.layers)):
            raise ValueError(
                f"groups содержит индексы вне [0, {len(self.layers) - 1}]: "
                f"{sorted(set(grp.tolist()))}"
            )

        def take(value, idx):
            if value is None:
                return None
            arr = np.asarray(value, dtype=float)
            return arr if arr.ndim == 1 else arr[idx]

        t_arr = np.asarray(t, dtype=float)
        out = np.empty_like(x_batch)
        for g, layer in enumerate(self.layers):
            idx = np.where(grp == g)[0]
            if idx.size == 0:
                continue
            t_g = t_arr if t_arr.ndim == 0 else t_arr[idx]
            out[idx] = layer.step(
                x_batch[idx], u_arr[idx], t_g,
                noise=take(noise, idx), disturbance=take(disturbance, idx),
            )
        return out[0] if single else out
