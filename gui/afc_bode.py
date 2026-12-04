"""Частотные характеристики физического объекта и фактического RL-регулятора.

FIR-матрица сети включает все отсчёты входного окна; ``freq_analysis`` также
включает накопитель команды ``u[t] = u[t-1] + du[t]``. Анализ использует
замороженную линеаризацию ОДУ и локальную unsaturated-ветвь политики; графики
не являются доказательством глобальной устойчивости нелинейного контура.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel

import config
import freq_analysis as FA
from gui.nomenclature import PRODUCT_OF, items
from gui.plots import FigureWidget

MINUS_ONE = -1.0
NYQUIST_ZOOM_X = (-2.0, 0.0)
NYQUIST_ZOOM_Y = (-1.0, 1.0)
_RESPONSE_CACHE = {}


def full_hodograph(w, response):
    """Замкнутая кривая ω ∈ [0, 2π]: вторая половина - комплексное сопряжение первой."""
    w_full = np.concatenate([w, 2.0 * np.pi - w[::-1]])
    curve = np.concatenate([response, np.conj(response)[:, ::-1]], axis=1)
    return w_full, curve


def negative_real_crossings(curve):
    """Сколько раз кривая пересекает отрицательную вещественную полуось левее -1."""
    curve = np.asarray(curve).reshape(-1)
    re, im = curve.real, curve.imag
    count = 0
    for j in range(curve.size - 1):
        i0, i1 = im[j], im[j + 1]
        if not (i0 * i1 < 0.0):                                  # смена знака Im - только там есть пересечение
            continue
        t = -i0 / (i1 - i0)
        crossing = re[j] + t * (re[j + 1] - re[j])
        if crossing < MINUS_ONE:
            count += 1
    return count


def nyquist_diagnosis(characteristic):
    """Обобщённый критерий по охватам det(I + L) вокруг начала координат."""
    count = winding_number(characteristic)
    return f"winding det(I+L) = {count}"


def winding_number(curve):
    """Число обходов начала координат замкнутой кривой (знак: + против часовой)."""
    pts = np.concatenate([np.asarray(curve).reshape(-1), np.asarray(curve).reshape(-1)[:1]])
    if pts.size < 4 or np.min(np.abs(pts)) < 1e-12:               # кривая проходит через 0 - угол не определён
        return 0
    ang = np.unwrap(np.angle(pts))
    return int(round(float(np.sum(np.diff(ang))) / (2.0 * np.pi)))


class FrequencyResponseBase:
    """Общая логика частотных характеристик: выбор номенклатуры + расчёт отклика.

    Намеренно НЕ наследник QWidget: расчёт (_open_loop/_responses) не трогает Qt и
    работает на объекте, созданном через object.__new__ без QApplication (PySide6
    запрещает object.__new__ для наследников QWidget). Конкретные графики наследуют
    (FrequencyResponseBase, FigureWidget) - Qt-часть приходит из FigureWidget.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.combo = QComboBox()
        for item in items():
            self.combo.addItem(item["name"], item["key"])
        self.combo.setCurrentIndex(0)
        self.combo.currentIndexChanged.connect(self.refresh)
        self.tick_combo = QComboBox()
        for tick in FA.DEFAULT_FREQUENCY_TICKS:
            self.tick_combo.addItem(f't = {tick}', int(tick))
        self.tick_combo.setCurrentIndex(
            next((i for i in range(self.tick_combo.count())
                  if self.tick_combo.itemData(i) == FA.DEFAULT_LINEARIZATION_T), 0))
        self.tick_combo.currentIndexChanged.connect(self.refresh)

        self.w = np.linspace(1e-4, np.pi, 1200)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.layout().addWidget(self.status_label)

        try:
            self._fir, self._fir_meta = FA.load_controller_fir()
            self._freq_error = None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._fir, self._fir_meta = None, None
            self._freq_error = f"Нет FIR линеаризации сети: {exc}. Запустите tools/linearize_network.py."
        self._analysis = None

        # self.refresh() убран из базового класса:
        # потомки создают оси (self.ax / self.ax_mag / self.ax_ph) уже после super().__init__()
        # и сами вызывают refresh() в конце своего конструктора.

    def control_row(self):
        row = QHBoxLayout()
        row.addWidget(QLabel("Номенклатура:"))
        row.addWidget(self.combo, 1)
        row.addWidget(QLabel("Такт программы:"))
        row.addWidget(self.tick_combo)
        row.addStretch()
        return row

    def set_controller_fir(self, fir, metadata=None):
        """Set coefficients linearized from the loaded actor and redraw this view."""
        fir = np.asarray(fir, dtype=float)
        if fir.ndim != 2 or fir.shape[0] != config.N_PARAMS or not np.isfinite(fir).all():
            raise ValueError(f'Некорректная FIR-матрица регулятора: {fir.shape}')
        self._fir = fir.copy()
        self._fir_meta = metadata or {}
        self._freq_error = None
        self._analysis = None
        self.refresh()

    def _status_text(self, key, method, winding=None):
        product = PRODUCT_OF.get(key, PRODUCT_OF['shaft'])
        if self._analysis is None:
            return (f'{method}: локальная устойчивость не рассчитана; ОУ: {product}; '
                    f'такт линеаризации: {self.tick_combo.currentData()}. {self._freq_error}')

        status = self._analysis['stability']
        rho = self._analysis['spectral_radius']
        internal_status = self._analysis['internal_stability']
        internal_rho = self._analysis['internal_spectral_radius']
        labels = {
            'stable': ('локально устойчива по выходу',
                       f'ρ_out={rho:.6f} < {1.0 - FA.STABILITY_MARGIN:.6f}'),
            'marginal': ('выходная система на границе / без требуемого запаса',
                         f'ρ_out={rho:.6f} не имеет требуемого запаса'),
            'unstable': ('локально неустойчива по выходу', f'ρ_out={rho:.6f} > 1'),
        }
        label, reason = labels[status]
        point_status = self._analysis['point_stability']
        point_rho = self._analysis['point_spectral_radius']
        point_internal_status = self._analysis['point_internal_stability']
        point_internal_rho = self._analysis['point_internal_spectral_radius']
        deadzone_active = self._fir_meta.get('deadzone_active') if self._fir_meta else None
        point_fir = np.asarray(self._fir_meta.get('fir_at_operating_point', ()), dtype=float)
        point_u_prev = np.asarray(
            self._fir_meta.get('du_du_prev_at_operating_point', ()), dtype=float)
        point_hold = (deadzone_active is not None and not np.asarray(deadzone_active, dtype=bool).any()
                      and point_fir.size and point_u_prev.size
                      and np.max(np.abs(point_fir)) <= 1e-12
                      and np.max(np.abs(point_u_prev)) <= 1e-12)
        point_reason = (' Deadzone подавляет все локальные производные DU; состояние команды u_prev удерживается, '
                        'поэтому point-ветвь не является устойчивой обратной связью.' if point_hold else '')
        point_text = (f'Точная точка deadzone: {point_status}, '
                      f'ρ_out={point_rho:.6f}; internal={point_internal_status} '
                      f'(ρ_int={point_internal_rho:.6f}); это локальная производная около feature=0.'
                      f'{point_reason} ')
        internal = (f'Внутренние моды: {internal_status}, ρ_int={internal_rho:.6f}; '
                    f'полный ρ={self._analysis["full_spectral_radius"]:.6f}.')
        if internal_status == 'marginal':
            internal += ' Нейтральная внутренняя динамика не скрыта и не объявляется асимптотически устойчивой.'
        elif internal_status == 'unstable':
            internal += ' Внутренняя неустойчивость запрещает PASS даже при устойчивом выходе.'
        if method == 'Найквист':
            criterion = (f'Критерий Найквиста: winding det(I+L) вокруг 0 = {winding}; '
                         'его трактуют с числом неустойчивых полюсов разомкнутой модели.')
        elif method == 'Обобщённый Найквист det(I+L)':
            criterion = (f'Обобщённый критерий Найквиста: winding det(I+L) вокруг 0 = {winding}; '
                         'класс сверяется с выходными полюсами замкнутого контура.')
        else:
            criterion = 'Боде показывает разомкнутый контур; итоговый класс определён по выходным полюсам.'
        gate = 'Частотный gate: PASS.' if self._analysis['accepted'] else 'Частотный gate: FAIL.'
        return (f'{method}: активная ветвь {label} — {reason}. {point_text}ОУ: {product}; такт линеаризации: '
                f'{self._analysis["tick"]}. {internal} {gate} {criterion}\n'
                'Замороженная локальная линеаризация ненасыщенной ветви; не доказывает '
                'глобальную устойчивость нелинейного объекта.')

    def _open_loop(self, key):
        """Open-loop MIMO response; displayed branches are eigenloci of the loop matrix."""
        if self._fir is None:
            self._analysis = None
            return self.w, np.zeros((config.N_PARAMS, self.w.size), dtype=complex), np.ones(self.w.size, dtype=complex)
        product = PRODUCT_OF.get(key, PRODUCT_OF['shaft'])
        tick = int(self.tick_combo.currentData())
        u_prev_jac = np.asarray(
            self._fir_meta.get('du_du_prev_active', np.zeros((config.N_PARAMS, config.N_PARAMS))),
            dtype=float,
        )
        point_fir = np.asarray(self._fir_meta.get('fir_at_operating_point', self._fir), dtype=float)
        point_u_prev_jac = np.asarray(
            self._fir_meta.get('du_du_prev_at_operating_point', u_prev_jac), dtype=float)
        cache_key = (product, self._fir.shape, self._fir.tobytes(), u_prev_jac.tobytes(),
                     point_fir.tobytes(), point_u_prev_jac.tobytes(), tick, self.w.size)
        cached = _RESPONSE_CACHE.get(cache_key)
        if cached is None:
            analysis = FA.analyze(product, self._fir, t=tick,
                                  points=self.w.size, u_prev_jac=u_prev_jac)
            point_analysis = FA.analyze(
                product, point_fir, t=tick, points=self.w.size, u_prev_jac=point_u_prev_jac)
            modes = analysis['modes']
            point_modes = point_analysis['modes']
            analysis.update({
                'spectral_radius': modes['output_radius'],
                'stability': modes['output_status'],
                'internal_spectral_radius': modes['internal_radius'],
                'internal_stability': modes['internal_status'],
                'full_spectral_radius': modes['full_radius'],
                'point_spectral_radius': point_modes['output_radius'],
                'point_stability': point_modes['output_status'],
                'point_internal_spectral_radius': point_modes['internal_radius'],
                'point_internal_stability': point_modes['internal_status'],
                'accepted': modes['accepted'] and point_modes['accepted'],
            })
            eigenloci, characteristic = analysis['eigenloci'], analysis['characteristic']
            cached = (eigenloci, characteristic, analysis)
            _RESPONSE_CACHE[cache_key] = cached
        eigenloci, characteristic, self._analysis = cached
        return self.w, eigenloci, characteristic

    def _responses(self, key):
        """Частотные характеристики: частота, eigenloci L(z), det(I + L(z))."""
        return self._open_loop(key)

    def refresh(self):
        raise NotImplementedError


class NyquistPlot(FrequencyResponseBase, FigureWidget):
    """АФХ — годограф Найквиста РАЗОМКНУТОГО контура L(z)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ax_full, self.ax_zoom = self.figure.subplots(
            1, 2, gridspec_kw={'width_ratios': [1.35, 1.0]}
        )
        self.refresh()

    def refresh(self):
        key = self.combo.currentData()
        w, L, characteristic = self._responses(key)
        _, L_full = full_hodograph(w, L)
        characteristic_full = np.concatenate([characteristic, np.conj(characteristic[::-1])])

        for ax, title in ((self.ax_full, 'Полный годограф Найквиста'),
                          (self.ax_zoom, 'Область около критической точки −1')):
            ax.clear()
            ax.set_title(title, fontsize=13, pad=10)
            ax.set_xlabel("Re λᵢ(L)", fontsize=11)
            ax.set_ylabel("Im λᵢ(L)", fontsize=11)
            ax.axhline(0, color='k', lw=0.8, alpha=0.5)
            ax.axvline(0, color='k', lw=0.8, alpha=0.5)
            ax.plot([MINUS_ONE], [0.0], 'rx', ms=10, mew=2, label="Критическая точка −1")
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=10)
        for i in range(L_full.shape[0]):
            for ax in (self.ax_full, self.ax_zoom):
                ax.plot(L_full[i].real, L_full[i].imag, color='tab:blue',
                        alpha=0.25 if i else 0.95, lw=2.0 if i == 0 else 0.9,
                        label='Собственные ветви λᵢ(L)' if i == 0 else '_nolegend_')
        self.ax_full.set_aspect('equal', adjustable='datalim')
        self.ax_zoom.set_xlim(*NYQUIST_ZOOM_X)
        self.ax_zoom.set_ylim(*NYQUIST_ZOOM_Y)
        self.ax_zoom.set_aspect('equal', adjustable='box')
        self.ax_full.legend(loc='best', fontsize=8, framealpha=0.9)
        self.ax_zoom.legend(loc='best', fontsize=8, framealpha=0.9)
        self.status_label.setText(self._status_text(
            key, 'Найквист', winding=winding_number(characteristic_full)))
        self.canvas.draw_idle()


class BodePlot(FrequencyResponseBase, FigureWidget):
    """Боде — ЛАЧХ и ЛФЧХ РАЗОМКНУТОГО контура L(z)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ax_mag, self.ax_ph = self.figure.subplots(
            2, 1, sharex=True, gridspec_kw={'height_ratios': [3, 2]}
        )
        self.ax_mag.set_title(
            "Собственные ветви разомкнутого контура L(z)",
            fontsize=14, pad=10,
        )
        self.ax_mag.set_ylabel("|λᵢ(L)|, дБ", fontsize=12)
        self.ax_ph.set_ylabel("∠λᵢ(L), град", fontsize=12)
        self.ax_ph.set_xlabel("Нормированная частота ω (рад/такт), 0 .. π", fontsize=12)
        self.refresh()

    def refresh(self):
        key = self.combo.currentData()
        w, L, _ = self._responses(key)
        mag = 20.0 * np.log10(np.maximum(np.abs(L), 1e-12))
        ph = np.degrees(np.angle(L))

        self.ax_mag.clear()
        self.ax_ph.clear()
        self.ax_mag.set_title(
            "Собственные ветви разомкнутого контура L(z)",
            fontsize=14, pad=10,
        )
        self.ax_mag.set_ylabel("|λᵢ(L)|, дБ", fontsize=12)
        self.ax_ph.set_ylabel("∠λᵢ(L), град", fontsize=12)
        self.ax_ph.set_xlabel("Нормированная частота ω (рад/такт), 0 .. π", fontsize=12)
        for i in range(L.shape[0]):
            self.ax_mag.plot(w, mag[i], color='tab:blue', alpha=0.25, lw=1)
            self.ax_ph.plot(w, ph[i], color='tab:orange', alpha=0.25, lw=1)
        self.ax_mag.plot(
            w, mag[0], color='tab:blue', lw=2.2, label=f"|λᵢ(L)|, {self.combo.currentText()}"
        )
        self.ax_ph.plot(w, ph[0], color='tab:orange', lw=2.2,
                        label=f"∠λᵢ(L), {self.combo.currentText()}")
        self.ax_mag.axhline(0, color='k', lw=0.8, alpha=0.5, label="0 дБ")
        self.ax_ph.axhline(0, color='k', lw=0.8, alpha=0.5)
        for ax in (self.ax_mag, self.ax_ph):
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=11)
            ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
        self.ax_ph.set_yticks([-180, -135, -90, -45, 0, 45, 90])
        self.status_label.setText(self._status_text(key, 'Боде'))
        self.canvas.draw_idle()


class GeneralizedNyquistPlot(FrequencyResponseBase, FigureWidget):
    """Обобщённый MIMO-критерий Найквиста по det(I + L(z))."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ax = self.figure.subplots()
        self.ax.set_title("Обобщённый Найквист: det(I + L(z))", fontsize=14, pad=10)
        self.ax.set_xlabel("Re det(I + L)", fontsize=12)
        self.ax.set_ylabel("Im det(I + L)", fontsize=12)
        self.refresh()

    def refresh(self):
        key = self.combo.currentData()
        w, _, characteristic = self._responses(key)
        D = np.concatenate([characteristic, np.conj(characteristic[::-1])])

        self.ax.clear()
        self.ax.set_title("Обобщённый Найквист: det(I + L(z))", fontsize=14, pad=10)
        self.ax.set_xlabel("Re det(I + L)", fontsize=12)
        self.ax.set_ylabel("Im det(I + L)", fontsize=12)
        self.ax.plot(
            D.real, D.imag, color='tab:purple', lw=2.2,
            label=f"det(I + L), {self.combo.currentText()}",
        )
        self.ax.plot([0.0], [0.0], 'rx', ms=10, mew=2, label="Начало координат")
        self.ax.axhline(0, color='k', lw=0.8, alpha=0.5)
        self.ax.axvline(0, color='k', lw=0.8, alpha=0.5)
        self.ax.grid(alpha=0.3)
        self.ax.tick_params(labelsize=11)
        self.ax.legend(loc='lower left', fontsize=10, framealpha=0.9)

        winding = winding_number(D)
        self.status_label.setText(self._status_text(
            key, 'Обобщённый Найквист det(I+L)', winding=winding))
        self.canvas.draw_idle()


MihailovPlot = GeneralizedNyquistPlot


class MikhailovPlot(FrequencyResponseBase, FigureWidget):
    """Classical Mikhailov diagram after a bilinear map of the discrete closed loop."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ax_curve, self.ax_phase = self.figure.subplots(1, 2, gridspec_kw={'width_ratios': [1.2, 1.0]})
        self._mikhailov = None
        self.refresh()

    @staticmethod
    def _result_line(title, result):
        phase = ('not defined: the characteristic curve crosses the origin at a unit-circle pole'
                 if result['phase_change_rad'] is None else
                 f"Δarg={np.degrees(result['phase_change_rad']):.3f}°, "
                 f"expected={np.degrees(result['expected_phase_change_rad']):.3f}°, "
                 f"phase check={'consistent' if result['phase_consistent'] else 'not verified'}")
        return (f"{title}: full-state {result['status']}, ρ={result['spectral_radius']:.8f}, "
                f"boundary roots={result['boundary_roots']} (z=-1: {result['minus_one_roots']}), "
                f"bilinear roots: LHP={result['stable_transformed_roots']}, "
                f"RHP={result['unstable_transformed_roots']}; {phase}.")

    def refresh(self):
        key = self.combo.currentData()
        self.ax_curve.clear()
        self.ax_phase.clear()
        self.ax_curve.set_title('Годограф характеристического полинома', fontsize=13, pad=10)
        self.ax_curve.set_xlabel('Re q(jΩ)', fontsize=11)
        self.ax_curve.set_ylabel('Im q(jΩ)', fontsize=11)
        self.ax_phase.set_title('Фазовый ход Михайлова', fontsize=13, pad=10)
        self.ax_phase.set_xlabel('Нормированная частота Ω', fontsize=11)
        self.ax_phase.set_ylabel('arg q(jΩ), град', fontsize=11)
        self.ax_phase.set_xscale('log')
        for ax in (self.ax_curve, self.ax_phase):
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=10)
        if self._fir is None:
            self.status_label.setText(self._status_text(key, 'Михайлов'))
            self.canvas.draw_idle()
            return

        self._responses(key)
        analysis = self._analysis
        active = FA.discrete_mikhailov_from_poles(analysis['poles'])
        point_fir = np.asarray(
            self._fir_meta.get('fir_at_operating_point', self._fir), dtype=float)
        point_u_prev = np.asarray(
            self._fir_meta.get('du_du_prev_at_operating_point', np.zeros((config.N_PARAMS, config.N_PARAMS))),
            dtype=float)
        point_state = FA.closed_loop_matrix(
            analysis['A'], analysis['B'], analysis['C'], point_fir,
            u_prev_jac=point_u_prev)
        point = FA.discrete_mikhailov_analysis(point_state)
        self._mikhailov = {'active': active, 'point': point}

        for label, result, color, style in (
                ('Активная локальная ветвь', active, 'tab:blue', '-'),
                ('Точная точка deadzone', point, 'tab:orange', '--')):
            self.ax_curve.plot(result['response'].real, result['response'].imag,
                               color=color, linestyle=style, lw=2.0, label=label)
            self.ax_phase.plot(result['omega'][1:], np.degrees(result['phase_rad'][1:]),
                               color=color, linestyle=style, lw=1.8, label=label)
        self.ax_curve.plot([0.0], [0.0], 'rx', ms=9, mew=2, label='Нуль полинома')
        self.ax_curve.axhline(0.0, color='k', lw=0.7, alpha=0.5)
        self.ax_curve.axvline(0.0, color='k', lw=0.7, alpha=0.5)
        self.ax_curve.set_aspect('equal', adjustable='datalim')
        self.ax_curve.legend(loc='best', fontsize=8, framealpha=0.9)
        self.ax_phase.legend(loc='best', fontsize=8, framealpha=0.9)

        output_modes = analysis['modes']
        status = '\n'.join((
            'Михайлов: критерий полного характеристического полинома после билинейного преобразования.',
            f"ОУ: {PRODUCT_OF.get(key, PRODUCT_OF['shaft'])}; такт линеаризации: {analysis['tick']}.",
            self._result_line('Активная ветвь', active),
            self._result_line('Точная точка deadzone', point),
            (f"Выходной frozen-time gate: {'PASS' if output_modes['accepted'] else 'FAIL'}; "
             f"ρ_out={output_modes['output_radius']:.8f}, internal={output_modes['internal_status']} "
             f"(ρ_int={output_modes['internal_radius']:.8f})."),
            'Дискретные полюса преобразованы z=(1+s)/(1-s); годограф построен для полного '
            'характеристического полинома замкнутой LTI-линеаризации. Это локальная замороженная '
            'модель ненасыщенной ветви, не доказательство глобальной устойчивости нелинейного объекта.'
        ))
        self.status_label.setText(status)
        self.canvas.draw_idle()
