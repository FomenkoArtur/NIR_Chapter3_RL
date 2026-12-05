from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QTextBrowser,
    QTabWidget, QVBoxLayout, QWidget,
)

import numpy as np

import config
from closed_loop import reduction_percent
import hw
import rl_control
import rl_trainer
from config import G, N_PARAMS
from config_rl import RL
from gui.ahp_weights import ahp_stage_reports, weights_at
from gui.afc_bode import BodePlot, GeneralizedNyquistPlot, MikhailovPlot, NyquistPlot
from gui.labels import PARAMETERS, config_rows
from gui.nomenclature import items
from gui.plots import ChartPlot, SimulationPlot, TrainingPlot
from gui.simulation import (EpisodeResult, available_scenarios, scenario_description,
                            simulate_all)
from gui.workers import ExperimentWorker, TrainWorker
from ode_regulators import MPC as MPCController, PID as PIDController
import plant_equations as O

# === ОПЦИОНАЛЬНЫЙ МОДУЛЬ ИНДИКАТОРА СОСТОЯНИЯ ===
try:
    from gui.rpms_indicator import attach_rpms_indicator
except ImportError:
    attach_rpms_indicator = None

WEIGHTS_PATH = Path(rl_trainer.OUT_FILE)
MODE_LABELS = {
    'rl': "CNN/RL",
    'pid_shaft_fixed': "PID с вала (без перенастройки)",
    'pid': "PID для изделия",
    'mpc': "MPC для изделия",
}


def make_table(headers, rows=0):
    table = QTableWidget(rows, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def set_cell(table, row, column, text, align=Qt.AlignCenter):
    item = QTableWidgetItem(str(text))
    item.setTextAlignment(align | Qt.AlignVCenter)
    table.setItem(row, column, item)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Система автоматического управления качеством продукции — апробация контура")
        self.resize(1920, 1080)

        self.model = None
        self.results = {}
        self.scenario = None
        self.experiment_frame = None
        self.train_worker = None
        self.experiment_worker = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance_frame)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_simulation_tab(), "Моделирование")
        self.tabs.addTab(self._build_chart_tab(), "Контрольные карты Шухарта")
        self.train_tab = self._build_training_tab()
        self.tabs.addTab(self.train_tab, "Обучение регулятора")
        self.tabs.addTab(self._build_experiment_tab(), "Таблица 1 (эксперимент)")
        self.tabs.addTab(self._build_parameters_tab(), "Параметры модели")

        # Частотные характеристики замкнутого контура с RL
        self.afc_plot = NyquistPlot()
        self.bode_plot = BodePlot()
        self.generalized_nyquist_plot = GeneralizedNyquistPlot()
        self.mikhailov_plot = MikhailovPlot()
        self.tabs.addTab(self._build_afc_tab(), "АФХ")
        self.tabs.addTab(self._build_bode_tab(), "Боде")
        self.tabs.addTab(self._build_generalized_nyquist_tab(), "Обобщённый Найквист det(I+L)")
        self.tabs.addTab(self._build_mikhailov_tab(), "Михайлов")
        self.tabs.addTab(self._build_graph_reading_tab(), "Как читать графики")

        self.model_label = QLabel()
        self.statusBar().addPermanentWidget(self.model_label)
        self._set_model(None)
        self._try_load_default_weights()
        self._update_speed()

    def _build_simulation_tab(self):
        tab = QWidget()
        root = QHBoxLayout(tab)

        params_box = QGroupBox("Параметры прогона")
        form = QFormLayout(params_box)
        self.scenario_box = QComboBox()
        for key, description in available_scenarios():
            self.scenario_box.addItem(f"{key} — {description}", key)
        self.scenario_note = QLabel()
        self.scenario_note.setWordWrap(True)
        self.scenario_box.currentIndexChanged.connect(self._update_scenario_notice)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.5, 1.5)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setValue(1.0)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(config.SEED)

        self.nomenclature_box = QComboBox()
        for item in items():
            self.nomenclature_box.addItem(item["name"], item["key"])

        self.product_switch_check = QCheckBox("Смена изделия в этом прогоне")
        self.product_switch_box = QComboBox()
        for item in items():
            self.product_switch_box.addItem(item["name"], item["key"])
        if self.product_switch_box.count() > 1:
            self.product_switch_box.setCurrentIndex(1)
        self.product_switch_tick = QSpinBox()
        self.product_switch_tick.setRange(1, config.T_TOTAL - 1)
        self.product_switch_tick.setValue(int(O.T_RAMP))
        self.product_switch_check.toggled.connect(self._set_product_switch_controls)
        self._set_product_switch_controls(False)

        self.animate_check = QCheckBox("Анимировать построение графика")
        self.animate_check.setChecked(True)
        self.run_button = QPushButton("Запустить моделирование")
        self.run_button.clicked.connect(self.run_simulation)

        form.addRow("Сценарий", self.scenario_box)
        form.addRow(self.scenario_note)
        form.addRow("Масштаб возмущения", self.scale_spin)
        form.addRow("Зерно ГСЧ (seed)", self.seed_spin)
        form.addRow("Номенклатура", self.nomenclature_box)
        form.addRow(self.product_switch_check)
        form.addRow("Следующее изделие", self.product_switch_box)
        form.addRow("Такт смены", self.product_switch_tick)
        form.addRow(self.animate_check)
        form.addRow(self.run_button)

        playback_box = QGroupBox("Воспроизведение")
        playback = QVBoxLayout(playback_box)
        self.play_button = QPushButton("Воспроизвести")
        self.play_button.clicked.connect(self.toggle_playback)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, config.T_TOTAL)
        self.frame_slider.setValue(config.T_TOTAL)
        self.frame_slider.valueChanged.connect(self._on_frame_changed)
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(1, 10)
        self.speed_slider.setValue(8)
        self.speed_slider.valueChanged.connect(self._update_speed)
        self.frame_label = QLabel(f"t = {config.T_TOTAL} / {config.T_TOTAL}")
        playback.addWidget(self.play_button)
        playback.addWidget(self.frame_label)
        playback.addWidget(self.frame_slider)
        playback.addWidget(QLabel("Скорость"))
        playback.addWidget(self.speed_slider)

        metrics_box = QGroupBox("Базы масштабирования и регуляторы (разомкнутый ОУ — справочно)")
        metrics_layout = QVBoxLayout(metrics_box)
        self.metrics_table = make_table([
            "Показатель", "PID с вала (fixed)", "PID изделия (retuned)",
            "MPC изделия", "CNN/RL", "ОУ (справ.)",
        ], 5)
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.metrics_table.setMaximumHeight(255)
        self.reduction_label = QLabel("Снижение IAE RL относительно перенастроенного PID: —")
        self.mpc_reduction_label = QLabel("Снижение IAE RL относительно MPC: —")
        self.gap_closure_label = QLabel(
            "Диагностическое закрытие IAE-разрыва (fixed PID → retuned PID): —; один прогон, не acceptance"
        )
        metrics_layout.addWidget(self.metrics_table)
        metrics_layout.addWidget(self.reduction_label)
        metrics_layout.addWidget(self.mpc_reduction_label)
        metrics_layout.addWidget(self.gap_closure_label)

        self.save_plot_button = QPushButton("Сохранить график в PNG")
        self.save_plot_button.clicked.connect(self.save_simulation_plot)

        left = QVBoxLayout()
        left.addWidget(params_box)
        left.addWidget(playback_box)
        left.addWidget(metrics_box)

        # Индикатор встраивается СТРОГО для RL
        if attach_rpms_indicator is not None:
            self.rpms_indicator = attach_rpms_indicator(self, left)

        left.addWidget(self.save_plot_button)
        left.addStretch()

        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(440)

        self.sim_plot = SimulationPlot()
        root.addWidget(left_widget)
        root.addWidget(self.sim_plot, 1)
        return tab

    def _set_product_switch_controls(self, enabled):
        self.product_switch_box.setEnabled(enabled)
        self.product_switch_tick.setEnabled(enabled)

    def _update_scenario_notice(self, *_):
        if self.scenario_box.currentData() == 'S5':
            self.scenario_note.setText(
                "S5 — report-only сценарий печи. Он не входит в официальные S1–S4 acceptance gates и не заменяет их."
            )
            self.scenario_note.setStyleSheet('color: #9c5700; font-weight: bold;')
        else:
            self.scenario_note.setText('')
            self.scenario_note.setStyleSheet('')

    def _build_chart_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QHBoxLayout()
        self.chart_param_box = QComboBox()
        for symbol, name, operation in PARAMETERS:
            self.chart_param_box.addItem(f"{symbol} — {name} ({operation})")
        self.chart_mode_box = QComboBox()
        for key, label in MODE_LABELS.items():
            self.chart_mode_box.addItem(label, key)
        self.chart_param_box.currentIndexChanged.connect(self._refresh_chart)
        self.chart_mode_box.currentIndexChanged.connect(self._refresh_chart)
        controls.addWidget(QLabel("Показатель:"))
        controls.addWidget(self.chart_param_box, 1)
        controls.addWidget(QLabel("Вариант контура:"))
        controls.addWidget(self.chart_mode_box)
        self.chart_plot = ChartPlot()
        layout.addLayout(controls)
        layout.addWidget(self.chart_plot, 1)
        return tab

    def _build_training_tab(self):
        tab = QWidget()
        root = QHBoxLayout(tab)
        left = QVBoxLayout()
        self.train_button = QPushButton("Обучить регулятор")
        self.train_button.clicked.connect(self.start_training)
        self.stop_button = QPushButton("Остановить обучение")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_training)
        self.load_button = QPushButton("Загрузить веса...")
        self.load_button.clicked.connect(self.load_weights_dialog)
        self.save_weights_button = QPushButton("Сохранить веса...")
        self.save_weights_button.clicked.connect(self.save_weights_dialog)
        self.iters_spin = QSpinBox()
        self.iters_spin.setRange(1, 100000)
        self.iters_spin.setValue(RL['PPO']['ITERS'])
        iters_row = QHBoxLayout()
        iters_row.addWidget(QLabel("Итераций PPO"))
        iters_row.addWidget(self.iters_spin, 1)
        self.hw_label = QLabel(self._hardware_text())
        self.hw_label.setWordWrap(True)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 1)
        self.train_log = QPlainTextEdit()
        self.train_log.setReadOnly(True)
        left.addLayout(iters_row)
        left.addWidget(self.hw_label)
        left.addWidget(self.train_button)
        left.addWidget(self.stop_button)
        left.addWidget(self.load_button)
        left.addWidget(self.save_weights_button)
        left.addWidget(self.train_progress)
        left.addWidget(self.train_log, 1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(360)
        self.train_plot = TrainingPlot()
        root.addWidget(left_widget)
        root.addWidget(self.train_plot, 1)
        return tab

    def _build_experiment_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QHBoxLayout()
        self.experiment_button = QPushButton(
            f"Запустить эксперимент ({config.N_REAL} реализаций × 3 сценария)"
        )
        self.experiment_button.clicked.connect(self.start_experiment)
        self.export_button = QPushButton("Экспорт в CSV...")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_experiment)
        self.experiment_progress = QProgressBar()
        self.experiment_progress.setRange(0, 1)
        controls.addWidget(self.experiment_button)
        controls.addWidget(self.export_button)
        controls.addWidget(self.experiment_progress, 1)
        self.experiment_table = make_table(
            ["Сценарий", "Особая причина изменчивости", "Ts_PID, тактов", "Ts_MPC, тактов", "Ts_RL, тактов",
             "IAE_PID", "IAE_MPC", "IAE_RL", "Снижение IAE относительно PID, %",
             "Снижение IAE относительно MPC, %", "IAE без регулятора (справочно)",
             "Вне [0,05; 0,95] PID, %", "Вне [0,05; 0,95] MPC, %",
             "Вне [0,05; 0,95] RL, %", "Вне [0,05; 0,95] без регулятора, %"]
        )
        self.false_alarm_label = QLabel("S4: доля тактов с ложным срабатыванием CNN/RL: —")
        layout.addLayout(controls)
        layout.addWidget(self.experiment_table, 1)
        layout.addWidget(self.false_alarm_label)
        return tab

    def _build_parameters_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        charts_box = QGroupBox("Контрольные границы и веса частных критериев (калибровка цифрового двойника)")
        charts_layout = QVBoxLayout(charts_box)
        weight_ticks = (0, O.T_QUENCH, O.T_RAMP, max(O.T_SWITCH))
        weight_headers = [f"Вес w(t={tick})" for tick in weight_ticks]
        charts_table = make_table(["№", "Показатель", "Операция", "CL(t=0)", "LCL(t=0)",
                                   "UCL(t=0)", *weight_headers], len(PARAMETERS))
        program = O.nominal_program(O.product_params(O.BASE_PRODUCT, 1), config.T_TOTAL)[0]
        half_width = O.band(program[None, :, :])[0]
        weights = [weights_at(tick, N_PARAMS) for tick in weight_ticks]
        for i, (symbol, name, operation) in enumerate(PARAMETERS):
            set_cell(charts_table, i, 0, symbol)
            set_cell(charts_table, i, 1, name, Qt.AlignLeft)
            set_cell(charts_table, i, 2, operation, Qt.AlignLeft)
            set_cell(charts_table, i, 3, f"{program[0, i]:.4f}")
            set_cell(charts_table, i, 4, f"{program[0, i] - half_width[0, i]:.4f}")
            set_cell(charts_table, i, 5, f"{program[0, i] + half_width[0, i]:.4f}")
            for column, stage_weights in enumerate(weights, start=6):
                set_cell(charts_table, i, column, f"{stage_weights[i]:.4f}")
        charts_layout.addWidget(charts_table)

        stage_reports = ahp_stage_reports(N_PARAMS)
        stage_table = make_table(["Такт/переход", "Матрица парных сравнений", "λmax", "CI", "CR", "Проверка"],
                                 len(stage_reports))
        for row, report in enumerate(stage_reports):
            set_cell(stage_table, row, 0, str(report["tick"]))
            set_cell(stage_table, row, 1, report["label"], Qt.AlignLeft)
            set_cell(stage_table, row, 2, f"{report['lambda_max']:.4f}")
            set_cell(stage_table, row, 3, f"{report['CI']:.4f}")
            set_cell(stage_table, row, 4, f"{report['CR']:.4f}")
            set_cell(stage_table, row, 5, "согласована" if report["consistent"] else "CR ≥ 0,10")
        charts_layout.addWidget(stage_table)
        charts_layout.addWidget(QLabel(
            "CR рассчитан для исходной матрицы Саати каждой фазы; между переходами приоритетные векторы плавно смешиваются."
        ))

        config_box = QGroupBox("Параметры эксперимента (config.py и config_rl.py, только чтение)")
        config_layout = QVBoxLayout(config_box)
        rows = config_rows()
        config_table = make_table(["Параметр", "Значение", "Описание"], len(rows))
        for i, (name, value, description) in enumerate(rows):
            set_cell(config_table, i, 0, name, Qt.AlignLeft)
            set_cell(config_table, i, 1, value)
            set_cell(config_table, i, 2, description, Qt.AlignLeft)
        config_layout.addWidget(config_table)

        layout.addWidget(charts_box, 1)
        layout.addWidget(config_box, 2)
        return tab

    def _build_afc_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addLayout(self.afc_plot.control_row())
        layout.addWidget(self.afc_plot, 1)
        return tab

    def _build_bode_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addLayout(self.bode_plot.control_row())
        layout.addWidget(self.bode_plot, 1)
        return tab

    def _build_generalized_nyquist_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addLayout(self.generalized_nyquist_plot.control_row())
        layout.addWidget(self.generalized_nyquist_plot, 1)
        return tab

    def _build_mikhailov_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addLayout(self.mikhailov_plot.control_row())
        layout.addWidget(self.mikhailov_plot, 1)
        return tab

    def _build_graph_reading_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        browser = QTextBrowser()
        guide_path = Path(__file__).resolve().parents[1] / 'docs' / 'GRAPH_READING_GUIDE.md'
        browser.setMarkdown(guide_path.read_text(encoding='utf-8'))
        layout.addWidget(browser)
        self.graph_reading_browser = browser
        return tab

    def _set_model(self, model):
        self.model = model
        if model is None:
            self.model_label.setText("Регулятор: не обучен")
        else:
            self.model_label.setText("Регулятор: RL (PPO), готов")
            try:
                from tools.linearize_network import linearize
                (fir, _, base_du, active, fir_at_point,
                 u_prev_active, u_prev_at_point) = linearize(model.ac, config.WINDOW)
                metadata = {'operating_du': base_du.tolist(), 'deadzone_active': active.tolist(),
                            'fir_at_operating_point': fir_at_point.tolist(),
                            'du_du_prev_active': u_prev_active.tolist(),
                            'du_du_prev_at_operating_point': u_prev_at_point.tolist()}
                for plot in (self.afc_plot, self.bode_plot,
                             self.generalized_nyquist_plot, self.mikhailov_plot):
                    plot.set_controller_fir(fir, metadata)
            except Exception as exc:
                self.statusBar().showMessage(f"Частотная линеаризация сети не выполнена: {exc}", 10000)

    @staticmethod
    def _hardware_text():
        try:
            return f"Вычисления: {hw.describe()}"
        except Exception as exc:
            return f"Вычисления: устройство не определено ({exc})"

    def _try_load_default_weights(self):
        if WEIGHTS_PATH.exists() or Path(rl_trainer.COLAB_FILE).exists():
            self._load_weights(None, silent=True)

    def _load_weights(self, path, silent=False):
        try:
            model = rl_control.load_controller(path)
        except Exception as exc:
            if not silent:
                QMessageBox.critical(self, "Ошибка загрузки весов", str(exc))
            return
        self._set_model(model)
        self.train_log.appendPlainText(f"Загружены веса RL-регулятора: {path or WEIGHTS_PATH}")

    def _set_busy(self, busy, training=False):
        for widget in (self.run_button, self.train_button, self.load_button,
                       self.save_weights_button, self.experiment_button, self.iters_spin):
            widget.setEnabled(not busy)
        self.stop_button.setEnabled(busy and training)
        if busy:
            self.timer.stop()
            self.play_button.setText("Воспроизвести")

    def _require_model(self):
        if self.model is not None:
            return True
        QMessageBox.warning(
            self, "Регулятор не обучен",
            "Обучите регулятор или загрузите веса на вкладке «Обучение регулятора»."
        )
        self.tabs.setCurrentWidget(self.train_tab)
        return False

    def run_simulation(self):
        try:
            scenario = self.scenario_box.currentData()
            seed = self.seed_spin.value()
            scale = self.scale_spin.value()
            nom_key = self.nomenclature_box.currentData()
            next_nom_key = self.product_switch_box.currentData() if self.product_switch_check.isChecked() else None
            if next_nom_key == nom_key:
                QMessageBox.warning(self, "Смена изделия", "Выберите номенклатуру, отличную от исходной.")
                return

            self.timer.stop()
            self.play_button.setText("Воспроизвести")

            self.results = simulate_all(
                scenario, seed, scale, nom_key, self.model, next_nom_key,
                self.product_switch_tick.value() if next_nom_key is not None else None)
            self.scenario = scenario

            description = scenario_description(scenario)
            if scenario == 'S5':
                description += " [REPORT-ONLY; excluded from official S1–S4 gates]"
            if next_nom_key is not None:
                next_name = self.product_switch_box.currentText()
                description += (f"; смена изделия на {next_name} в такте "
                                f"{self.product_switch_tick.value()} (физическое состояние сохранено)")
            self.sim_plot.show_results(self.results, scenario, description, scale, seed)

            self._fill_metrics()
            self._refresh_chart()

            if self.animate_check.isChecked():
                self.frame_slider.setValue(0)
                self.sim_plot.set_frame(0)
                self.timer.start()
                self.play_button.setText("Пауза")
            else:
                self.frame_slider.setValue(config.T_TOTAL)
                self.sim_plot.set_frame(config.T_TOTAL)

        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "Ошибка моделирования", f"Произошла ошибка:\n{str(e)}")

    def _fill_metrics(self):
        rows = ["Ts, тактов", "IAE", "Доля тактов |u| > порога, %", "Макс. |ΔK| после t0",
                "Доля тактов с Nᵢ вне [0,05; 0,95], %"]
        none = self.results.get('none')  # Если нет регулятора, считаем пустым
        fixed_pid = self.results.get('pid_shaft_fixed')
        pid = self.results.get('pid')
        mpc = self.results.get('mpc')
        rl = self.results.get('rl')

        for row, name in enumerate(rows):
            set_cell(self.metrics_table, row, 0, name, Qt.AlignLeft)
            set_cell(self.metrics_table, row, 1, self._metric_text(fixed_pid, row))
            set_cell(self.metrics_table, row, 2, self._metric_text(pid, row))
            set_cell(self.metrics_table, row, 3, self._metric_text(mpc, row))
            set_cell(self.metrics_table, row, 4, self._metric_text(rl, row))
            set_cell(self.metrics_table, row, 5, self._metric_text(none, row))

        reduction = reduction_percent(pid.iae, rl.iae) if pid is not None and rl is not None else None
        if reduction is not None:
            self.reduction_label.setText(f"Снижение IAE RL относительно перенастроенного PID: {reduction:.1f} %")
        elif pid is not None and rl is not None:
            self.reduction_label.setText(
                "Снижение IAE RL относительно перенастроенного PID: не определено (IAE_PID ≈ 0)"
            )
        else:
            self.reduction_label.setText("Снижение IAE RL относительно перенастроенного PID: —")

        mpc_reduction = reduction_percent(mpc.iae, rl.iae) if mpc is not None and rl is not None else None
        if mpc_reduction is not None:
            self.mpc_reduction_label.setText(f"Снижение IAE RL относительно MPC: {mpc_reduction:.1f} %")
        elif mpc is not None and rl is not None:
            self.mpc_reduction_label.setText("Снижение IAE RL относительно MPC: не определено (IAE_MPC ≈ 0)")
        else:
            self.mpc_reduction_label.setText("Снижение IAE RL относительно MPC: —")

        if fixed_pid is not None and pid is not None and rl is not None:
            reference_gap = fixed_pid.iae - pid.iae
            if reference_gap >= 0.10 * max(fixed_pid.iae, 1e-12):
                closure = (fixed_pid.iae - rl.iae) / reference_gap
                self.gap_closure_label.setText(
                    f"Диагностическое закрытие IAE-разрыва (fixed PID → retuned PID): "
                    f"{closure:.3f}; один прогон, не acceptance"
                )
            else:
                self.gap_closure_label.setText(
                    "Диагностическое закрытие IAE-разрыва: не определено "
                    "(разрыв PID меньше 10% fixed IAE); один прогон, не acceptance"
                )
        else:
            self.gap_closure_label.setText(
                "Диагностическое закрытие IAE-разрыва (fixed PID → retuned PID): —; один прогон, не acceptance"
            )

    @staticmethod
    def _metric_text(result, row):
        if result is None:
            return "—"
        if row == 0:
            horizon = min(config.T_OBS, len(result.K) - result.t0)
            return f"> {horizon}" if result.ts >= horizon else str(result.ts)
        if row == 1:
            return f"{result.iae:.2f}"
        if row == 2:
            return f"{100 * result.idle_rate:.1f}"
        if row == 3:
            window = abs(result.K[result.t0:result.t0 + config.T_OBS] - config.G)
            return f"{window.max():.3f}"
        return f"{100 * result.oc_rate:.0f}"

    def _refresh_chart(self):
        if not self.results:
            return
        mode = self.chart_mode_box.currentData()
        result = self.results.get(mode)
        if result is None:
            mode, result = next(iter(self.results.items()))
        self.chart_plot.show_chart(result, self.chart_param_box.currentIndex(), MODE_LABELS.get(mode, mode))

    def toggle_playback(self):
        if not self.results:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Воспроизвести")
            return
        if self.frame_slider.value() >= config.T_TOTAL:
            self.frame_slider.setValue(0)
        self.timer.start()
        self.play_button.setText("Пауза")

    def _advance_frame(self):
        value = self.frame_slider.value() + 1
        if value >= config.T_TOTAL:
            self.timer.stop()
            self.play_button.setText("Воспроизвести")
        self.frame_slider.setValue(min(value, config.T_TOTAL))

    def _on_frame_changed(self, value):
        self.frame_label.setText(f"t = {value} / {config.T_TOTAL}")
        if self.results:
            self.sim_plot.set_frame(value)

    def _update_speed(self):
        self.timer.setInterval(210 - 20 * self.speed_slider.value())

    def save_simulation_plot(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить график", "переходный_процесс.png", "PNG (*.png)"
        )
        if path:
            self.sim_plot.save(path)
            self.statusBar().showMessage(f"График сохранён: {path}", 5000)

    def start_training(self):
        self.train_log.clear()
        self.train_plot.reset()
        self.train_progress.setRange(0, self.iters_spin.value())
        self.train_progress.setValue(0)
        self._set_busy(True, training=True)
        worker = TrainWorker(self.iters_spin.value(), self)
        worker.iter_done.connect(self._on_iter_done)
        worker.message.connect(self.train_log.appendPlainText)
        worker.succeeded.connect(self._on_training_succeeded)
        worker.failed.connect(self._on_training_failed)
        self.train_worker = worker
        worker.start()

    def stop_training(self):
        if self.train_worker is not None:
            self.train_worker.request_stop()
            self.stop_button.setEnabled(False)

    def _on_iter_done(self, iteration, ret, kl, val_j):
        checked = val_j == val_j
        self.train_plot.add_point(iteration, ret, val_j if checked else None)
        self.train_progress.setValue(iteration)
        self.train_log.appendPlainText(
            f"Итерация {iteration}: доход = {ret:.3f}, KL = {kl:.4f}" + (f", J = {val_j:.3f}" if checked else "")
        )

    def _on_training_succeeded(self, model):
        rl_trainer.save(model.ac, WEIGHTS_PATH)
        self._set_model(model)
        self.train_log.appendPlainText(f"Обучение завершено. Веса сохранены: {WEIGHTS_PATH}")
        self._finish_training()

    def _on_training_failed(self, message):
        self.train_log.appendPlainText(f"Ошибка: {message}")
        self._finish_training()

    def _finish_training(self):
        self.train_progress.setRange(0, 1)
        self._set_busy(False)
        self.train_worker = None

    def load_weights_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Загрузить веса", str(WEIGHTS_PATH.parent), "PyTorch (*.pt *.pth)")
        if path:
            self._load_weights(path)

    def save_weights_dialog(self):
        if self.model is None:
            QMessageBox.information(self, "Нет весов", "Регулятор ещё не обучен.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить веса", str(WEIGHTS_PATH), "PyTorch (*.pt)")
        if path:
            rl_trainer.save(self.model.ac, path)
            self.statusBar().showMessage(f"Веса сохранены: {path}", 5000)

    def start_experiment(self):
        if not self._require_model():
            return
        self.experiment_progress.setRange(0, 0)
        self._set_busy(True)
        worker = ExperimentWorker(self.model, self)
        worker.succeeded.connect(self._on_experiment_succeeded)
        worker.failed.connect(self._on_experiment_failed)
        self.experiment_worker = worker
        worker.start()

    def _on_experiment_succeeded(self, frame, false_alarm):
        self.experiment_frame = frame
        self.experiment_table.setRowCount(len(frame))
        for row in range(len(frame)):
            for column in range(frame.shape[1]):
                align = Qt.AlignLeft if column == 1 else Qt.AlignCenter
                set_cell(self.experiment_table, row, column, frame.iat[row, column], align)
        self.false_alarm_label.setText(
            f"S4: доля тактов с ложным срабатыванием CNN/RL: {false_alarm:.2f} %"
        )
        self.export_button.setEnabled(True)
        self._finish_experiment()

    def _on_experiment_failed(self, message):
        QMessageBox.critical(self, "Ошибка эксперимента", message)
        self._finish_experiment()

    def _finish_experiment(self):
        self.experiment_progress.setRange(0, 1)
        self._set_busy(False)
        self.experiment_worker = None

    def export_experiment(self):
        if self.experiment_frame is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт таблицы", "Таблица_1.csv", "CSV (*.csv)")
        if path:
            self.experiment_frame.to_csv(path, index=False, sep=';', encoding='utf-8-sig')
            self.statusBar().showMessage(f"Таблица сохранена: {path}", 5000)

    def closeEvent(self, event):
        if self.train_worker is not None:
            self.train_worker.request_stop()
            self.train_worker.wait()
        if self.experiment_worker is not None:
            self.experiment_worker.wait()
        super().closeEvent(event)