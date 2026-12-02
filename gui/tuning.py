"""
Вкладка «Подбор ПИД» (tune_pid.py): запуск, остановка, коэффициенты и лог.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import psutil
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from gui.plots import FigureWidget

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, GREEN = 'tab:blue', 'tab:orange', 'tab:green'


class ProcessRunner(QThread):
    line = Signal(str)
    finished_with = Signal(int)

    def __init__(self, args, parent=None):
        super().__init__(parent)
        self._args = args
        self._proc = None

    def run(self):
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
        flags = 0x08000000 if sys.platform == 'win32' else 0
        try:
            self._proc = subprocess.Popen([sys.executable, '-u'] + self._args, cwd=ROOT, env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                          encoding='utf-8', errors='replace', creationflags=flags)
            for text in self._proc.stdout:
                self.line.emit(text.rstrip())
            self.finished_with.emit(self._proc.wait())
        except Exception as exc:
            self.line.emit(f"Не удалось запустить: {exc}")
            self.finished_with.emit(-1)

    def request_stop(self):
        QTimer.singleShot(1000, self.kill)

    def kill(self):
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
        except psutil.Error:
            pass


class PidPlot(FigureWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ax = self.figure.subplots()
        self.reset()

    def reset(self):
        self.ax.clear()
        self.ax.set_title("Поканальные коэффициенты ПИД на физической модели ОДУ", fontsize=16)
        self.ax.set_ylabel("Коэффициент (логарифмическая шкала)", fontsize=14)
        self.ax.set_xlabel("Канал показателя", fontsize=14)
        self.ax.set_yscale('log')
        self.ax.set_xticks(range(1, 9))
        self.ax.set_xlim(0.7, 8.3)
        self.ax.grid(alpha=0.3, which='both')
        self.ax.tick_params(labelsize=12)
        self.canvas.draw()

    def set_gains(self, gains):
        channels = np.arange(1, 9)
        for key, label, color in (('kp', 'Kp', BLUE), ('ki', 'Ki', ORANGE), ('kd', 'Kd', GREEN)):
            values = np.maximum(np.asarray(gains[key], dtype=float), 1e-6)
            self.ax.plot(channels, values, marker='o', lw=2, color=color, label=label)
        self.ax.legend(loc='best', fontsize=12, framealpha=0.9)
        self.ax.relim()
        self.ax.autoscale_view(scalex=False)
        self.canvas.draw()


class _TuneTab(QWidget):
    def __init__(self, plot, title, summary, parent=None):
        super().__init__(parent)
        self.plot = plot
        self.runner = None
        self.start_button = QPushButton("Запустить подбор")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Остановить")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.summary = QLabel(summary)
        self.summary.setWordWrap(True)
        left = QVBoxLayout()
        left.addWidget(QLabel(title))
        left.addWidget(self.summary)
        left.addWidget(self.start_button)
        left.addWidget(self.stop_button)
        left.addWidget(self.progress)
        left.addWidget(self.log, 1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(360)
        root = QHBoxLayout(self)
        root.addWidget(left_widget)
        root.addWidget(plot, 1)


    def _set_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def launch(self, args):
        self.log.clear()
        self.runner = ProcessRunner(args, self)
        self.runner.line.connect(self.on_line)
        self.runner.finished_with.connect(self.on_done)
        self._set_running(True)
        self.runner.start()

    def stop(self):
        if self.runner is not None:
            self.stop_button.setEnabled(False)
            self.log.appendPlainText("Останавливаю процесс подбора...")
            self.runner.request_stop()

    def on_done(self, code):
        self.log.appendPlainText("Готово." if code == 0 else f"Процесс завершился с кодом {code}.")
        self._set_running(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if code == 0 else 0)
        self.runner = None

    def shutdown(self):
        if self.runner is not None:
            self.runner.request_stop()
            self.runner.kill()
            self.runner.wait(3000)

    def start(self):
        raise NotImplementedError

    def on_line(self, text):
        self.log.appendPlainText(text)


class TunePidTab(_TuneTab):
    RE_GAINS = re.compile(r'^PID_JSON=(.+)$')

    def __init__(self, parent=None):
        super().__init__(PidPlot(), "Подбор ПИД на физическом ОДУ",
                         "Подбираются отдельные Kp, Ki и Kd для восьми каналов на физической модели. "
                         "Расчёт CPU; результат записывается в tuned/pid_ode.json.", parent)

    def start(self):
        self.plot.reset()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.launch(['tune_pid.py'])

    def on_line(self, text):
        super().on_line(text)
        if match := self.RE_GAINS.match(text):
            self.plot.set_gains(json.loads(match.group(1)))


def add_tuning_tabs(window):
    """Добавляет вкладку «Подбор ПИД» в главное окно."""
    tab = TunePidTab()
    window.tabs.addTab(tab, "Подбор ПИД")
    window.tuning_tabs = [tab]
    QApplication.instance().aboutToQuit.connect(lambda: [t.shutdown() for t in [tab]])