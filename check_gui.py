import sys
import os
import numpy as np
os.environ["QT_QPA_PLATFORM"] = "offscreen"  # запускаем без реального окна

import gui
from PySide6.QtWidgets import QApplication
from gui.main_window import MainWindow
from gui.tuning import add_tuning_tabs

def main():
    print("=== ЗАПУСК ПРОВЕРКИ GUI ===")
    app = QApplication(sys.argv)
    window = MainWindow()
    add_tuning_tabs(window)  # добавляем подбор ПИД
    
    # 1. Проверка вкладок
    tabs = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    print(f"Найдено вкладок: {len(tabs)}")
    for t in tabs:
        print(f"  - {t}")
        
    print("\n=== ПРОВЕРКА ПРАВИЛ ===")
    
    # 2. Проверка наличия нужных вкладок
    required_tabs = ["Моделирование", "Контрольные карты Шухарта", "Обучение регулятора",
                     "Таблица 1 (эксперимент)", "Параметры модели", "АФХ", "Боде",
                     "Обобщённый Найквист det(I+L)", "Михайлов", "Как читать графики", "Подбор ПИД"]
    missing_tabs = []
    for req in required_tabs:
        found = any(req in t for t in tabs)
        print(f"Вкладка '{req}': {'OK' if found else 'ОШИБКА (не найдена)'}")
        if not found:
            missing_tabs.append(req)
    if missing_tabs:
        raise AssertionError(f"Не найдены обязательные вкладки: {missing_tabs}")
        
    # 3. Проверка отсутствия лишних вкладок
    banned_tabs = ["Подбор архитектуры"]
    for ban in banned_tabs:
        found = any(ban in t for t in tabs)
        print(f"Вкладка '{ban}' (должна отсутствовать): {'ОШИБКА (присутствует)' if found else 'OK (удалена)'}")
        
    # 4. Проверка ComboBox номенклатуры
    from PySide6.QtWidgets import QComboBox
    expected_nomenclature = ["Вал", "Фланец", "Корпус", "Ось", "Новая номенклатура"]
    combos = window.findChildren(QComboBox)
    nomenclature_found = False
    scenario_found = False
    for c in combos:
        items = [c.itemText(i) for i in range(c.count())]
        if items == expected_nomenclature:
            nomenclature_found = True
        keys = [c.itemData(i) for i in range(c.count())]
        if "S1" in keys:
            required_scenarios = {"S1", "S2", "S3", "S4", "S5", "T6", "T11", "T12"}
            scenario_found = required_scenarios.issubset(keys)
            print(f"ComboBox сценариев: {'OK' if scenario_found else 'ОШИБКА'}; ключи: {keys}")
    if not nomenclature_found:
        raise AssertionError(f"Ожидалась полная номенклатура: {expected_nomenclature}")
    if not scenario_found:
        raise AssertionError("Не найден S5 report-only или обязательный печной сценарий")
    scenario_index = window.scenario_box.findData('S5')
    window.scenario_box.setCurrentIndex(scenario_index)
    if 'report-only' not in window.scenario_note.text().lower():
        raise AssertionError("Для S5 не показано предупреждение report-only")
    if window.metrics_table.columnCount() != 6:
        raise AssertionError("Таблица симуляции не показывает четыре регулятора и справочный ОУ")
    if 'что считать браком' not in window.graph_reading_browser.toPlainText().lower():
        raise AssertionError("Вкладка чтения графиков не загрузила критерии оценки")
    for selector in (window.nomenclature_box, window.product_switch_box):
        selector_items = [selector.itemText(i) for i in range(selector.count())]
        if selector_items != expected_nomenclature:
            raise AssertionError(f"Неполный список изделий в контроле симуляции: {selector_items}")
    print(f"Списки номенклатуры симуляции и смены изделия: OK; элементы: {expected_nomenclature}")
    if (window.product_switch_box.count() != len(expected_nomenclature)
            or window.product_switch_check.isChecked()
            or window.product_switch_box.isEnabled()
            or window.product_switch_tick.isEnabled()):
        raise AssertionError("Контролы смены изделия должны содержать полную номенклатуру и быть выключены по умолчанию")
    print("Смена изделия внутри эпизода: контролы и начальное состояние OK")
    from freq_analysis import DEFAULT_FREQUENCY_TICKS, DEFAULT_LINEARIZATION_T
    from gui.afc_bode import NYQUIST_ZOOM_X, NYQUIST_ZOOM_Y
    if tuple(window.afc_plot.ax_zoom.get_xlim()) != NYQUIST_ZOOM_X:
        raise AssertionError("Некорректный диапазон Nyquist zoom по Re")
    if tuple(window.afc_plot.ax_zoom.get_ylim()) != NYQUIST_ZOOM_Y:
        raise AssertionError("Некорректный диапазон Nyquist zoom по Im")
    for plot in (window.afc_plot, window.bode_plot,
                 window.generalized_nyquist_plot, window.mikhailov_plot):
        status = plot.status_label.text()
        frequency_ticks = [plot.tick_combo.itemData(i) for i in range(plot.tick_combo.count())]
        if frequency_ticks != list(DEFAULT_FREQUENCY_TICKS):
            raise AssertionError(f"Неожиданные такты частотного анализа: {frequency_ticks}")
        if plot.tick_combo.currentData() != DEFAULT_LINEARIZATION_T:
            raise AssertionError("Частотный экран не выбрал штатный такт по умолчанию")
        default_index = plot.tick_combo.currentIndex()
        alternate_index = 0 if default_index != 0 else plot.tick_combo.count() - 1
        plot.tick_combo.setCurrentIndex(alternate_index)
        if plot._analysis is None or plot._analysis['tick'] != plot.tick_combo.currentData():
            raise AssertionError("Смена такта не пересчитала frozen-time линеаризацию")
        plot.tick_combo.setCurrentIndex(default_index)
        local_scope_present = ('локальная замороженная' in status if plot is window.mikhailov_plot else
                               any(marker in status for marker in ('Замороженная локальная',
                                                                   'локальная устойчивость не рассчитана')))
        if 'ОУ:' not in status or 'такт линеаризации:' not in status or not local_scope_present:
            raise AssertionError("Частотная вкладка не вывела обоснованный локальный статус")
        if plot is window.mikhailov_plot:
            markers = ('характеристического полинома', 'Точная точка deadzone:',
                       'Выходной frozen-time gate:')
            missing = [marker for marker in markers if marker not in status]
            if 'phase check=' not in status and 'not defined:' not in status:
                missing.append('phase check= or boundary explanation')
            if plot._mikhailov is None or missing:
                raise AssertionError(
                    f"Вкладка Михайлова не построила характеристический годограф; "
                    f"missing={missing}, report={plot._mikhailov is not None}")
            from freq_analysis import discrete_mikhailov_from_poles
            numeric_report = discrete_mikhailov_from_poles(plot._analysis['poles'])
            gui_report = plot._mikhailov['active']
            if (gui_report['status'] != numeric_report['status']
                    or gui_report['boundary_roots'] != numeric_report['boundary_roots']
                    or not np.allclose(gui_report['characteristic_coefficients'],
                                       numeric_report['characteristic_coefficients'])):
                raise AssertionError("GUI и численный Михайлов не совпадают для одной active-ветви")
        elif plot._analysis is not None and not all(
                marker in status for marker in ('Точная точка deadzone:', 'Внутренние моды:',
                                                 'Частотный gate:')):
            raise AssertionError("Частотная вкладка не показывает point/internal modes и итоговый gate")
        print(f"Статус {type(plot).__name__}: OK")

    # 5. Проверка наличия PID/MPC (косвенно по импортам)
    import gui.main_window as m
    print(f"Импорт PIDController: {'OK' if hasattr(m, 'PIDController') else 'ОШИБКА'}")
    print(f"Импорт MPCController: {'OK' if hasattr(m, 'MPCController') else 'ОШИБКА'}")

    print("\n=== ПРОВЕРКА ЗАВЕРШЕНА ===")
    window.close()
    sys.exit(0)

if __name__ == "__main__":
    main()
