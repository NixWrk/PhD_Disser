# FEM-расчёт Scorpion: Ник и Георгий

Начать с [RESULTS.md](RESULTS.md). Текущий ход — [STATUS.md](STATUS.md). Это отдельный исследовательский пакет; прежний mixed-пакет, утверждённый Word и план не изменены.

Основные файлы:

- `main_results.csv`, `results.json` — A0/A1, свойства, интервалы, радиусы, статусы, отдельные КТ-разности.
- `baseline_and_sensitivities.csv`, `phase_trajectories.csv` — абсолютная база, FEM J, K_V, ρ(t), Δρ(t), V(t).
- `parameters.csv/json` — фактические физические, временные и численные параметры каждого нового сценария.
- `geometry_passport/GEOMETRY.md`, `geometry_passport/*.csv/json` — геометрия, контакты, материалы источников, QC, происхождение.
- `saved_grid_comparison.csv`, `two_layer_comparison.csv`, `two_layer_pulses.csv` — отдельные сравнения моделей.
- `closure_and_record_sensitivity.csv`, `timing_sensitivity.csv`, `k_near_one_sensitivity.csv` — неопределённые замыкания и время.
- `direct_property_checks.csv`, при наличии `extended_volume_checks.csv` и `extended_interval_results.csv` — прямые численные проверки.
- `ct_geometry_atrial_check.csv` — самостоятельный геометрический референс и предсердия; исходные проверенные таблицы читаются из прежнего `ct_reference` без изменения.
- `figures/` — графики; `verification.json` — итоговый контроль, `artifact_manifest.json` — хэши.
- `exploratory/` — локальные наблюдения, конфигурации, матрицы и полные FEM-решения. Исключено из Git. Первичные медицинские массивы не публикуются.

CSV: UTF-8 с BOM, запятая-разделитель, точка в десятичных числах; пустая ячейка означает отсутствующее/неприменимое значение. R в мм, V в мл; ΔV положительно для уменьшения Vstart−Vend. Пульсовые ΔZ/Δρ заданы относительно кандидатного QRS фазы 0.

Команды из корня репозитория (Python с NumPy/SciPy/pandas/Matplotlib, MATLAB с Optimization Toolbox и установленным EIDORS):

```powershell
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/prepare_fem.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/launch_fem.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/analyze_fem.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/compare_two_layer.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/sensitivity_checks.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/build_parameters.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/build_report.py'
python -B -X utf8 'Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/verify.py'
```

Готовые FEM-решения переиспользуются лишь при совпадении хэшей конфигурации, драйвера и канонического ядра. Исправление кода после запуска не является разрешением пересчитать и затереть чужие исторические результаты. Для нового физического сценария требуется отдельный идентификатор и паспорт. Расширенная объёмная проверка использует `exploratory/extended_volume/extend_prepare.py`, `run_extended.m` и `launch_extended.py`; параметры и команды фиксируются в её манифесте. Она не перестраивает сетку.

Все записи исходных архивов read-only. В основной инверсии нет импорта DiskModel, старых tissue_scenarios или регрессии импеданс→КТ-объём. Двуслойный сравнительный скрипт не является входом FEM.
