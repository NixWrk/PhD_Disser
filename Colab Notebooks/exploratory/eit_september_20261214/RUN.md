# Как повторить расчёт E03

Исходный проект CompartmentPipeline, версия `0ddc24197b83f00f7c6557edd228dc0d40a187c8`.
Для подготовки сетки использован PrepareSTLModel
`ce07e0f09a7f7937e69bb0f40e7e9af99f55f50d`, для обратной задачи
CompartmentReconstruction `b3287e666b2398e40874fcb39aaf6018bbca8573`.
Программа извлекает код двух модулей из Git. Изменения в их рабочих
каталогах на расчёт не влияют. Таблицы исходной работы сверяются отдельно.

## Какие данные нужны

В каталоге исследований на Z хранится сводка. Команды выполняются из
`Colab Notebooks/exploratory/eit_september_20261214` рабочего репозитория.
Нужны права на исходные материалы. В опубликованных таблицах нет ЭИТ-кадров,
поверхностей КТ и имён участников.

| Ключ локальной описи | Источник |
|---|---|
| `rec06.eit`, `rec08.eit` | Сеанс 28.09.2026, первая серия. Файлы с окончаниями `_06_001.eit`, `_08_001.eit`. Использовать полный файл с заголовком. |
| `torso.stl`, `blood.stl` | Поверхности того же участника с окончаниями `_SOFT_SOLID.stl` и `_BLOOD.stl`. |
| `lungs.stl`, `bones.stl` | `_LUNGS_SOLID.stl` и `_BONES_WITH_SCAPULA.stl`. |
| `belt06.csv` | В каталоге `reports/*-sep2026-electrode-calibration-rect` файл `down1cm-photo-stlheart-noskin/electrodes-final.csv`. |
| `belt08.csv` | Там же файл `down1cm-step5-lvfix-photo-stlheart-noskin/electrodes-final.csv`. |

В `inputs.local.json` восемь ключей из таблицы. Для каждого указаны
`source` (абсолютный путь), `local` (список имеющихся локальных файлов)
и `sha256` (64 шестнадцатеричные цифры доверенной версии). Опись хранится
только локально. В режиме `--offline` нужны локальные экземпляры всех
восьми входов или уже заполненный кеш. STL читаются по проверенным путям.
Для запуска с чтением недостающих файлов из архива убрать `--offline`.
Каждый этап повторно сверяет содержимое входов. При смене данных, кода,
размещения или начального приближения нужен новый каталог запуска.
Часть промежуточных MAT программа повторно использует при наличии.

## Запуск в Windows

Проверено в MATLAB R2025b, EIDORS 3.12, Netgen 5.3, Python 3.13.6,
NumPy 2.4.3, SciPy 1.17.1, PyMeshLab 2025.7.post1. В PATH нужны
`matlab`, `python` и `git`. Переменные среды `EIT_PIPELINE` и `EIT_EIDORS`
задают корни проекта ЭИТ и установки EIDORS. Переменная `EIT_PRIVATE`
указывает на локальный каталог с описью вне синхронизации.

```powershell
$w = Join-Path $env:EIT_PRIVATE ('run_' + [guid]::NewGuid().ToString('N'))
$m = Join-Path $env:EIT_PRIVATE 'inputs.local.json'
$out = Join-Path $w 'tables'
$env:EIT_ROUNDED_START = '0'
python -X utf8 -B reference/convert.py "$env:EIT_PIPELINE"
if ($LASTEXITCODE) { throw 'Reference check failed' }
python -X utf8 -B prepare.py --pipeline "$env:EIT_PIPELINE" --manifest $m --work $w --offline
if ($LASTEXITCODE) { throw 'Inputs not prepared' }
foreach ($step in 'mesh','frames','solo','check','solve','export','damping') {
    python -X utf8 -B replay.py $step --work $w
    if ($LASTEXITCODE) { throw $step }
}
python -X utf8 -B compare.py --work $w --out $out
if ($LASTEXITCODE) { throw 'Comparison failed' }
python -X utf8 -B timing.py --work $w --out $out
if ($LASTEXITCODE) { throw 'Timing check failed' }
Copy-Item -LiteralPath (Join-Path $w 'damping.csv') -Destination $out
```

Этап `mesh` строит сетку из STL. Этапы `frames` и `solo` различаются
порядком вызова GREIT. Первый размечает 06 и 08 последовательно, второй
заново размечает 08 при исходном состоянии генератора. Этап `check`
проверяет прямое решение и производные на трёх размещениях, включая
начальное. Этап `solve` подбирает проводимости. Локальная функция
`replay_gn.m` получается из авторской заменой повторной сборки матриц.
Этап `export` вызывает исходную функцию чувствительности во всех восьми
расчётных состояниях. Относительные расхождения в напряжениях и матрице
производных должны быть меньше 10⁻⁸. Этап `damping` проверяет один шаг
с другой производной. Результат хранится отдельно от воспроизведения.

Файлы `standalone*.csv` относятся к отдельному запуску 08 с записью 06
из первого запуска. Таблицы `comparison.csv`, `quality.csv`, `lungs.csv`
относятся к последовательной обработке. При сравнении важны номера кадров,
число пар, знак, величины в Ом·м и остатки в напряжениях. Нули в столбце
сходимости требуют отдельного разбора. Пустое поле Δρ для кости означает,
что изменения параметра не оценивали.

## Проверка сохранённых результатов

Следующие команды проверяют таблицы в репозитории и строят автономную
страницу с графиками из этих таблиц. Для проверки новых расчётов сопоставить
их с сохранёнными по ключам `record, step, compartment`, сохранив оба запуска.
Код визуализации читает каталог самого скрипта.

```powershell
python -X utf8 -B -m unittest -v test_replay
python -X utf8 -B reference/test_reference.py -v
python -X utf8 -B render.py (Join-Path $env:EIT_PRIVATE 'presentation')
```

В [описании расчёта](README.md) приведены диапазоны невязок и разбор
отказа сходимости. Хеши исходных таблиц приведены в [описи](reference/sources.csv).
