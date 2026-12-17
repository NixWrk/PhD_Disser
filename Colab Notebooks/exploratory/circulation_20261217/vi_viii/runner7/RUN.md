# Протокол очереди VII

17.12.2026 · СКТ3, КР5.1 · Рабочий каталог `vi_viii`. Python 3.13, NumPy, SciPy. Все пути с индивидуальными данными, запросы и ответы остаются в закрытом каталоге ведущего под `private/`. Тесты адаптера используют только `runner7/private/`. Самостоятельного запуска MATLAB из Python нет.

## Один пакет

Ведущий выбирает уже принятый пакет VI и проверяет его допуск, контрольные суммы и статус. `r6` представляет собой `packet["request"]` из [queue6.prepare_one](../queue6.py), `a6` содержит полный ответ VI с матрицами. Для `group` использовать группу из паспорта именно этого пакета, включая вторую сетку L2 У2. `folder` указывает на новый закрытый каталог.

```python
from runner7.adapter7 import make7, decode7, compare6, DRIVER
from motion7.api7 import prepare7
from size.protocol6 import encode, read, sha, digest, check
from runner7.contrast7 import contrast7, curvature7

g = prepare7(r6["anchor"], r6["level"], group, r6["points"], "z6")
r7 = make7(r6, g)
request = folder / "request.json"
with request.open("xb") as stream:
    stream.write(encode(r7))
check(sha(request) == digest(r7) and sha(DRIVER) == r7["driver"], "input7")
```

Только в общей очереди MATLAB после положительного контроля VI вызвать `addpath` для каталога `DRIVER.parent` (это `vi_viii/runner7`), затем `driver7(requestFile)` с абсолютным путём к `request.json`. [driver7.m](driver7.m) создаёт рядом `response.json.pending` и после записи переименовывает его в `response.json`. Уже существующий файл любого из этих имён блокирует запуск.

```python
response = folder / "response.json"
stamp = sha(response)
a7 = read(response)
rows = decode7(r7, a7)
common = compare6(r6, a6, r7, a7)
check(sha(request) == digest(r7) and sha(response) == stamp, "readback7")
if r7["block"] == "z6":
    channels, gaps = contrast7(rows)
else:
    curvature = curvature7(rows)
```

Любой отказ прерывает приёмку всего пакета. Сохранять причину и исходную версию. При отсутствии файла геометрии `prepare7` возбуждает исключение. Пустая геометрия в `make7` также вызывает отказ. Подстановки нулевого сигнала нет.

## Ключи запроса и ответа

[Адаптер](adapter7.py) сохраняет поля принятого запроса VI и заменяет переменную часть. Все контрольные суммы ниже относятся к SHA-256. В идентификаторе запроса использованы байты `size.protocol6.encode` без поля `id`, в `input_sha` те же байты с полем `id`. В обоих случаях должны сохраниться UTF-8 и завершающий LF.

| Часть `r7` | Все поля |
|---|---|
| Общие с VI | `anchor subject level policy points column device frequency status record_id nodes leads ports rho geometry root confirmed kernel` |
| Серия и происхождение | `study="VII" parent_id input6_sha batch_id group set_id role block driver6 adapter6 driver adapter plan_sha id` |
| Файлы | `files` с полями `mesh parts pads region step0 ... step(N−1)`, каждый содержит `path sha` |
| Состояния | `steps` из N словарей `key dh_ml z_mm actual_ml volume_ml x_mm y_mm rx_rad ry_rad rz_rad log_strain shared6` |

`geometry` сохраняет ключ исходной опоры VI. `parent_id` равен `r6["id"]`, `input6_sha` равен `digest(r6)`. `driver` и `adapter` задают версии VII, `driver6` и `adapter6` версии VI. `actual_ml` означает достигнутое изменение относительно первой пробы. `volume_ml` означает полный наружный объём в данной пробе. `shared6` отличает состояния, для которых проверяется совпадение с VI.

```python
a7 = dict(id=r7["id"], input_sha=digest(r7), rows=[
    dict(key=s["key"], volume_ml=v, T=t, qc=dict(
        system_relative_residual=residual, reciprocity_ohm=reciprocity,
        right_hand_sides=2*len(r7["leads"]), factorizations=1))
    for s, v, t, residual, reciprocity in results
])
```

Здесь `results` обозначает полный результат прямого решения в порядке состояний. `T` содержит квадратную матрицу в Ом размером 2m × 2m для m отведений в исходном порядке полюсов. При одном состоянии `rows` остаётся списком. Другая реализация решателя требует собственной проверки, в частности числа факторизаций.

`decode7` возвращает N × m плоских строк по состояниям и каналам. Поля каждой строки включают все поля одного состояния, `batch_id set_id role anchor level group policy points block status request_id lead z_ohm dz_mohm`. `compare6` возвращает по общим состояниям `key dh_ml max_error_ohm`.

## Критерии приёмки

1. Исходный запрос VI должен быть подтверждён, иметь верный идентификатор, опору, прибор «Скорпион» 100 кГц, фиксированные ρ, сетку, сеанс, отведения и полярность. Права на запуск устанавливает ведущий. Проверить допуск отдельно от совпадения контрольной суммы.
2. Для каждой пробы нужны 2 правила замещения и 5 областей, `counts` типа `uint16` размера Nₑ × 2 × 5. Сумма равна 1 024 или 4 096 в каждой ячейке для каждого правила. Доли сердца по двум правилам совпадают. Доля кости постоянна. Для общих проб доли совпадают с исходными VI. Первая проба нулевая. Расхождение при повторном суммировании одних и тех же долей должно быть меньше 10⁻⁷ мл.
3. [Критерии VI](../size/kernel.py) сохраняются. Все элементы T конечны, диагональ положительна, относительная невязка меньше 10⁻⁷ и нарушение взаимности меньше 10⁻⁷ Ом. Для данного прямого способа нужна одна факторизация и 2m правых частей на состояние. Для канала j при счёте с нуля берётся T[2j+1, 2j]. Изменение в мОм равно 1 000 × (Z − Z₀) при Z в Ом.
4. После `decode7` обязательна сверка с принятым ответом VI через `compare6`. Для повторного решения на тождественных входах здесь задан технический порог максимального расхождения по всей матрице T строго меньше 10⁻⁷ Ом. У `z6` общие состояния при z = 0 имеют ΔH = 0, −6 и +6 мл, у остальных блоков общая проба одна. Критерий повторения вычислений не оценивает погрешность экспериментальных измерений.

## Повторение без запуска решателя

Из каталога `vi_viii` в PowerShell. Версии при проверке 17.12.2026 — Python 3.13.6, NumPy 2.4.3 и SciPy 1.17.1. [Контрольные суммы](SHA256SUMS) относятся к точным байтам рабочей версии, включая переводы строк. Тест при несовпадении версии завершается отказом.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
$env:BLIS_NUM_THREADS="1"
python -B -X utf8 -c "from runner7.adapter7 import make7, decode7"
python -B -X utf8 -m runner7.plan7
python -B -X utf8 -m runner7.demo7
python -B -X utf8 -m unittest -v runner7.test_runner7
ruff check --no-cache runner7
```

[План](plan7.py) проверяет версии исходных таблиц по SHA-256 после приведения переводов строк к LF. Для подробной выборки использовать `from runner7.plan7 import plan7` и `plan7()`. В нём `geometry6="checked"` относится только к VI. Условие `status="hold"` сопровождается причиной. Список не создаёт разрешений и не изменяет очередь.

Из [исходного драйвера](../size/size6.m) дословно перенесены расчёт градиентов, сборка площадок, постоянной матрицы и её поправки, а также вызов общего решателя. [Тесты](test_runner7.py) сравнивают эти участки с исходником. Для блока переменной длины изменены чтение запроса, идентификация состояний, проверка полного объёма и выдача ответа. Все 16 тестов прошли, включая подмену канала при сохранении прежних площадок, отсутствие геометрии, несовпадение долей, смену знаков, ошибки передачи матриц, границы допусков и воспроизведение таблиц. Статический анализ `mlint -id driver7.m` и Ruff не дали замечаний. MATLAB и решение поля в этих проверках не использовались.

Для проверки на принятых входах VI без записи запроса укажите в `src` каталог конкретного задания VI, проверенный ведущим. Следующий фрагмент повторяет чтение сохранённого ответа и сверку геометрии. Он не меняет ни исходные файлы, ни очередь.

```python
import json
from size import kernel
from size.protocol6 import read, digest, sha, check, encode
from motion7.api7 import prepare7
from runner7.plan7 import identify6
from runner7.adapter7 import make7

receipt = read(src / "accepted.json")
r6 = read(src / "request.json")
check(sha(src / "request.json") == digest(r6) == receipt["input"], "request6")
check(sha(src / "response.json") == receipt["response"], "response6")
check(kernel.decode(r6, read(src / "response.json")) == receipt["rows"], "decode6")
b = identify6(r6)
g = prepare7(r6["anchor"], r6["level"], b["group"], r6["points"], "z6")
r7 = make7(r6, g)
check(json.loads(encode(r7)) == r7, "readback7")
print(b["batch_id"], len(r7["steps"]), sum(s["shared6"] for s in r7["steps"]))
```

Для `U1_M_T4_R100_R1_L2_nearest_Q4096` и `U1_M_A_T4_R200_R2_L2_soft_Q4096` получено по 15 состояний и по 3 совпадения с VI. В [анализе](contrast7.py) функция `contrast7` требует целиком прямоугольную таблицу 3 × 5 по каждому каналу одного запроса. Для `spread7` объединяют её поканальные выходы по четырём сочетаниям уровня и числа точек одного набора, одной опоры и одного правила замещения. Дополнительные пассивные площадки и альтернативная группа L2 в это сравнение не входят.

У блоков `xy`, `rot` и `deform` соответственно 9, 13 и 5 состояний. В каждом случае `curvature7` вычисляет два двусторонних наклона и отклонения от прямой с наклоном по меньшему шагу. Шаги для смещения составляют 0,5 и 1 мм, для поворота 0,01 и 0,02 рад, для логарифмической деформации 0,01 и 0,02. Единица производной определяется полем `axis`. Непосредственное ранжирование разноразмерных производных не предусмотрено.
