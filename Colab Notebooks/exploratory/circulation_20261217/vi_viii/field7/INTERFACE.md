# СКТ3.5 · Обмен с real7, общей очередью и check7r

Рабочий каталог для команд — `vi_viii`. Сочетания описи VI и индекса real7
зафиксированы в таблице. Для строгой проверки исходной области VI в той
же папке выбирают `index.json` вместо `expanded.json`.

| Опись в `weekend/private/` | Индекс в `real7/private/` | Назначение |
|---|---|---|
| `parents.json` | `real/expanded.json` | Только реальные фазы |
| `preview.json` | `preview/expanded.json` | Пробная подготовка обоих блоков без допуска |
| `final.json` | `final/expanded.json` | Оба блока с прошедшими проверку исправлениями |

По умолчанию программа только готовит задания. Фильтры `--batch-id` (повторяемый)
и `--group real|approx` сужают выборку. Без второго фильтра готовятся все
группы соответствующей описи. Фильтр `approx` удобен для проверки подготовки.
Для решения этого блока нужны обе группы одного плана и принятый ответ real.
В стандартный вывод поступает одна строка JSON с полями `run`, `plan_sha`,
`groups` (число), `prepared`, `blocked`, `accepted`. Внешняя очередь читает
`field7/private/<run>/plan.json`. Элемент `groups` имеет поля `id`, `group`,
`batch_ids`, `states`, `excluded`, `requests` и `rejections`. Последние три
словаря по `batch_id` содержат число исключений, SHA-256 запроса и SHA-256
списка исключений. Пустому списку соответствует `digest([])`.
Одна выдача объединяет только одинаковые область,
опору R–R, сетку, матрицы тканей, площадки, полюса, отведения, сеанс и ρ.
Квадратуры и правила замещения сохраняются в отдельных запросах. Сначала
выдать real, затем approx. Для проверки одной выдачи из готового плана
выполнить `python -B -m field7.runner --resume <run> --group-id <id>`.
Повторная проверка не загружает MAT других выдач. После явного допуска
автора на серию общая очередь передаёт `--solve --approve <plan_sha>`
с одним и тем же SHA-256 плана каждой выдаче. Индекс preview только для подготовки.
Один процесс, один вычислительный поток. Наличие плана не означает допуск.

В `<run>/<batch_id>/<group>/` лежат файлы одного пакета.

* В `request.json` сохранены поля VI, включая `files`, `ports`, `leads`,
  `record_id`, а также `id`, `parent_id`, `domain`, `base_region_sha`,
  `base_cells`, `zero_sha`, `local_zero_sha`, `region_sha`, `steps`.
  Шаг содержит `key,zero,pct,index,variant,pair,actual_ml,volume_ml,target_ml`.
  Файл долей для шага i задаёт `files.step<i>` при нумерации с нуля.
* В `response.json` поля `id,input_sha,group_sha,shared,rows`. В порядке
  запроса идут строки `key,volume_ml,T,qc`. Матрица T дана в Ом. Для
  отведения i с отсчётом от нуля сопротивление равно T[2i+1, 2i].
  Поля qc равны полям группового ядра VII (`system_relative_residual,
  reciprocity_ohm,factorizations,right_hand_sides,shared,iterations,identity,operator`).
  Программа `batch7.m` хранится рядом с `plan.json`.
* В `accepted.json` поля `batch_id,group,source,parent_id,parent_request_sha,
  parent_accepted_sha,parent_response_sha,request_id,request_sha,response_sha,
  driver_sha,index_sha,mesh_sha,parts_sha,pads_sha,region_sha,zero_sha,domain,
  base_region_sha,base_cells,local_zero_sha,zero_shift_ohm,rows,max_common,
  residual,reciprocity,identity`. Все SHA-256 по байтам файлов. Поле `source`
  из описи родителей. Оба идентификатора соответствуют `id` запросов VI и VII
  и равны `size.protocol6.digest` объекта без `id`. В ответе `input_sha`
  равен `request_sha`, `group_sha` равен `driver_sha` группового batch7.m.
* Каждая строка `accepted.rows` содержит поля шага и `batch_id,subject,anchor,
  policy,level,points,set_id,role,group,lead,rr,phase,z_ohm,dz_mohm,parent_id,
  request_id`. Поле `phase` равно `pct`, `rr` целое. Повторы различают по
  `level,points` внутри `domain,set_id,anchor,policy,group,key,lead`.
  `volume_ml = actual_ml` есть интеграл объёма сердца по долям в мл.
  `target_ml` задаёт целевой объём.
* В `rejected.json` массив объектов `batch_id,group,stage,reason,key`.
  Исключённые ключи могут соседствовать с принятыми. При отказе всего
  пакета `key=null` и приёмки нет. Отсутствие ответа при подготовке или
  паузе не считается отказом. Сбои запуска и контроля ответа сохраняются
  отдельно в `<run>/_jobs/<id>/` с полями `stage=solver` либо `stage=field`.
  При этом исходная опись исключений остаётся неизменной.

В области `strict` начальная реальная фаза совпадает с нулём VI. В области
`expanded` запрос и ответ начинаются с дополнительного `VI_control`, где
добавленные ячейки сохраняют свойства исходной сетки. Этот контроль исключён
из `accepted.rows`. В каждой группе первая принятая фаза имеет `zero=true`
для каждого отведения. Варианты `*_0` имеют `zero=false`. Для каждого
отведения `dz_mohm = 1000 * (z_ohm - z_ohm локального нуля)`. Для перехода
вычитают значения соответствующих конечной и начальной форм.

Для `max_common` сравниваются все элементы T контрольного и исходного нулей VI.
Для `zero_shift_ohm` сравниваются локальный и контрольный нули. Критерий для
`max_common,reciprocity,identity` в Ом и относительной невязки `residual`
равен 0 ≤ x < 10⁻⁷. Та же граница в Ом действует для различий локальных нулей
real и approx и для `zero_shift_ohm` при 4096 точках. При 1024 точках сдвиг
нуля на дополненной области учитывают отдельно.
