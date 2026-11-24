"""Состояние расчётов по фактическим файлам и процессам; исходные данные не меняются."""
from datetime import datetime
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent;OUT=HERE/'exploratory'
lines=['# Две боковые сборки и ТТРКГ: состояние расчёта','',datetime.now().astimezone().isoformat(timespec='seconds'),'',
 'Выбор пары завершён по всем 3 парам У1 и 10 парам У2. Выбраны 140/60 мм: У1 — 001/006, У2 — 003/010. Матрицы имеют ранг 2; нормированная обусловленность на прежней базе 3,144011 и 1,924079. Полная таблица: pair_selection_prior.csv.',
 '', 'Новая база определяется только по двум выбранным абсолютным боковым измерениям. Свободные сопротивления: мягкотканный фон и единое лёгкое; технические пределы 0,1–100 Ом·м. Сердце: 1,35 Ом·м. Нулевой динамический сердечный вклад в боковые измерения — основная гипотеза; ненулевой вклад — отдельная диагностика. КТ-фазовые цели не используются.','']
for sub,code in [('nik','У1'),('georg','У2')]:
    path=OUT/f'process_{sub}.json'
    state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    done=OUT/'fem'/f'{sub}_two_lateral_H1.35.json'
    partial=done.with_suffix('.json.partial')
    evaluations=done.with_suffix('.json.evaluations')
    if done.exists():
        d=json.loads(done.read_text(encoding='utf-8'));f=d['fit']
        lines.append(f"- {code}: новая базовая и пульсовая задачи завершены; ρф={f['rho_ohm_m'][0]:.8g}, ρл={f['rho_ohm_m'][1]:.8g} Ом·м; RMSE двух абсолютных уровней={f['rmse_lateral_ohm']:.8g} Ом. Есть отклики ±5% объёма, контроль свойств на фазах 0,10/0,40 и диагностические отклики всех размеров при новой базе.")
    elif partial.exists():
        d=json.loads(partial.read_text(encoding='utf-8'));f=d['fit']
        lines.append(f"- {code}: базовая задача сохранена (ρф={f['rho_ohm_m'][0]:.8g}, ρл={f['rho_ohm_m'][1]:.8g} Ом·м, RMSE={f['rmse_lateral_ohm']:.8g} Ом); стадия {d['stage']}; PID {state.get('pid','—')}.")
    elif evaluations.exists():
        d=json.loads(evaluations.read_text(encoding='utf-8'));h=d['history'];h=h if isinstance(h,list) else [h]
        lines.append(f"- {code}: выполняется новая абсолютная обратная задача; PID {state.get('pid','—')}; сохранено {len(h)} вычислений, последняя RMSE={h[-1]['rmse_ohm']:.8g} Ом. Это промежуточное значение, не принятая оценка.")
    else:lines.append(f"- {code}: процесс {state.get('status','подготовлен')}, PID {state.get('pid','—')}; первое прямое решение ещё не сохранено.")
    direct=list((OUT/'direct_nodes'/sub).glob('sphere*.json')) if (OUT/'direct_nodes'/sub).exists() else []
    lines.append(f"  Расширенные прямые узлы: {len(direct)} из 4 сохранено.")
    narrow=OUT/'fem'/f'{sub}_two_lateral_narrow_H1.35.json'
    if narrow.exists():
        q=json.loads(narrow.read_text(encoding='utf-8'))['fit']
        lines.append(f"  Две записи при прежних диапазонах: нелинейная задача завершена; ρф={q['rho_ohm_m'][0]:.8g}, ρл={q['rho_ohm_m'][1]:.8g} Ом·м, RMSE={q['rmse_lateral_ohm']:.8g} Ом.")
    profile=OUT/f'bound_profile_{sub}.json'
    if profile.exists():
        q=json.loads(profile.read_text(encoding='utf-8'));v=q['profile'];v=v if isinstance(v,list) else [v]
        lines.append('  Профиль при повторном определении ρ фона: '+', '.join(f"ρл={z['rho_lung_ohm_m']:.4g}: RMSE={z['rmse_ohm']:.7g} Ом" for z in v)+'.')
draft=HERE/'numeric_audit_draft.json'
if draft.exists():
    q=json.loads(draft.read_text(encoding='utf-8'));lines+=['','Предварительная арифметика новых двух записей (не итоговые УО):']
    for s in q['subjects']:
        v=s['interval'];e=s['extended']
        lines.append(f"- {s['participant_code']}: Vначала={v['V_start_ml']:.7g}, Vконца={v['V_end_ml']:.7g} мл; линейные УО₀/УОk={v['A0_ml']:.7g}/{v['A1_ml']:.7g} мл. Прямые пересечения: "+', '.join(f"фаза {p['phase_rr']}: {len(p['crossings'])}" for p in e['endpoints'])+'.')
        if v['V_end_ml']<=0 or v['V_start_ml']<=0:lines.append('  Отрицательный объём физически неприемлем: числа сохраняются только как отвергнутый алгебраический результат.')
    lines+=['Нормированная обусловленность используется только для выбора направлений чувствительности; масштаб слабого лёгочного столбца и экспериментальную погрешность она не характеризует. Исходная обусловленность и все коэффициенты нормировки сохраняются отдельно.']
lines+=['','Остаётся: завершить прямые проверки при новой базе, проверить все пары на новых чувствительностях, выпустить фазовые таблицы, УО₀/УОk, диагностику сердечного вклада, параметры и итоговые ограничения.',
 'Последовательные записи не считаются физически синхронными. Применено допущение повторяемости базовых свойств и относительной пульсовой динамики. Исторические статусы QC не повышены.',
 '', 'Ориентир от начала подготовки: 45–75 минут. Прежние прямые решения занимали 9–25 с на схему подключения; для новой абсолютной задачи число итераций заранее неизвестно.']
lines+=['','Контракт интеграции зафиксирован: numeric_audit.json, schema = numeric_audit_two_lateral_fem_v1. Структура — numeric_audit.schema.json; SHA-256 fc09e6ec749edf97d331cf193702972668f5f8dee8b352af97aced1a810c883c. Итоговый файл данных создаётся после проверки; до handoff numeric_audit_draft.json не фиксировать.',
 'Дополнительные верхние разделы контракта: narrow_comparison, all_pairs, ct_partial_intervals. Частичные интервалы уже доступны в ct_partial_intervals.csv; A1 для них не применяется.']
if len(sys.argv)>1:lines+=['','Текущее уточнение: '+' '.join(sys.argv[1:])]
(HERE/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(x for x in lines if x.startswith('- ')))
