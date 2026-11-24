from datetime import datetime
from pathlib import Path
import csv
from ecg_pipeline import HERE,OUT,read

if (HERE/'numeric_audit.json').exists():
    print('Итоговый аудит зафиксирован; промежуточный STATUS не перезаписывается. См. HANDOFF.md.')
    raise SystemExit(0)

lines=['# Пересчёт по реальным ЭКГ-границам','',datetime.now().astimezone().isoformat(timespec='seconds'),'']
latest=OUT/'latest_run.json'
if latest.exists():
    run=Path(read(latest)['path']);a=read(run/'electrical.json')
    lines+=['Прогон: `'+run.name+'`. Электрические конечные значения и девять вариантов порогов/сглаживания пересчитаны. Исходная абсолютная база не переоценивалась.','']
    for s in a['subjects']:
        lines+=['- '+s['participant_code']+':']
        for c in s['scenarios']:
            r=c['interval'];a1='нет' if r['A1_ml'] is None else f"{r['A1_ml']:.6f}"
            lines += [f"  {c['scenario_id']}: Vначала={r['V_start_ml']:.6f}, Vконца={r['V_end_ml']:.6f} мл; A0={r['A0_ml']:.6f}, A1={a1} мл; k={r['k']}; статус {r['value_status']}."]
        proc=run/s['participant_code']/'process.json'
        if proc.exists():
            state=read(proc);n=len(list((proc.parent/'direct').glob('*.json')))
            lines+=[f"  Прямая проверка: {state['status']}; {n}/10 объёмных узлов сохранено."]
        for rr in sorted((run/s['participant_code']/'continuation').glob('*/reason.json')):
            extra=read(rr);folder=rr.parent;assembled=len(list((folder/'geometry').rglob('assembly.json')));direct=len(list((folder/'direct').glob('*.json')))
            lines += [f"  Дополнительные прямые узлы: {len(extra['factors'])}; матриц собрано {assembled}, электрических ответов {direct}; завершено {(folder/'completed.json').exists()}. Основание: {extra['reason']}."]
    lines+=['','Таблицы: `exploratory/runs/'+run.name+'/interval_results.csv`, `endpoint_results.csv`, `algorithm_sensitivity.csv` (36 строк: 9 настроек × 2 участника × 2 интервала). Снимок исходного авторского JSON и его хэш сохранены отдельно. Авторский `ecg_endpoint_inputs.json` не изменяется.','']
    if (run/'results.json').exists():
        lines+=['Все прямые задачи завершены. Новые FEM не запускаются.']
        for s in read(run/'results.json')['subjects']:
            ex=s['scenarios'][0]['extended']
            counts=', '.join(e['endpoint']+': '+str(len(e['crossings']))+' пересечений' for e in ex['endpoints'])
            lines += [s['participant_code']+': '+counts+'. Пары положительных объёмов нет.']
        lines+=['Осталось оформить итоговый аудит, таблицы и неизменяемый SHA. Ориентир 10–20 минут: только сборка и арифметическая проверка, без FEM.']
    else:lines+=['Выполняются только ранее запущенные прямые задачи с каноническим CEM-ядром.']
    if (HERE/'ecg_endpoint_inputs.json').exists():lines+=['Текущий статус авторского входа: '+read(HERE/'ecg_endpoint_inputs.json')['status']+'.']
    if (run/'qc_update_equivalence.json').exists():
        q=read(run/'qc_update_equivalence.json');lines += ['SHA окончательного входа: `'+q['final_author_input_sha256']+'`; неизменность численных входов: '+str(q['check_count'])+' проверок, расхождений '+str(q['failed_count'])+'.']
lines+=['','QRS–T — электрический интервал, не измеренный LVET. A1 использует его как явный заменитель Ts в гипотезе предсердий. Боковые записи последовательные; используются их собственные одноимённые ЭКГ-границы. Неположительные объёмы отвергаются. По одним конечным значениям объём внутри интервала не проверен. Старый frozen, Word и авторские метаданные не изменены.','']
(HERE/'STATUS.md').write_text('\n'.join(lines),encoding='utf-8')
print('STATUS.md обновлён')
