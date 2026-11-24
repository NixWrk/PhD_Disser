"""Write current factual status; does not control or interrupt calculations."""
from datetime import datetime
from prepare_fem import HERE,OUT,read
import pandas as pd
def main():
    jobs=read(OUT/'jobs.json')['jobs'];process=read(OUT/'process.json')
    table=pd.read_csv(HERE/'main_results.csv') if (HERE/'main_results.csv').exists() else None
    lines=['# Текущий статус FEM-ветки', '',datetime.now().astimezone().isoformat(timespec='seconds'),'',
      'Работа продолжается. Предыдущий mixed-пакет, утверждённый отчёт и план не меняются.','',
      '## Фактически использованные источники','',
      'Собственные `fem_smart_20261026/{nik,georg}`: `electrical/forward.local.json` и `material_range/scan/results/forward.local.json` проверены на актуальных записях. Из `heart_pilot/assemble_sphere_v095/v100/v105_q4096` переиспользованы материальные блоки и собственные `cem/cem_contacts.mat`. Их SHA проверены заново. Новая инверсия использует FEM J бокового канала; DiskModel не входит в неё. Геометрия и сетки не перестраиваются.','',
      'Сохранённый скан исходного сердца: лучший из 15 узлов даёт RMSE 9,6184 Ом у Ника и 26,1942 Ом у Георгия; это исходная диагностика, не оценка УО. Старые инверсии иных сессий/геометрий не переносились.','',
      '## Готово численно','']
    for sub,title in [('nik','Ник'),('georg','Георгий')]:
        complete=[]
        for job in [j for j in jobs if j['subject']==sub]:
            p=OUT/'fem'/(job['id']+'.json')
            if p.exists():
                d=read(p);rho=d['fit']['rho_ohm_m'];complete.append(job['id'])
                lines.append(f"- {title}, ρH={rho[3]:.6g}: ρsoft={rho[0]:.6g}, ρlung={rho[1]:.6g} Ом·м; RMSE бокового={d['fit']['rmse_lateral_ohm']:.6g} Ом. Подбор, прямые точки 0,95/1/1,05 V₀ и проверки пульсовых свойств завершены.")
                if table is not None:
                    selected=table[(table.job_id==job['id'])&(table.window=='main')&(table.PR_s==.16)&(table.record_id.str.endswith('001')|table.record_id.str.endswith('003'))]
                    for _,r in selected.iterrows():lines.append(f"  Основная запись {r.record_id}: A0={r.A0_ml:.5g}, A1={r.A1_ml:.5g} мл; {r.status}. Условный результат, не подтверждённый УО.")
        if not complete:lines.append(f'- {title}: завершённых новых FEM-сценариев пока нет; сохранённый прямой скан проверен.')
    lines+=['','## Процесс и паспорта','',
      f"MATLAB: `{process['status']}`, PID из паспорта запуска {process.get('pid','—')}; журнал `exploratory/matlab.log`. После первой оптимизации исправлена ошибка SVD разреженного Jacobian при сохранении; первая попытка остаётся в журнале, физическое ядро не менялось.",
      '', 'Геометрический паспорт готов: `geometry_passport/parameters.csv/json`, `geometry_passport.json`, `case_map.csv/json`, `contacts.csv/json`, `GEOMETRY.md`, `verification.json`. Проверены 8 записей, 160 контактов, 84 источника. Это проверка происхождения/геометрии, не валидация FEM.',
      'Паспорт фактически найденных ρ, Δρ и временных сценариев строится `build_parameters.py`; окончательная версия будет после всех сценариев.','',
      '## Осталось','',
      'Завершить оставшиеся FEM-сценарии. Для Ника готовится расширенная проверка объёмов 0,6/0,8/1,2/1,4 V₀ на той же сетке: восстановленная траектория вышла за ±5%. Сохранить прямые ошибки и отказ там, где объём неприемлем. Затем закончить отдельное сравнение двуслойной модели, чувствительность и паспорта, КТ-сопоставление, графики и итоговую проверку.','',
      'Таблицы `main_results.csv`, `baseline_and_sensitivities.csv`, `phase_trajectories.csv` уже формируются по завершённым сценариям; до финальной проверки они предварительные. КТ открывается только после сохранения и хэширования электрического результата.','',
      'Ориентир оставшегося времени: **30–60 минут**. Первый завершённый сценарий после восстановления точки оптимума занял 179 с; следующие требуют нового подбора, Георгий — 5 монтажей вместо 3. Дополнительно нужна сборка нескольких новых объёмных состояний без сетки. Оценка зависит от стоимости расширенной проверки. Неразрешимого блокера нет. Непроверенная временная разметка, несогласие абсолютной базы и непройденная глобальная сеточная сходимость сохраняются как ограничения, а не скрываются.']
    (HERE/'STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()
