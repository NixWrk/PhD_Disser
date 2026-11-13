"""Lecture-4 relative and log misfits, independent two-parameter minimization."""
import sys,json,csv,html
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rfbr_pairs as source
from nonlinear_nik_60_140 import eq,tab
model=source.model
OUT=P/'minimize_nik_60_140';OUT.mkdir(exist_ok=True)

def main():
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:bases=[r for r in csv.DictReader(f) if r['id']=='BMSTU-N-140']
    starts=[(2,4),(5,12),(10,3),(10,50),(20,100),(7,200)]
    rows=[]
    for base in bases:
      h=float(base['h_mm'])/1000;z=np.array([float(base['Z60_ohm']),float(base['ZL_ohm'])])
      def forward(r):return np.array([model.evaluate(*r,h,*model.geometry_from_size(L/1000)).z for L in [60,140]])
      for kind in ['relative','log']:
        def objective(u):
            r=np.exp(u)
            zz=forward(r)
            e=zz/z-1 if kind=='relative' else np.log(zz/z)
            return float(e@e)
        for start in starts:
            ans=minimize(objective,np.log(start),method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-26,maxiter=3000))
            rho=np.exp(ans.x);pred=forward(rho);ref=np.array([float(base['rho_soft']),float(base['rho_lung'])])
            rows.append(dict(h_statistic=base['h_statistic'],h_mm=h*1000,objective=kind,start_rho1=start[0],start_rho2=start[1],rho1=rho[0],rho2=rho[1],reference_rho1=ref[0],reference_rho2=ref[1],difference_rho1=rho[0]-ref[0],difference_rho2=rho[1]-ref[1],Z60=pred[0],Z140=pred[1],residual60_ohm=pred[0]-z[0],residual140_ohm=pred[1]-z[1],J=ans.fun,success=bool(ans.success),iterations=ans.nit,evaluations=ans.nfev))
    assert all(r['success'] and max(abs(r['difference_rho1']),abs(r['difference_rho2']))<1e-6 for r in rows)
    with (OUT/'all_starts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(runs=len(rows),all_success=all(r['success'] for r in rows),max_abs_residual_ohm=max(max(abs(r['residual60_ohm']),abs(r['residual140_ohm'])) for r in rows),max_abs_rho_difference=max(max(abs(r['difference_rho1']),abs(r['difference_rho2'])) for r in rows),code_sha256=source.old.sha(__file__),inputs_sha256=source.old.sha(P/'rfbr_pairs/solutions.csv'))
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Ник 60/140 — минимизация невязки</title><style>body{font:17px/1.5 Arial;max-width:1100px;margin:30px auto;color:#182939;padding:20px}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}td,th{border:1px solid #ccc;padding:8px}th{background:#edf2f5}.equation{margin:20px 0}.equation img{max-width:100%}@page{size:A4 landscape;margin:15mm}@media print{body{margin:0;padding:0}tr{break-inside:avoid}thead{display:table-header-group}}</style><h1>Ник: пара 60/140 мм, минимизация невязки</h1><p>МГТУ / реокардиомонитор. Решается базовая обратная задача по двум неизвестным ρ при фиксированной h. Исходные импедансы: 101,102 и 50,103 Ом. h под сборкой 140 мм: среднее 55,7280701754 мм, медиана 56,5 мм. Геометрия: a=L/2, b=L/4, точечные электроды.</p><h2>Функционалы из лекций и их применение</h2><p>Лекция 4, печатная с. 28: относительная и логарифмическая невязки кажущихся удельных сопротивлений. Для каждой сборки ρкаж=K·Z, где K — один и тот же геометрический коэффициент в измерении и предсказании. Поэтому отношение кажущихся ρ равно отношению Z, а разность их логарифмов — логарифму отношения Z. Это позволяет минимизировать функционалы непосредственно по импедансам без изменения задачи.</p>''']
    for tex in [r'J_{rel}=\sum_{i\in\{60,140\}}\left(1-\frac{\rho_{a,i}^{pred}}{\rho_{a,i}^{meas}}\right)^2=\sum_i\left(1-\frac{Z_i^{pred}}{Z_i^{meas}}\right)^2',r'J_{log}=\sum_i\left(\ln\rho_{a,i}^{meas}-\ln\rho_{a,i}^{pred}\right)^2=\sum_i\left(\ln\frac{Z_i^{meas}}{Z_i^{pred}}\right)^2',r'\min_{u_1,u_2}J,\qquad\rho_j=\rho_*\exp(u_j),\quad\rho_*=1\;\mathrm{\Omega\,m}']:parts.append(eq(tex))
    parts.append('<p>Оба J безразмерны; Z в Ом, ρ в Ом·м; u — безразмерные логарифмы ρ/ρ*. Положительность обеспечивается экспонентой, ограничения 0,1–100 не вводились. Алгоритм Нелдера–Мида указан среди методов в лекциях; оптимизация в логарифмах и параметры остановки — наша реализация. На каждом шаге прямая функция вычисляется каноническим адаптивным решателем. Деление двух уравнений для исключения ρ₁ и поиск корня по k здесь не используются.</p><p>Для каждой h и каждого функционала проверены шесть начальных пар ρ₁/ρ₂: 2/4, 5/12, 10/3, 10/50, 20/100 и 7/200 Ом·м. Начальные значения не взяты из точного решения. Допуски: xatol=10⁻¹², fatol=10⁻²⁶, максимум 3000 итераций. Для сравнения использованы ранее найденные корни исходной системы.</p><h2>Результаты из начальной пары 5/12 Ом·м</h2>')
    selected=[r for r in rows if r['start_rho1']==5]
    def n(x):return f'{x:.12g}'.replace('.',',')
    parts.append(tab(['h','Функционал','ρ₁, Ом·м','ρ₂, Ом·м','ρ₁ через k','ρ₂ через k','J'],[['Среднее' if r['h_statistic']=='mean' else 'Медиана',r['objective'],n(r['rho1']),n(r['rho2']),n(r['reference_rho1']),n(r['reference_rho2']),n(r['J'])] for r in selected]))
    parts.append(tab(['h','Функционал','Z₆₀ расчёт, Ом','Z₁₄₀ расчёт, Ом','Z₆₀−101,102, Ом','Z₁₄₀−50,103, Ом'],[[r['h_statistic'],r['objective'],n(r['Z60']),n(r['Z140']),n(r['residual60_ohm']),n(r['residual140_ohm'])] for r in selected]))
    parts.append('<h2>Проверка всех начальных приближений</h2><p>Все 24 запуска завершились успешно и пришли к той же паре ρ с максимальным абсолютным расхождением '+n(summary['max_abs_rho_difference'])+' Ом·м. Максимальная остаточная ошибка отдельного импеданса среди всех запусков: '+n(summary['max_abs_residual_ohm'])+' Ом. Значения J близки к нулю в пределах численной точности; строгое равенство нулю по числу с плавающей точкой не требуется.</p>')
    parts.append(tab(['h','J','Начальные ρ₁/ρ₂','ρ₁','ρ₂','Невязка J','max |δZ|, Ом','Итерации'],[[r['h_statistic'],r['objective'],str(r['start_rho1'])+'/'+str(r['start_rho2']),n(r['rho1']),n(r['rho2']),n(r['J']),n(max(abs(r['residual60_ohm']),abs(r['residual140_ohm']))),r['iterations']] for r in rows]))
    parts.append('<h2>Вывод</h2><p>Для этой пары минимизация обоих функционалов лекций воспроизводит решение через исключение ρ₁ и поиск k. Высокое базовое ρ лёгких около 42,73 и 46,03 Ом·м не вызвано выбранным способом решения системы: оно сохраняется при независимой минимизации по двум ρ. Это вывод о данной функции, измерениях и фиксированных h. Он не подтверждает применимость плоской модели к анатомии и не устанавливает истинное тканевое ρ.</p><p>В этом сравнении пересчитаны базовые ρ; фазовые нелинейные результаты предыдущего отчёта не заменены оптимизацией. Формула прямой модели — РФФИ (47), печатная с. 129; функционалы — лекции, с. 28, численные методы обсуждаются на с. 32. Все таблицы и формулы встроены в HTML. Полный численный результат также сохранён в all_starts.csv.</p></html>')
    (OUT/'Ник_60_140_минимизация_и_сравнение.html').write_text(''.join(parts),encoding='utf-8')
    print(json.dumps(summary,indent=2));print(json.dumps(selected,ensure_ascii=False,indent=2))

if __name__=='__main__':
    with threadpool_limits(1):main()
