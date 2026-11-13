"""Independent minimization for both Nik Scorpion 60/140 pairs."""
import sys,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rfbr_pairs as source
from nonlinear_nik_60_140 import eq,tab
OUT=P/'minimize_scorpion_nik';OUT.mkdir(exist_ok=True)
def main():
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:
        bases=[r for r in csv.DictReader(f) if r['series']=='scorpion' and r['subject']=='nik' and r['size_mm']=='140']
    rows=[]
    for b in bases:
        z=np.array([float(b['Z60_ohm']),float(b['ZL_ohm'])]);h=float(b['h_mm'])/1000
        def forward(r):return np.array([source.model.evaluate(*r,h,*source.model.geometry_from_size(L/1000)).z for L in [60,140]])
        for kind in ['relative','log']:
            def objective(u):
                ratio=forward(np.exp(u))/z;e=ratio-1 if kind=='relative' else np.log(ratio)
                return float(e@e)
            for start in [(2,4),(5,12),(10,3),(10,50),(20,100),(7,200)]:
                fit=minimize(objective,np.log(start),method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-26,maxiter=3000))
                r=np.exp(fit.x);pred=forward(r)
                rows.append(dict(id=b['id'],anchor_id=b['anchor_id'],h_statistic=b['h_statistic'],h_mm=h*1000,Z60_observed=z[0],Z140_observed=z[1],objective=kind,start_rho1=start[0],start_rho2=start[1],rho1=r[0],rho2=r[1],reference_rho1=float(b['rho_soft']),reference_rho2=float(b['rho_lung']),difference_rho1=r[0]-float(b['rho_soft']),difference_rho2=r[1]-float(b['rho_lung']),Z60_calculated=pred[0],Z140_calculated=pred[1],residual60=pred[0]-z[0],residual140=pred[1]-z[1],J=fit.fun,success=bool(fit.success),iterations=fit.nit))
    assert len(rows)==48 and all(r['success'] for r in rows)
    summary=dict(runs=len(rows),max_abs_residual_ohm=max(max(abs(r['residual60']),abs(r['residual140'])) for r in rows),max_abs_rho_difference=max(max(abs(r['difference_rho1']),abs(r['difference_rho2'])) for r in rows),source_sha256=source.old.sha(P/'rfbr_pairs/solutions.csv'),code_sha256=source.old.sha(__file__))
    assert summary['max_abs_rho_difference']<1e-6
    with (OUT/'all_starts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    n=lambda v:f'{v:.11g}'.replace('.',',')
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Ник Scorpion 60/140 — минимизация</title><style>body{font:17px/1.5 Arial;max-width:1150px;margin:auto;padding:25px}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}td,th{border:1px solid #ccc;padding:7px}th{background:#eef3f7}.equation img{max-width:100%}.equation{margin:22px 0}@page{size:A4 landscape;margin:15mm}tr{break-inside:avoid}</style><h1>Ник, Scorpion: две пары 60/140 мм</h1><p>Опора 60 мм — SCV2-N-006: Z=98,798085 Ом. Записи 140 мм: SCV2-N-001, Z=45,35295 Ом; SCV2-N-003, Z=47,04997 Ом. Это два самостоятельных парных решения. Для обеих пар h под большей сборкой: среднее 41,97368421 мм; медиана 41 мм. Общий КТ-профиль для двух записей 140 мм — сохранённое допущение.</p><h2>Метод</h2><p>Прямая функция РФФИ (47), точечные электроды, a=L/2, b=L/4. Функционалы относительной и логарифмической невязки из лекции 4 (с. 28) минимизируются по двум неизвестным ρ. Геометрический множитель перехода от Z к кажущемуся ρ сокращается в отношениях для каждой сборки.</p>''']
    parts.extend([eq(r'J_{rel}=\sum_{i\in\{60,140\}}(1-Z_i^{pred}/Z_i^{meas})^2'),eq(r'J_{log}=\sum_{i\in\{60,140\}}(\ln(Z_i^{meas}/Z_i^{pred}))^2'),eq(r'\rho_j=\rho_*e^{u_j},\quad\rho_*=1\;\mathrm{\Omega\,m},\qquad\min_{u_1,u_2}J')])
    parts.append('<p>Z — Ом; ρ — Ом·м; J и u безразмерны. Метод Нелдера–Мида, без ограничения ρ диапазоном 0,1–100. Начальные пары: 2/4, 5/12, 10/3, 10/50, 20/100, 7/200 Ом·м. Допуски xatol=10⁻¹², fatol=10⁻²⁶; максимум 3000 итераций. Всего 48 запусков. Исключение ρ₁ делением уравнений не используется; прежнее решение через k служит только для сравнения.</p><h2>Результаты из начальных 5/12 Ом·м</h2>')
    selected=[r for r in rows if r['start_rho1']==5]
    parts.append(tab(['140 мм','h','Функционал','ρ₁, Ом·м','ρ₂, Ом·м','J','Остаток Z₆₀, Ом','Остаток Z₁₄₀, Ом'],[[r['id'],'Среднее' if r['h_statistic']=='mean' else 'Медиана',r['objective'],n(r['rho1']),n(r['rho2']),n(r['J']),n(r['residual60']),n(r['residual140'])] for r in selected]))
    parts.append('<p>Все 48 запусков сошлись. Наибольшее абсолютное расхождение с решением через k: '+n(summary['max_abs_rho_difference'])+' Ом·м. Наибольший абсолютный остаток отдельного импеданса: '+n(summary['max_abs_residual_ohm'])+' Ом. Следовательно, для этих пар минимизация воспроизводит прежние положительные базовые решения с практически нулевой невязкой.</p><p>Расчёт относится к базовым ρ. Низкое согласие пульсов с ЭКГ у части записей 60 мм остаётся ограничением пульсовых Δρ и не проверяется этим сравнением. Совпадение способов решения не валидирует принятые h, плоскую геометрию или сопоставимость последовательных записей.</p><h2>Все начальные приближения</h2>')
    parts.append(tab(['Запись','h','J','Начальные ρ','ρ₁','ρ₂','J минимум','max |δZ|, Ом'],[[r['id'],r['h_statistic'],r['objective'],str(r['start_rho1'])+'/'+str(r['start_rho2']),n(r['rho1']),n(r['rho2']),n(r['J']),n(max(abs(r['residual60']),abs(r['residual140'])))] for r in rows]))
    parts.append('<p>Численные входы сохранены из rfbr_pairs/solutions.csv; расчёт воспроизводится скриптом minimize_scorpion_nik.py, полный результат — all_starts.csv. HTML самодостаточен: формулы встроены.</p></html>')
    (OUT/'Ник_Scorpion_60_140_минимизация.html').write_text(''.join(parts),encoding='utf-8')
    print(json.dumps(summary,indent=2));print(json.dumps(selected,ensure_ascii=False,indent=2))
if __name__=='__main__':
    with threadpool_limits(1):main()
