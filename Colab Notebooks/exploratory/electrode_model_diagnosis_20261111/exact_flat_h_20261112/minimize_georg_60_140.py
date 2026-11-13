"""Georg: unconstrained positive two-rho minimization and boundary diagnosis."""
import sys,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rfbr_pairs as source
from nonlinear_nik_60_140 import eq,tab
OUT=P/'minimize_georg_60_140';OUT.mkdir(exist_ok=True)
def dump(name,rr):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def main():
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:bases=[r for r in csv.DictReader(f) if r['subject']=='georg' and r['size_mm']=='140']
    runs=[];limits=[];convergence=[]
    for b in bases:
        z=np.array([float(b['Z60_ohm']),float(b['ZL_ohm'])]);h=float(b['h_mm'])/1000
        fs=[source.kernel(L,h,4096) for L in [60,140]]
        fine=[source.kernel(L,h,65536) for L in [60,140]]
        def fv(k):return np.array([f(k) for f in fs])
        for kind in ['relative','log']:
            def objective(u):
                if not np.all(np.isfinite(u)) or abs(u[0])>600:return float('inf')
                k=np.tanh((u[1]-u[0])/2);pred=np.exp(u[0])*fv(k)
                e=pred/z-1 if kind=='relative' else np.log(pred/z)
                return float(e@e)
            for start in [(2,4),(5,12),(10,3),(10,50),(20,100),(7,200)]:
                fit=minimize(objective,np.log(start),method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-14,maxiter=3000))
                k=float(np.tanh((fit.x[1]-fit.x[0])/2))
                runs.append(dict(id=b['id'],h_statistic=b['h_statistic'],objective=kind,start_rho1=start[0],start_rho2=start[1],rho1=np.exp(fit.x[0]),log_rho2=float(fit.x[1]),rho2_numerical=float(np.exp(fit.x[1])) if fit.x[1]<700 else 'overflow',k=k,J=fit.fun,success=bool(fit.success)))
            def prof(k,functions=fs):
                F=np.array([f(k) for f in functions]);q=F/z
                rho1=np.sum(q)/np.sum(q*q) if kind=='relative' else np.exp(np.mean(np.log(z/F)))
                pred=rho1*F;e=pred/z-1 if kind=='relative' else np.log(pred/z)
                return rho1,pred,float(e@e)
            grid=np.linspace(-1,1,1001);jj=np.array([prof(k)[2] for k in grid])
            assert np.all(np.diff(jj)<0),'profile not decreasing'
            r1,pred,J=prof(1,fine)
            err=max(abs(pred-prof(1)[1]));assert err<1e-6
            run=[r for r in runs if r['id']==b['id'] and r['h_statistic']==b['h_statistic'] and r['objective']==kind]
            assert all(abs(r['J']-J)<1e-8 for r in run)
            limits.append(dict(id=b['id'],series=b['series'],anchor_id=b['anchor_id'],h_statistic=b['h_statistic'],h_mm=h*1000,objective=kind,rho_soft_limit=r1,rho_lung_limit='infinity',Z60_measured=z[0],Z140_measured=z[1],Z60_predicted=pred[0],Z140_predicted=pred[1],residual60=pred[0]-z[0],residual140=pred[1]-z[1],relative60_pct=100*(pred[0]/z[0]-1),relative140_pct=100*(pred[1]/z[1]-1),J_infimum=J,ratio_measured=z[1]/z[0],ratio_limit=fine[1](1)/fine[0](1),series_check_ohm=err))
            for ratio in [10,100,10000,1e8]:
                k=(ratio-1)/(ratio+1);a,p,j=prof(k,fine)
                convergence.append(dict(id=b['id'],h_statistic=b['h_statistic'],objective=kind,rho2_over_rho1=ratio,rho1=a,rho2=a*ratio,J=j,residual60=p[0]-z[0],residual140=p[1]-z[1]))
    dump('limits.csv',limits);dump('optimizer_runs.csv',runs);dump('boundary_convergence.csv',convergence)
    summary=dict(runs=len(runs),successful_termination=sum(r['success'] for r in runs),profiles=len(limits),all_profiles_decrease_to_k1=True,max_series_check_ohm=max(r['series_check_ohm'] for r in limits),source_sha256=source.old.sha(P/'rfbr_pairs/solutions.csv'),code_sha256=source.old.sha(__file__))
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    n=lambda x:f'{x:.6g}'.replace('.',',')
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Георгий 60/140 — минимизация</title><style>body{font:17px/1.5 Arial;max-width:1200px;margin:auto;padding:25px}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}td,th{border:1px solid #ccc;padding:7px}th{background:#eef3f7}.equation img{max-width:100%}.equation{margin:22px 0}@page{size:A4 landscape;margin:15mm}tr{break-inside:avoid}</style><h1>Георгий: минимизация невязки для пар 60/140 мм</h1><p><b>Конечного положительного решения с нулевой невязкой не получено. Минимизация уменьшает невязку при росте ρ лёгких без границы. Ниже приведены предельные значения при ρ₂→∞; это не измеренные или восстановленные конечные сопротивления лёгких.</b></p><h2>Входные данные</h2><p>МГТУ / реокардиомонитор: G-060 и G-140, Z₆₀=207,626 Ом, Z₁₄₀=115,915 Ом. Scorpion: опора G-010, Z₆₀=115,32508 Ом; четыре записи 140 мм рассматриваются отдельно. h под 140 мм: среднее 73,89473684 мм, медиана 72,5 мм. Общий профиль для повторов — прежнее допущение. Модель плоская, двухслойная, точечные электроды, a=L/2, b=L/4; h фиксирована. Оба ρ свободны и положительны.</p><h2>Функционалы и численная минимизация</h2><p>Лекция 4, с. 28: относительная и логарифмическая невязки. Геометрические коэффициенты перехода к кажущимся ρ сокращаются, поэтому использованы следующие эквивалентные записи по Z:</p>''']
    for t in [r'J_{rel}=\sum_i(1-Z_i^{pred}/Z_i^{meas})^2,\quad J_{log}=\sum_i[\ln(Z_i^{meas}/Z_i^{pred})]^2',r'\rho_j=\rho_*e^{u_j},\quad\rho_*=1\;\mathrm{\Omega\,m},\quad k=\tanh((u_2-u_1)/2)']:parts.append(eq(t))
    parts.append('<p>Метод Нелдера–Мида, шесть начальных пар ρ₁/ρ₂: 2/4, 5/12, 10/3, 10/50, 20/100, 7/200 Ом·м. Для каждой записи, обеих h и обоих функционалов — всего 120 запусков. Ограничения 0,1–100 не использовались. Прямая функция — РФФИ (47); сумма 4096 членов, предельные результаты уточнены на 65536. Допуски xatol=10⁻¹⁰, fatol=10⁻¹⁴, maxiter=3000.</p><h2>Почему нельзя назвать большое число ρ₂ решением</h2><p>При росте ρ₂ коэффициент k приближается к 1. Численный оптимизатор прекращает различать изменения функции и может сообщить успешное завершение, возвращая огромное конечное ρ₂. Это численное насыщение. Для проверки отдельно вычислен профиль минимума по k после аналитической минимизации по масштабу ρ₁.</p>')
    for t in [r'q_i(k)=F_i(k,h)/Z_i^{meas},\quad\rho_{1,rel}^{*}(k)=\frac{\sum_i q_i(k)}{\sum_i q_i(k)^2}',r'\rho_{1,log}^{*}(k)=\sqrt{\frac{Z_{60}^{meas}Z_{140}^{meas}}{F_{60}(k,h)F_{140}(k,h)}}',r'k\to1,\quad\rho_2=\rho_1\frac{1+k}{1-k}\to\infty']:parts.append(eq(t))
    parts.append('<p>Z — Ом, F — м⁻¹, q — (Ом·м)⁻¹, ρ — Ом·м; k, u и J безразмерны. Для относительного функционала формула получается из ∂J/∂ρ₁=2Σqᵢ(ρ₁qᵢ−1)=0. Для логарифмического функционала минимум по ln(ρ₁/ρ*) равен среднему ln[Zᵢ/(ρ*Fᵢ)]. На сетке 1001 значения k от −1 до 1 все 20 профилей строго убывают. Все минимизации достигли той же предельной невязки с расхождением менее 10⁻⁸ по J. Это численная проверка направления к границе, а не формальное доказательство монотонности на непрерывном интервале.</p>')
    for kind in ['relative','log']:
        parts.append('<h2>'+('Относительная' if kind=='relative' else 'Логарифмическая')+' невязка: предельный результат</h2>')
        parts.append(tab(['140 мм','h','ρ₁ предел, Ом·м','ρ₂','Z₆₀ расчёт','Z₁₄₀ расчёт','Остаток Z₆₀, Ом','Остаток Z₁₄₀, Ом','J предел'],[[r['id'],'Среднее' if r['h_statistic']=='mean' else 'Медиана',n(r['rho_soft_limit']),'→∞',n(r['Z60_predicted']),n(r['Z140_predicted']),n(r['residual60']),n(r['residual140']),n(r['J_infimum'])] for r in limits if r['objective']==kind]))
    parts.append('<h2>Проверка области функции</h2>')
    parts.append(tab(['Запись','h','Z₁₄₀/Z₆₀ измерено','F₁₄₀/F₆₀ при k→1'],[[r['id'],r['h_statistic'],n(r['ratio_measured']),n(r['ratio_limit'])] for r in limits if r['objective']=='relative']))
    parts.append('<p>Измеренные отношения выше предельных модельных. Даже неограниченное повышение ρ₂ не воспроизводит оба импеданса одновременно. В лучшем приближении Z₆₀ оказывается завышен, Z₁₄₀ занижен. Различные функционалы по-разному распределяют эти остатки, поэтому их предельные ρ₁ различаются.</p><h2>Приближение к пределу при конечных ρ₂</h2>')
    parts.append(tab(['Запись','h','J','ρ₂/ρ₁','ρ₁','ρ₂, Ом·м','Невязка'],[[r['id'],r['h_statistic'],r['objective'],n(r['rho2_over_rho1']),n(r['rho1']),n(r['rho2']),n(r['J'])] for r in convergence]))
    parts.append('<h2>Вывод</h2><p>Для этих входов и h минимизация не даёт конечной оценки ρ лёгких. Следует сообщать направление ρ₂→∞ и остающуюся невязку, а не значение на технической верхней границе. Предельное ρ₁ также является параметром наилучшего приближения несовместимой модели; его нельзя автоматически принять за истинное сопротивление мягких тканей. Причину несовместимости — геометрию первого слоя, принятую h или особенности измерений — этот расчёт отдельно не устанавливает. Пульсовые Δρ здесь не рассчитывались.</p><p>Полные результаты: limits.csv, optimizer_runs.csv и boundary_convergence.csv. В optimizer_runs сохранены и огромные численные ρ₂, чтобы их не спутать с конечными тканевыми оценками. Хеши входов и проверка — verification.json. HTML самодостаточен.</p></html>')
    (OUT/'Георгий_60_140_минимизация.html').write_text(''.join(parts),encoding='utf-8')
    print(json.dumps(summary,indent=2));print(json.dumps([{k:r[k] for k in ['id','h_statistic','objective','rho_soft_limit','residual60','residual140','J_infimum']} for r in limits],ensure_ascii=False,indent=2))
if __name__=='__main__':
    with threadpool_limits(1):main()
