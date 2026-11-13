"""All Georg 60/L pairs: profile and multistart minimization with honest limits."""
import sys,csv,json,base64
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rfbr_pairs as src
from nonlinear_nik_60_140 import eq,tab
OUT=P/'georg_all_pairs';OUT.mkdir(exist_ok=True)
def dump(name,rr):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def main():
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:bases=[r for r in csv.DictReader(f) if r['subject']=='georg' and r['size_mm']!='60']
    rows=[];runs=[]
    for b in bases:
        h=float(b['h_mm'])/1000;L=int(b['size_mm']);z=np.array([float(b['Z60_ohm']),float(b['ZL_ohm'])])
        fs=[src.kernel(s,h,4096) for s in [60,L]];fine=[src.kernel(s,h,65536) for s in [60,L]]
        for kind in ['relative','log']:
            def profile(k,functions=fs):
                F=np.array([f(k) for f in functions]);q=F/z
                r1=q.sum()/(q@q) if kind=='relative' else np.sqrt(np.prod(z/F))
                pred=r1*F;e=pred/z-1 if kind=='relative' else np.log(pred/z)
                return r1,pred,float(e@e)
            grid=np.linspace(-1,1,1001);values=np.array([profile(k)[2] for k in grid]);idx=np.argmin(values)
            assert idx in [0,1000], 'Interior optimum: needs phase inversion'
            monotone=bool(np.all(np.diff(values)>0) or np.all(np.diff(values)<0));assert monotone
            edge=float(grid[idx]);r1,pred,J=profile(edge,fine)
            def obj(u):
                if not np.all(np.isfinite(u)) or abs(u[0])>600:return float('inf')
                k=np.tanh((u[1]-u[0])/2);F=np.array([f(k) for f in fs]);ratio=np.exp(u[0])*F/z
                e=ratio-1 if kind=='relative' else np.log(ratio)
                return float(e@e)
            for initial in [(2,4),(5,12),(10,3),(10,50),(20,100),(7,200)]:
                ans=minimize(obj,np.log(initial),method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-14,maxiter=3000))
                assert abs(ans.fun-J)<1e-8
                runs.append(dict(id=b['id'],h_statistic=b['h_statistic'],objective=kind,initial=str(initial),success=bool(ans.success),J=ans.fun,log_rho_soft=ans.x[0],log_rho_lung=ans.x[1]))
            Fminus=np.array([f(-1) for f in fine]);Fplus=np.array([f(1) for f in fine]);limits=[Fminus[1]/Fminus[0],Fplus[1]/Fplus[0]]
            rows.append(dict(id=b['id'],series=b['series'],size_mm=L,anchor_id=b['anchor_id'],h_statistic=b['h_statistic'],h_mm=h*1000,h_profile_size_mm=int(b['h_profile_size_mm']),objective=kind,Z60_observed=z[0],ZL_observed=z[1],rho_soft_limit=r1,rho_lung_limit='infinity' if edge==1 else 'zero',k_limit=edge,Z60_predicted=pred[0],ZL_predicted=pred[1],residual60_ohm=pred[0]-z[0],residualL_ohm=pred[1]-z[1],residual60_pct=100*(pred[0]/z[0]-1),residualL_pct=100*(pred[1]/z[1]-1),J_limit=J,ratio_observed=z[1]/z[0],ratio_lower=min(limits),ratio_upper=max(limits),pulse_status='not_identified_no_finite_baseline',series_difference_ohm=float(max(abs(pred-profile(edge)[1])))))
    dump('limits.csv',rows);dump('optimizer_runs.csv',runs)
    ver=dict(pairs=len(bases)//2,h_variants=len(bases),objectives=len(rows),runs=len(runs),successful_termination=sum(r['success'] for r in runs),finite_solutions=0,to_zero=sum(r['rho_lung_limit']=='zero' for r in rows if r['objective']=='relative'),to_infinity=sum(r['rho_lung_limit']=='infinity' for r in rows if r['objective']=='relative'),max_series_difference_ohm=max(r['series_difference_ohm'] for r in rows),input_sha256=src.old.sha(P/'rfbr_pairs/solutions.csv'),code_sha256=src.old.sha(__file__))
    (OUT/'verification.json').write_text(json.dumps(ver,indent=2),encoding='utf-8')
    render(rows,ver);print(json.dumps(ver,indent=2))

def render(rows,ver):
    plt.rcParams.update({'font.size':10,'svg.fonttype':'path'})
    images=[]
    for series in ['bmstu','scorpion']:
        rr=[r for r in rows if r['series']==series and r['objective']=='relative'];ids=list(dict.fromkeys(r['id'] for r in rr));x=np.arange(len(ids))
        fig,axs=plt.subplots(3,2,figsize=(14,11),sharex=True)
        for stat,color,marker,ls in [('mean','#196489','o','-'),('median','#bd571c','s','--')]:
            g=[next(r for r in rr if r['id']==rid and r['h_statistic']==stat) for rid in ids]
            label='h среднее' if stat=='mean' else 'h медианное'
            for ax,field in [(axs[0,0],'rho_soft_limit'),(axs[2,0],'residual60_ohm'),(axs[2,1],'residualL_ohm')]:
                y=[r[field] for r in g];ax.plot(x,y,color=color,marker=marker,ls=ls,label=label)
                for i,v in enumerate(y):ax.annotate(f'{v:.2f}',(i,v),xytext=(0,11 if stat=='mean' else -18),textcoords='offset points',ha='center',fontsize=8,color=color,bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=.3))
                ax.margins(y=.3)
            shift=-.08 if stat=='mean' else .08
            for i,r in enumerate(g):
                val=1 if r['rho_lung_limit']=='infinity' else 0
                axs[0,1].scatter(i+shift,val,color=color,marker=marker,s=50,label=label if i==0 else None)
        axs[0,0].set_title('ρ мягких тканей в пределе минимума');axs[0,0].set_ylabel('Ом·м');axs[0,0].legend(fontsize=8)
        axs[0,1].set_title('ρ лёгких: направление ухода, не конечная оценка');axs[0,1].set_ylim(-.4,1.5);axs[0,1].set_yticks([0,1],['ρ → 0⁺','ρ → ∞']);axs[0,1].legend(fontsize=8)
        for j,name in enumerate(['мягких тканей','лёгких']):
            axs[1,j].set_title('Пульсовое Δρ '+name);axs[1,j].set_ylim(0,1);axs[1,j].set_yticks([])
            axs[1,j].text(.5,.5,'Не определено ни для одной пары:\nнет конечного базового решения',transform=axs[1,j].transAxes,ha='center',fontsize=12)
        for j,title in enumerate(['Остаток Z₆₀: расчёт − измерение','Остаток ZL: расчёт − измерение']):
            axs[2,j].set_title(title);axs[2,j].set_ylabel('Ом');axs[2,j].axhline(0,color='grey',lw=.7)
        labels=[str(next(r['size_mm'] for r in rr if r['id']==rid))+'\n'+rid.replace('BMSTU-','').replace('SCV2-','') for rid in ids]
        for ax in axs.flat:ax.set_xticks(x,labels,fontsize=8);ax.grid(alpha=.17);ax.set_xlim(-.5,len(ids)-.5)
        for ax in axs[2]:ax.set_xlabel('Вторая сборка L, мм; каждая пара включает 60 мм')
        title='МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion'
        fig.suptitle('Георгий · '+title+' · все пары 60/L\nМинимизация относительной невязки, обе h под большей сборкой',fontsize=15)
        fig.tight_layout(rect=[0,.01,1,.94]);path=OUT/(series+'.svg');fig.savefig(path);fig.savefig(path.with_suffix('.png'),dpi=200);plt.close(fig);images.append((path,title))
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Георгий — все пары с 60 мм</title><style>body{font:17px/1.5 Arial;max-width:1250px;margin:auto;padding:25px}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}td,th{border:1px solid #ccc;padding:7px}th{background:#eef3f7}img{max-width:100%}.equation{margin:22px 0}@page{size:A4 landscape;margin:12mm}@media print{.figure{break-before:page}tr{break-inside:avoid}}</style><h1>Георгий: все пары с опорной сборкой 60 мм</h1><p><b>Конечных положительных решений не получено ни для одной из 16 пар при обеих h.</b> Рассмотрены 9 пар МГТУ / реокардиомонитор (включая сохранённые 50 мм как дополнительную проверку) и 7 пар Scorpion. Крестовые не включены. Для пары 60/70 мм на реокардиомониторе ρ лёгких стремится к нулю; для остальных — к бесконечности. Отсутствие Δρ на графиках означает не нулевой пульс, а невозможность определить его в этой постановке без конечного базового решения.</p><p>Графики ниже показывают относительный функционал. Оба функционала из лекций проверены отдельно; результаты логарифмического также приведены в таблицах. 384 запуска Нелдера–Мида: шесть начальных пар, 16 пар записей, две h, два функционала. Успешная остановка оптимизатора на численном плато не означает конечное тканевое решение.</p>''']
    for path,title in images:parts.append('<section class="figure"><h2>'+title+'</h2><img src="data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()+'"></section>')
    parts.append('<h2>Что именно минимизировали</h2>')
    for t in [r'Z_i=\rho_1 F_i(k,h),\quad k=(\rho_2-\rho_1)/(\rho_2+\rho_1)',r'J_{rel}=\sum_i(1-Z_i^{pred}/Z_i^{meas})^2,\quad J_{log}=\sum_i[\ln(Z_i^{meas}/Z_i^{pred})]^2',r'q_i=F_i/Z_i^{meas},\quad\rho_{1,rel}^{*}(k)=\frac{\sum_iq_i}{\sum_iq_i^2},\quad\rho_{1,log}^{*}(k)=\sqrt{\frac{Z_{60}^{meas}Z_L^{meas}}{F_{60}F_L}}']:parts.append(eq(t))
    parts.append('<p>Прямая функция — РФФИ (47), точечные электроды, a=L/2, b=L/4. Z — Ом, ρ — Ом·м, h/a/b — м; F — м⁻¹, q — (Ом·м)⁻¹, k и J безразмерны. Сумма 4096 членов, предельный результат уточнён с 65536 членами. В оптимизаторе ρⱼ=(1 Ом·м)exp(uⱼ), ограничений 0,1–100 нет. Начальные пары: 2/4, 5/12, 10/3, 10/50, 20/100, 7/200 Ом·м. Допуски xatol=10⁻¹⁰, fatol=10⁻¹⁴, максимум 3000 итераций.</p><p>Проверка независимо от начального приближения: после минимизации по масштабу ρ₁ профиль J(k) проверен на 1001 точке от −1 до 1. Все профили монотонны на этой сетке, их лучшие значения находятся на краю. Результаты всех запусков согласуются с предельным J с абсолютным расхождением менее 10⁻⁸. Это численная проверка, не формальное доказательство монотонности на непрерывном интервале. Максимальное изменение предсказаний при уточнении ряда: '+f"{ver['max_series_difference_ohm']:.3g}"+' Ом.</p>')
    parts.append('<h2>Почему ρ лёгких завышается</h2><p>У большинства пар отношение измеренных импедансов ZL/Z₆₀ больше, чем модель может дать при любых положительных конечных ρ. Рост ρ лёгких увеличивает контраст слоёв и приближает функцию к её пределу, но не устраняет расхождение. Оптимизатор продолжает увеличивать ρ₂, пока изменение функции не становится численно неразличимым. Поэтому большое возвращённое число или прежняя граница 100 Ом·м не являются оценкой истинного сопротивления лёгких.</p>')
    parts.append(eq(r'\rho_2=\rho_1\frac{1+k}{1-k};\quad k\to1\Rightarrow\rho_2\to\infty;\quad k\to-1\Rightarrow\rho_2\to0^+'))
    parts.append('<p>Исключения важны: у пары 60/70 мм измеренное отношение ниже нижней границы, и минимум направлен к ρ₂→0⁺. Для 60/50 мм отношение также ниже допустимого, но зависимость отношения от k имеет противоположное направление из-за меньшего размера L; лучший предел здесь ρ₂→∞. Нельзя автоматически переносить направление изменения функции с L&gt;60 на L&lt;60.</p><p>Таким образом, установлена математическая причина роста ρ₂: несовместимость отношения сигналов с областью выбранной функции при фиксированной h. Физическая причина этой несовместимости не установлена. Проверять следует эквивалентность неоднородного первого слоя единому ρ, принятую геометрическую h и сопоставимость дыхательных состояний последовательных записей. Общий множитель к обоим Z не изменит их отношения и не исправит эту проблему. Произвольные приборные коэффициенты не вводились.</p><h2>Какие тканевые параметры задавались, а какие определялись</h2>')
    parts.append(tab(['Этап','Мягкие ткани','Лёгкие','Жир','Остальные ткани / геометрия'],[
      ['Текущий расчёт двух ρ по паре','ρ₁ свободно; ниже показан его предел','ρ₂ свободно; конечной оценки нет','Включён в эффективный первый слой; отдельное ρ не задаётся','Кость и сердце не представлены отдельными областями. Заданы h и размеры электродов; h=max-размер пары, среднее или медиана КТ-профиля.'],
      ['Прежняя гипотеза «60 мм только мягкие ткани»','ρ₁ фиксировалось равным кажущемуся ρ₆₀','Определялось при фиксированном ρ₁','Отдельно не определялся в плоской модели','Это другой расчёт. Его фиксированное ρ₁ не использовано в текущей минимизации.'],
      ['Сохранённый FEM Scorpion: объединение жира','Общий свободный ρ мягких тканей и жира','Свободное ρ в техническом интервале 0,1–100','Равно ρ мягких тканей','Кость 48,0977 Ом·м; сердечная область 1,35 Ом·м — заданные параметры прежнего расчёта.'],
      ['Сохранённый FEM Scorpion: отдельный жир','Свободное ρ мягких тканей без выделенного жира','Свободное ρ','Свободное отдельное ρ','Кость 48,0977 и сердечная область 1,35 Ом·м фиксированы. Это значения принятого сценария, не измерения Георгия.'],
      ['Сохранённый FEM Scorpion: пять параметров','Свободное ρ','Свободное ρ','Свободное ρ','Также свободны ρ кости и сердечной области; технические границы 0,1–100. Новых FEM-расчётов здесь нет.'],
      ['Пульсовые изменения в текущей работе','Не определены','Не определены','Не выделены','Причина — отсутствие конечного базового решения; не вводились нулевые Δρ как замена.']]))
    parts.append('<p>Исходные ρ из литературных таблиц не фиксируют неизвестные и не ограничивают текущий поиск. h взята из сохранённых КТ-профилей по трёхмерным нормалям, а не из новой проверки глубины в плоскости электродов; для каждой пары одна h используется в обоих уравнениях. Для повторов одного размера использован общий профиль. Под 60/50 использован профиль 60 мм. Ни объёмы, ни движение сердца в этой работе не рассчитывались.</p><h2>Все численные результаты</h2><p>Остаток — расчёт минус измерение. J безразмерен. ρ₁ — предельный параметр приближения, не подтверждённое сопротивление ткани.</p>')
    fmt=lambda v:f'{v:.6g}'.replace('.',',')
    for kind in ['relative','log']:
        parts.append('<h3>'+('Относительная' if kind=='relative' else 'Логарифмическая')+' невязка</h3>')
        parts.append(tab(['Запись','h, мм','Тип h','ρ₁, Ом·м','ρ₂','Остаток Z₆₀, Ом','Остаток ZL, Ом','J'],[[r['id'],fmt(r['h_mm']),r['h_statistic'],fmt(r['rho_soft_limit']),'→∞' if r['rho_lung_limit']=='infinity' else '→0⁺',fmt(r['residual60_ohm']),fmt(r['residualL_ohm']),fmt(r['J_limit'])] for r in rows if r['objective']==kind]))
    parts.append('<h3>Проверка области функции</h3>')
    parts.append(tab(['Запись','h','ZL/Z₆₀ измерено','Минимум функции','Максимум функции'],[[r['id'],r['h_statistic'],fmt(r['ratio_observed']),fmt(r['ratio_lower']),fmt(r['ratio_upper'])] for r in rows if r['objective']=='relative']))
    parts.append('<p>Источники: измерения и h — rfbr_pairs/solutions.csv, исходные записи BMSTU-G-060 и SCV2-G-010 являются опорами соответствующих серий. Формула — РФФИ, §9.5, (47), печатная с. 129; функционалы — лекция 4, с. 28. Статусы разметки дыхания и пульсов этой работой не пересматривались. FEM-параметры сверены по сохранённым baseline_*.local.json в scorpion_inverse_20261111/georg; их совпадение с физиологией не утверждается. Подробные входы и результаты — limits.csv; все старты — optimizer_runs.csv; хеши и проверки — verification.json. HTML содержит рисунки и формулы внутри файла.</p></html>')
    (OUT/'Георгий_все_пары_графики_и_параметры.html').write_text(''.join(parts),encoding='utf-8')
if __name__=='__main__':
    with threadpool_limits(1):main()
