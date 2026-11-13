"""All distinct Nik Scorpion pairs: baseline minimization, nonlinear pulse."""
import sys,csv,json,base64
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rfbr_pairs as source
OUT=P/'scorpion_nik_all_pairs';OUT.mkdir(exist_ok=True)
def main():
    obs=source.old.read(source.old.WORK/'observed.local.json')['records']
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:bb=[r for r in csv.DictReader(f) if r['subject']=='nik' and r['series']=='scorpion' and r['status']=='positive_root']
    out=[];phase_rows=[]
    for b in bb:
        r=next(r for r in obs if r['id']==b['id']);anchor=next(r for r in obs if r['id']==b['anchor_id'])
        L=int(b['size_mm']);h=float(b['h_mm'])/1000;z=np.array([float(b['Z60_ohm']),float(b['ZL_ohm'])])
        def forward(rho):return np.array([source.model.evaluate(*rho,h,*source.model.geometry_from_size(s/1000)).z for s in [60,L]])
        fits=[minimize(lambda u:float(np.sum((forward(np.exp(u))/z-1)**2)),np.log(start),method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-26,maxiter=3000)) for start in [(2,4),(5,12),(10,3),(10,50),(20,100),(7,200)]]
        assert all(f.success for f in fits)
        best=min(fits,key=lambda f:f.fun);rho=np.exp(best.x);assert np.allclose(rho,[float(b['rho_soft']),float(b['rho_lung'])],atol=1e-7)
        assert np.allclose(r['phase_rr'],anchor['phase_rr'])
        dz=np.stack([np.median(anchor['waves'],axis=0),np.median(r['waves'],axis=0)])
        fs=[source.kernel(s,h,4096) for s in [60,L]];values=[];res=[]
        for t,v in zip(r['phase_rr'],(z[:,None]+dz).T):
            k=brentq(lambda k:fs[1](k)/fs[0](k)-v[1]/v[0],-1,1,xtol=5e-15)
            a=v[0]/fs[0](k);c=a*(1+k)/(1-k);values.append([a,c]);res.append(float(max(abs(forward([a,c])-v))))
            phase_rows.append(dict(id=r['id'],h_statistic=b['h_statistic'],phase_rr=t,rho_soft=a,rho_lung=c))
        values=np.array(values);d=np.ptp(values,axis=0);assert max(res)<1e-7
        out.append(dict(id=r['id'],anchor_id=anchor['id'],size_mm=L,h_statistic=b['h_statistic'],h_mm=h*1000,rho_soft=rho[0],rho_lung=rho[1],delta_soft=d[0],delta_lung=d[1],J=best.fun,max_base_residual=float(max(abs(forward(rho)-z))),max_pulse_residual=max(res),pulse_status=r['pulse_status'],anchor_pulse_status=anchor['pulse_status']))
    for name,rows in [('values.csv',out),('phases.csv',phase_rows)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    ids=list(dict.fromkeys(r['id'] for r in out));x=np.arange(len(ids));fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for j,(field,title) in enumerate([('rho_soft','Мягкие ткани: базовое ρ'),('rho_lung','Лёгкие: базовое ρ'),('delta_soft','Мягкие ткани: пульсовой Δρ'),('delta_lung','Лёгкие: пульсовой Δρ')]):
        ax=axs.flat[j]
        for stat,color,marker in [('mean','#196489','o'),('median','#bb531c','s')]:
            group=[next(r for r in out if r['id']==rid and r['h_statistic']==stat) for rid in ids];yy=[r[field] for r in group]
            ax.plot(x,yy,color=color,marker=marker,ls='-' if stat=='mean' else '--',label='h среднее' if stat=='mean' else 'h медианное')
            for i,v in enumerate(yy):ax.annotate(f'{v:.5f}' if j==2 else f'{v:.4f}',(i,v),xytext=(0,15 if stat=='mean' else -23),textcoords='offset points',ha='center',fontsize=10,color=color,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.5))
        allv=[r[field] for r in out];low=min(allv);high=max(allv);pad=max(high-low,high*.06)*.4;ax.set_ylim(max(0,low-pad),high+pad)
        ax.set_xlim(-.4,2.4);ax.set_title(title);ax.set_ylabel('Ом·м');ax.grid(alpha=.2);ax.legend(fontsize=9)
        ax.set_xticks(x,['60/100\nN-006 + N-005','60/140\nN-006 + N-001','60/140\nN-006 + N-003'])
    fig.suptitle('Ник · Scorpion · все пары с разными размерами\nБазовые ρ — минимизация; Δρ — нелинейное обращение в каждой фазе',fontsize=14)
    fig.text(.5,.012,'Пульсовые оценки условны: качество ЭКГ опоры 60 мм и сопоставимость последовательных записей не подтверждены.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.04,1,.92]);fig.savefig(OUT/'Ник_Scorpion_все_пары.png',dpi=200);fig.savefig(OUT/'Ник_Scorpion_все_пары.svg');plt.close(fig)
    svg=base64.b64encode((OUT/'Ник_Scorpion_все_пары.svg').read_bytes()).decode()
    text='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Ник Scorpion: все пары</title><style>body{font:17px/1.5 Arial;max-width:1200px;margin:auto;padding:25px}img{width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}@page{size:A4 landscape;margin:12mm}</style><h1>Ник, Scorpion: все пары с опорой 60 мм</h1><p>Три пары: 60/100, 60/140 (N-001), 60/140 (N-003). Опора N-006 одна для всех пар. Повторные записи 60 мм не создают независимой геометрии для двух неизвестных ρ. Крестовые исключены. h под большей сборкой: для 100 мм 41,060606 / 41 мм; для 140 мм 41,973684 / 41 мм (среднее / медиана; точные значения сохранены в CSV).</p><p>Для каждого варианта выполнена минимизация относительного функционала Σ(1−Zрасч/Zизм)² методом Нелдера–Мида по двум положительным ρ из шести начальных пар. Сопротивления не ограничены интервалом 0,1–100. Пульсовые кривые восстановлены непосредственным обращением исходной двуслойной функции в каждой фазе RR, без линеаризации; Δρ=max ρ(t)−min ρ(t). Модель точечных электродов РФФИ (47), a=L/2, b=L/4. Положительные фазовые решения проверены прямой подстановкой.</p>'''
    text+='<img src="data:image/svg+xml;base64,'+svg+'">'
    text+='''<p>Пульсовые результаты условны: низкое согласие с ЭКГ опоры 60 мм и совмещение последовательных записей по фазе RR сохраняются как ограничения. h — прежний КТ-профиль по трёхмерным нормалям, не новая оценка в плоскости электродов. Различие повторов 140 мм нельзя приписать только модели: исходные измерения различаются.</p><h2>Что показывают сохранённые FEM-расчёты Scorpion</h2><p>Ник, совместный расчёт 60/100/140 мм: при объединении жира с мягкими тканями RMSE=1,448 Ом, ρ лёгких=2,427 Ом·м. При отдельном ρ жира: RMSE=2,62·10⁻⁹ Ом; ρ мягких тканей без отдельно выделенной жировой ткани=4,042, ρ лёгких=12,423, ρ жира=9,814 Ом·м. Три параметра по трём измерениям не дают независимой валидации, но опровергают общее утверждение о несходимости FEM на Нике.</p><p>Георгий, совместный расчёт 60/80/100/120/140 мм: RMSE=16,405 Ом при объединении жира и мягких тканей; 12,082 Ом при отдельном жире. В обоих случаях ρ лёгких достигает технической границы 100 Ом·м. Это сходимость к граничному приближению с большой остаточной ошибкой, а не установленный отказ прямого FEM-решателя. Свободные пять тканевых ρ дают RMSE≈12,081 Ом и также достигают нескольких границ.</p><h2>Гипотезы причин, а не установленные ошибки</h2><ol><li>Неоднородность мягких тканей и отдельный вклад жира. На Нике разделение жира существенно меняет результат; на Георгии оно уменьшает ошибку, но не устраняет её.</li><li>Несопоставимость последовательных записей размеров: дыхательный уровень, изменение формы сигнала и выбор окна. В планах интервалы Scorpion имеют статус pending_manual_review. Это основание проверить окна, а не утверждение, что в них записан вдох или выдох.</li><li>Соответствие анатомических компартментов, их электрических свойств и масштаба геометрии принятой FEM-задаче: толщины жира/мягких тканей, единицы, конечные контакты и перевод Ом в Ом·м. Наличие индивидуальной КТ не проверяет эти звенья автоматически.</li><li>Слабая чувствительность к лёгким в текущем FEM-решении Георгия: рост ρ лёгких почти не меняет предсказание, поэтому увеличение верхней границы само по себе может мало помочь. Нужна проверка профиля невязки в полном FEM, чтобы отделить насыщение от ограничения поиска.</li></ol><p>Гипотеза о неправильном физическом размещении сборок здесь не рассматривается. Нет оснований вводить неизвестный приборный коэффициент для подгонки. Сравнение плоской пары с FEM по всем размерам неравноценно: нужно сравнить одну пару, те же наблюдения, число неизвестных и функционал. Нулевая ошибка плоской пары не доказывает её большую физическую точность.</p><p>Источники FEM: baseline_merged.local.json, baseline_separate.local.json, baseline_five.local.json и plan.local.json в output/exploratory/scorpion_inverse_20261111/{nik,georg}. Новые FEM-расчёты в этой работе не запускались. Новые числа плоской модели сохранены в values.csv, фазы — phases.csv.</p></html>'''
    actual=next(r['h_mm'] for r in out if r['size_mm']==100 and r['h_statistic']=='mean');text=text.replace('41,060606',f'{actual:.6f}'.replace('.',','))
    (OUT/'Ник_Scorpion_все_пары.html').write_text(text,encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':
    with threadpool_limits(1):main()
