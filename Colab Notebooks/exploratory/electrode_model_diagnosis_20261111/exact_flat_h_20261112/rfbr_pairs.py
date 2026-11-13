"""RFBR (47): solve both resistivities from 60 mm and each distinct size.

Point-electrode source comparison; no tissue resistivity search bounds.
Pulse inversion is our local linear extension, not a quoted RFBR method.
"""
import sys, csv, json, base64
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import build as old
model=old.canonical
OUT=P/'rfbr_pairs';OUT.mkdir(exist_ok=True)

def kernel(L,h,N):
    a,b=model.geometry_from_size(L/1000)
    n=np.arange(1,N+1,dtype=float)
    x=np.sqrt((a-b)**2+(2*n*h)**2);y=np.sqrt((a+b)**2+(2*n*h)**2)
    g=((a+b)**2-(a-b)**2)/(x*y*(x+y))
    return lambda k: ((1/(a-b)-1/(a+b))+2*np.sum(k**n*g))/np.pi

def solve(z0,z,L,h):
    # Eliminate rho1 exactly: Z_L/Z_60=F_L(k,h)/F_60(k,h).
    fs=[kernel(s,h,4096) for s in (60,L)]
    grid=np.linspace(-1,1,1001)
    ratios=np.array([fs[1](k)/fs[0](k) for k in grid])
    target=z/z0
    fine=[kernel(s,h,65536) for s in (60,L)]
    f=lambda k:fine[1](k)/fine[0](k)-target
    roots=[]
    for a,b,ra,rb in zip(grid[:-1],grid[1:],ratios[:-1]-target,ratios[1:]-target):
        if ra*rb<=0 and f(a)*f(b)<=0:
            k=brentq(f,a,b,xtol=1e-14)
            if -1<k<1 and not any(abs(k-t)<1e-9 for t in roots):roots.append(k)
    base=dict(ratio_observed=target,ratio_min_sampled=float(min(ratios)),ratio_max_sampled=float(max(ratios)),
              ratio_monotone_sampled=bool(np.all(np.diff(ratios)>0) or np.all(np.diff(ratios)<0)),root_count=len(roots))
    if len(roots)!=1:return dict(base,status='no_root_found' if not roots else 'multiple_roots')
    k=roots[0];r1=z0/fine[0](k);r2=r1*(1+k)/(1-k)
    qs=[model.evaluate(r1,r2,h,*model.geometry_from_size(s/1000),rtol=1e-9,atol=1e-11,max_terms=262144) for s in (60,L)]
    residual=max(abs(q.z-v) for q,v in zip(qs,(z0,z)))
    assert residual<1e-6,(r1,r2,residual)
    J=np.array([[q.d_rho1,q.d_rho2] for q in qs])
    # Relative condition number separates conditioning from parameter units/scales.
    cond=np.linalg.cond(np.diag(1/np.array([z0,z]))@J@np.diag([r1,r2]))
    return dict(base,status='positive_root',k=k,rho_soft=r1,rho_lung=r2,residual_ohm=residual,
                condition_relative=float(cond),J=J)

def embed(path):return 'data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()
def dump(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)

def main():
    obsfile=old.WORK/'observed.local.json';obs=[r for r in old.read(obsfile)['records'] if not r['cross']]
    dep=old.ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111/depth_profiles.csv'
    with dep.open(encoding='utf-8-sig') as f:depth=list(csv.DictReader(f))
    rows=[];waves=[];sources={str(obsfile):old.sha(obsfile),str(dep):old.sha(dep),str(Path(model.__file__)):old.sha(model.__file__)}
    for series in ['bmstu','scorpion']:
      for subject in ['nik','georg']:
        plan=old.PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json'
        p=old.read(plan);sources[str(plan)]=old.sha(plan)
        aid=p['record_sources'][p['sizes_mm'].index(60)]['record_id'];anchor=next(r for r in obs if r['id']==aid)
        for r in sorted([r for r in obs if r['subject']==subject and r['series']==series],key=lambda r:(r['size_mm'],r['id'])):
          ds=[float(d['depth_mm']) for d in depth if d['subject']==subject and d['placement']==series+'_lateral' and abs(float(d['nominal_trace_offset_mm']))<=max(60,r['size_mm'])/2]
          for stat in ['mean','median']:
            h=float(np.mean(ds) if stat=='mean' else np.median(ds))
            row=dict(subject=subject,series=series,id=r['id'],anchor_id=aid,size_mm=r['size_mm'],h_statistic=stat,h_mm=h,h_profile_size_mm=max(60,r['size_mm']),Z60_ohm=anchor['Z0_ohm'],ZL_ohm=r['Z0_ohm'],pulse_status=r['pulse_status'],anchor_pulse_status=anchor['pulse_status'])
            ans=solve(anchor['Z0_ohm'],r['Z0_ohm'],r['size_mm'],h/1000) if r['size_mm']!=60 else dict(status='same_geometry_no_independent_equation')
            J=ans.pop('J',None);row.update(ans)
            if J is not None:
                for i in range(2):
                    for j in range(2):row[f'S{i+1}{j+1}_per_m']=float(J[i,j])
                if np.asarray(r['waves']).size and np.asarray(anchor['waves']).size:
                    assert np.allclose(r['phase_rr'],anchor['phase_rr'])
                    dz=np.stack([np.median(anchor['waves'],axis=0),np.median(r['waves'],axis=0)])
                    dr=np.linalg.solve(J,dz)
                    row.update(delta_soft_p2p=float(np.ptp(dr[0])),delta_lung_p2p=float(np.ptp(dr[1])),pulse_all_phases_positive=bool(np.all(dr+np.array([row['rho_soft'],row['rho_lung']])[:,None]>0)),pulse_linear_residual_ohm=float(np.max(abs(J@dr-dz))))
                    for t,v in zip(r['phase_rr'],dr.T):waves.append(dict(id=r['id'],h_statistic=stat,phase_rr=t,delta_soft=v[0],delta_lung=v[1]))
            rows.append(row)
    dump('solutions.csv',rows)
    if waves:dump('pulse_curves.csv',waves)
    # Synthetic recovery checks scale, geometry and the two-equation elimination.
    synthetic=[]
    for r1,r2,h in [(5,12,.025),(14,4,.07),(8,180,.055)]:
        zz=[model.evaluate(r1,r2,h,*model.geometry_from_size(L/1000)).z for L in [60,140]]
        ans=solve(*zz,140,h)
        assert ans['status']=='positive_root' and np.allclose([ans['rho_soft'],ans['rho_lung']],[r1,r2],rtol=1e-6)
        synthetic.append(dict(rho1=r1,rho2=r2,h_m=h,residual_ohm=ans['residual_ohm']))
    verification=dict(statuses=dict(Counter(r['status'] for r in rows)),by_group={s+'_'+p:dict(Counter(r['status'] for r in rows if r['subject']==s and r['series']==p)) for s in ['nik','georg'] for p in ['bmstu','scorpion']},max_residual_ohm=max(r.get('residual_ohm',0) for r in rows),synthetic_checks=synthetic,sources=sources,script_sha256=old.sha(__file__))
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    render(rows,verification)
    print(json.dumps(verification,ensure_ascii=False,indent=2))

def render(rows,verification):
    plt.rcParams.update({'font.size':11,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>РФФИ: два слоя по двум сборкам</title><style>body{font:17px Arial;line-height:1.5;background:#eef1f3}section{max-width:1150px;margin:20px auto;background:white;padding:25px}img.plot{width:100%}img.eq{max-width:100%;display:block;margin:20px 0}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc}@page{size:A4 landscape;margin:12mm}@media print{section{break-after:page;padding:0;margin:0}body{background:white}.plot{max-height:170mm;object-fit:contain}}</style><section><h1>Два ρ по двум боковым сборкам: способ РФФИ</h1>
    <p>Источник: «Отчёт РФФИ 2021 v2.1», §9.5, формула (47), печатная с. 129 (страница PDF 127). Источник предлагает определять оба удельных сопротивления по двум размерам при известном h. Ниже — реализация этой постановки для пары 60 мм + L, а не расчёт по всем размерам одновременно. Для одинаковых размеров второго независимого уравнения нет.</p>
    <p>Формула перенесена с квадратными корнями, квадратами расстояний и степенью kⁿ по РФФИ. Дефектное отображение формулы в лекциях не использовано как вычислительная запись. В обозначениях ниже a=AB/2, b=MN/2; поэтому 4nh при полных расстояниях источника превращается в 2nh. Принято a=L/2, b=L/4. Электроды точечные: это отдельное сравнение с исходной аналитической моделью.</p>
    <p>h — среднее либо медиана сохранённых КТ-глубин под большей сборкой пары, max(60,L). Одна h применяется в обоих уравнениях пары. Это допущение плоской модели. Использованы прежние профили по трёхмерным нормалям с шагом 2,5 мм; они не являются новой оценкой глубины в плоскости электродов. Общий профиль для повторных размещений того же размера принят как допущение.</p>''']
    equations=[
      r'$Z_i=\rho_1 F_i(k,h),\qquad k=(\rho_2-\rho_1)/(\rho_2+\rho_1),\quad -1<k<1$',
      r'$F_i=\frac{1}{\pi}\left[\frac{1}{a_i-b_i}-\frac{1}{a_i+b_i}+2\sum_{n=1}^{\infty}k^n\left(\frac{1}{\sqrt{(a_i-b_i)^2+(2nh)^2}}-\frac{1}{\sqrt{(a_i+b_i)^2+(2nh)^2}}\right)\right]$',
      r'$\frac{F_L(k,h)}{F_{60}(k,h)}=\frac{Z_L}{Z_{60}},\qquad \rho_1=\frac{Z_{60}}{F_{60}(k,h)},\qquad \rho_2=\rho_1\frac{1+k}{1-k}$',
      r'$S_{ij}=\partial Z_i/\partial\rho_j,\quad D=S_{11}S_{22}-S_{12}S_{21}$',
      r'$g_{in}=\frac{1}{\sqrt{(a_i-b_i)^2+(2nh)^2}}-\frac{1}{\sqrt{(a_i+b_i)^2+(2nh)^2}},\quad T_i=\sum_{n=1}^{\infty}n k^{n-1}g_{in}$',
      r'$S_{i1}=\frac{Z_i}{\rho_1}-\frac{4\rho_1\rho_2 T_i}{\pi(\rho_1+\rho_2)^2},\qquad S_{i2}=\frac{4\rho_1^2 T_i}{\pi(\rho_1+\rho_2)^2}$',
      r'$\delta\rho_1=(S_{22}\delta Z_{60}-S_{12}\delta Z_L)/D,\quad \delta\rho_2=(S_{11}\delta Z_L-S_{21}\delta Z_{60})/D$',
      r'$\Delta\rho_j=\max_t\delta\rho_j(t)-\min_t\delta\rho_j(t)$']
    for i,e in enumerate(equations):
        path=OUT/f'formula_{i}.svg';math_to_image(e,path,format='svg',dpi=160)
        parts.append('<img class="eq" src="'+embed(path)+'">')
    parts.append('''<p>Z и δZ — базовый импеданс и его пульсовое отклонение, Ом; ρ₁ и ρ₂ — удельные сопротивления мягких тканей и лёгких, Ом·м; δρ — отклонение в фазе цикла, Δρ — его размах, Ом·м. a, b, h — м; F, S, g и T — м⁻¹; D — м⁻²; k и номер n безразмерны; i=1 обозначает 60 мм, i=2 — L, j=1 — мягкие ткани, j=2 — лёгкие. t — нормированная фаза RR, безразмерная.</p>
    <p>Исключение ρ₁ через отношение — алгебраическое следствие формулы РФФИ. Корни по k ищутся численно без ограничения ρ диапазоном 0,1–100. Проверены 1001 значение k и интервалы смены знака; уточнение использует 65536 членов ряда. Отсутствие найденного корня обозначено НР; это результат численной проверки, а не аналитическое доказательство отсутствия всех корней. Положительные решения проверены отдельным адаптивным вычислителем исходной модели.</p>
    <p>Пульсовой расчёт — собственное локальное продолжение модели через матрицу чувствительности, а не отдельная формула, приписанная РФФИ. h неизменна. Использованы медианные кривые, совмещённые по фазе RR; записи разных размеров последовательные, физическая синхронность не установлена. Поэтому Δρ — условная оценка, особенно при низком согласии с ЭКГ в Scorpion. Красный × означает, что линейная пульсовая оценка даёт ρ+δρ≤0 в части цикла.</p>
    <p>Полоса 3,7–21,7 Ом·м и пунктир 11,2 Ом·м — литературные ориентиры базового ρ лёгких из таблиц РФФИ, не индивидуальная норма и не границы поиска. Для пульсового Δρ эти таблицы границ не задают. Первый слой здесь — эффективные мягкие ткани с жиром; отдельное ρ жира не восстанавливается. Такой результат не подтверждает электрическую однородность первого слоя.</p></section>''')
    for subject in ['nik','georg']:
      for tissue,label in [('soft','мягкие ткани'),('lung','лёгкие')]:
        fig,axes=plt.subplots(2,2,figsize=(13.6,8.2),sharex='col')
        for col,series in enumerate(['bmstu','scorpion']):
            rr=[r for r in rows if r['subject']==subject and r['series']==series and r['size_mm']!=60]
            ids=list(dict.fromkeys(r['id'] for r in rr));x=np.arange(len(ids))
            axes[0,col].set_title('МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion: условный пульсовой расчёт',fontsize=12)
            for stat,color,mark,ls in [('mean','#175f89','o','-'),('median','#b85119','s','--')]:
                group=[next(r for r in rr if r['id']==rid and r['h_statistic']==stat) for rid in ids]
                for row,field in enumerate(['rho_'+tissue,'delta_'+tissue+'_p2p']):
                    ax=axes[row,col];yy=[r.get(field,np.nan) for r in group]
                    ax.plot(x,yy,color=color,marker=mark,linestyle=ls,label='h среднее' if stat=='mean' else 'h медианное')
                    for i,(v,r) in enumerate(zip(yy,group)):
                        if np.isfinite(v):
                            txt=f'{v:.3g}'.replace('.',',')
                            other=next(t for t in rr if t['id']==r['id'] and t['h_statistic']!=stat).get(field,np.nan)
                            offset=13 if v>other or (v==other and stat=='mean') else -19
                            ax.annotate(txt,(i,v),xytext=(0,offset),textcoords='offset points',ha='center',color=color,fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.5))
                            if row==1 and r.get('pulse_all_phases_positive') is False:ax.scatter(i,v,color='red',marker='x',s=65,zorder=5)
                        else:ax.text(i,.04 if stat=='mean' else .12,'НР' if r['status']!='positive_root' else 'Нет циклов',transform=ax.get_xaxis_transform(),ha='center',fontsize=8,color=color)
                    ax.grid(alpha=.2);ax.margins(y=.35,x=.09)
            if tissue=='lung':axes[0,col].axhspan(3.7,21.7,color='green',alpha=.08);axes[0,col].axhline(11.2,color='green',ls=':',lw=.8)
            for row,field in enumerate(['rho_'+tissue,'delta_'+tissue+'_p2p']):
                vals=[r[field] for r in rr if field in r]
                ax=axes[row,col]
                if vals:ax.set_ylim(0,max(max(vals),21.7 if tissue=='lung' and row==0 else 0)*1.35)
                else:
                    ax.set_ylim(0,28 if tissue=='lung' and row==0 else 1)
                    if not (tissue=='lung' and row==0):ax.set_yticks([])
                    ax.text(.5,.65,'Положительные базовые решения не найдены' if row==0 else 'Δρ не рассчитано: нет базового решения',transform=ax.transAxes,ha='center',fontsize=11)
                ax.set_xlim(-.5,len(ids)-.5)
            labels=[]
            for rid in ids:
                g=[r for r in rr if r['id']==rid];labels.append(str(g[0]['size_mm'])+'\n'+rid.replace('BMSTU-','').replace('SCV2-','')+'\n'+'/'.join(f"{r['h_mm']:.1f}" for r in g))
            axes[1,col].set_xticks(x,labels,fontsize=8)
            axes[1,col].set_xlabel('L, мм · запись · h среднее / медианное, мм')
            axes[0,col].legend(fontsize=9)
        axes[0,0].set_ylabel('Базовое ρ, Ом·м');axes[1,0].set_ylabel('Пульсовой размах Δρ, Ом·м')
        title=('Ник' if subject=='nik' else 'Георгий')+' — '+label+'; оба ρ из пары 60 мм + L'
        fig.suptitle(title,fontsize=15);fig.tight_layout(rect=[0,0,1,.96])
        path=OUT/(subject+'_'+tissue+'.svg');fig.savefig(path);fig.savefig(path.with_suffix('.png'),dpi=220);plt.close(fig)
        parts.append('<section><h2>'+title+'</h2><img class="plot" src="'+embed(path)+'"><p>Две линии: среднее и медианное h. НР — корень не найден. Пары 60+60 не показаны: геометрия уравнений совпадает. Числа рядом с точками — рассчитанные значения.</p></section>')
    parts.append('<section><h2>Результат и проверка</h2><p>У Ника найдено решение для 60+140 мм на реокардиомониторе: ρ мягких тканей ≈7,00 Ом·м; ρ лёгких 42,73 / 46,03 Ом·м, Δρ лёгких 1,666 / 1,926 Ом·м (среднее / медианное h). Базовые значения лёгких выше показанного литературного диапазона.</p><p>На Scorpion у Ника: 60+100 мм — ρ лёгких 4,36 / 4,37 Ом·м; 60+140 мм, N-001 — 10,67 / 10,49; 60+140 мм, N-003 — 13,54 / 13,18 Ом·м. Все условные пульсовые значения подписаны на графиках. Для остальных 23 пар разных размеров, включая все 16 пар Георгия, корни не найдены при обоих h. Шесть записей размера 60 мм не дают независимой второй геометрии.</p><p>В численной проверке отношение F_L/F_60 монотонно на всех проверенных сетках. Это объясняет отсутствие найденных корней: измеренное отношение Z_L/Z_60 не попадает в проверенный диапазон функции. Снятие ограничения ρ₁=ρ₆₀ само по себе не устранило несовместимость данных Георгия с принятой геометрией двух слоёв.</p><p>Максимальная невязка прямой подстановки: '+f"{verification['max_residual_ohm']:.3g}"+' Ом. Три синтетические пары с известными ρ восстановлены с относительной погрешностью менее 10⁻⁶. Это проверка вычислений, не валидация тканевых оценок.</p><p>solutions.csv содержит все входные Z, h, оба ρ, чувствительности, условные Δρ, статусы исходных пульсов и относительное число обусловленности. Для положительных решений оно составляет примерно 10–37: ошибки измерений могут заметно усиливаться. Положительный корень сам по себе не подтверждает физиологическую применимость решения.</p></section></html>')
    (OUT/'РФФИ_два_слоя_по_двум_сборкам.html').write_text(''.join(parts),encoding='utf-8')

if __name__=='__main__':
    with threadpool_limits(1):main()
