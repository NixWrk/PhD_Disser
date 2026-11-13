"""Invert the canonical point-electrode equation in contrast k, without rho bounds."""
import sys,json,csv,base64,html
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'Colab Notebooks'))
sys.path.insert(0,str(HERE.parent))
import two_layer_model as canonical
from common import WORK,PIPE,read,sha
def csvout(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def inverse(z,rho,h,L):
    a,b=canonical.geometry_from_size(L/1000);h/=1000
    n=np.arange(1,65537,dtype=float);d1=a-b;d2=a+b
    # Algebraically equivalent difference avoids cancellation at large n.
    s1=np.sqrt(d1*d1+(2*n*h)**2);s2=np.sqrt(d2*d2+(2*n*h)**2)
    g=(d2*d2-d1*d1)/(s1*s2*(s1+s2))
    base=rho/np.pi*(1/d1-1/d2);c=2*rho/np.pi
    fun=lambda k:base+c*np.sum(np.power(k,n)*g)
    lo=fun(-1);hi=fun(1)
    tail=rho*(d2*d2-d1*d1)/(16*np.pi*h**3*len(n)**2)
    # Check monotonicity over the entire physical contrast interval.
    probe=np.array([fun(k) for k in np.linspace(-1,1,101)])
    assert np.all(np.diff(probe)>0)
    out=dict(Z_lower_ohm=lo,Z_upper_ohm=hi,endpoint_error_bound_ohm=tail,
             rho_lung_ohm_m=None,residual_ohm=None,S_first_per_m=None,S_lung_per_m=None)
    if z<lo-tail:out['status']='below_positive_range';return out
    if z>hi+tail:out['status']='above_positive_range';return out
    if abs(z-lo)<=tail or abs(z-hi)<=tail:out['status']='endpoint_unresolved';return out
    k=brentq(lambda k:fun(k)-z,-1,1,xtol=1e-14,rtol=1e-14)
    lung=rho*(1+k)/(1-k)
    q=canonical.evaluate(rho,lung,h,a,b,rtol=1e-8,atol=1e-10,max_terms=262144)
    assert abs(q.z-z)<max(1e-6,5*tail)
    out.update(status='positive_root',rho_lung_ohm_m=lung,residual_ohm=q.z-z,
               S_first_per_m=q.d_rho1,S_lung_per_m=q.d_rho2)
    return out

def main():
    obsfile=WORK/'observed.local.json';obs=[r for r in read(obsfile)['records'] if not r['cross']]
    depthfile=ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111/depth_profiles.csv'
    with depthfile.open(encoding='utf-8-sig') as f:depth=list(csv.DictReader(f))
    records=[];waves=[];figs=[];inputs={str(obsfile):sha(obsfile),str(depthfile):sha(depthfile),str(Path(canonical.__file__)):sha(canonical.__file__)}
    modes=[('point','mean','#b5571e','o'),('point','median','#b5571e','s'),('CT','mean','#195e83','o'),('CT','median','#195e83','s')]
    for series in ['bmstu','scorpion']:
      for subject in ['nik','georg']:
        planfile=PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json';p=read(planfile);inputs[str(planfile)]=sha(planfile)
        rid=p['record_sources'][p['sizes_mm'].index(60)]['record_id'];anchor=next(r for r in obs if r['id']==rid)
        rr=sorted([r for r in obs if r['series']==series and r['subject']==subject],key=lambda r:(r['size_mm'],r['id']))
        profile=[r for r in depth if r['subject']==subject and r['placement']==series+'_lateral']
        for r in rr:
          h_size=max(60,r['size_mm'])
          dd=np.array([float(t['depth_mm']) for t in profile if abs(float(t['nominal_trace_offset_mm']))<=h_size/2])
          assert len(dd)>1 and np.all(np.isfinite(dd))
          for conv,stat,color,marker in modes:
            h=float(np.mean(dd) if stat=='mean' else np.median(dd))
            a,b=canonical.geometry_from_size(.06);factor=canonical.apparent_resistivity(1,a,b) if conv=='point' else anchor['CT_factor']
            rho1=anchor['Z0_ohm']*factor if conv=='point' else anchor['rho_CT']
            ans=inverse(r['Z0_ohm'],rho1,h,r['size_mm']) if r['id']!=rid else dict(status='anchor_only',rho_lung_ohm_m=None,residual_ohm=None,Z_lower_ohm=None,Z_upper_ohm=None,endpoint_error_bound_ohm=None,S_first_per_m=None,S_lung_per_m=None)
            row=dict(series=series,subject=subject,id=r['id'],size_mm=r['size_mm'],variant=r['variant'],anchor_id=rid,
                     conversion=conv,h_statistic=stat,h_mm=h,h_profile_size_mm=h_size,profile_samples=len(dd),rho_first_ohm_m=rho1,Z_observed_ohm=r['Z0_ohm'],**ans,delta_lung_p2p_ohm_m=None,pulse_all_phases_positive=None)
            if ans['status']=='positive_root' and np.asarray(r['waves']).size and np.asarray(anchor['waves']).size:
                w=np.median(np.asarray(r['waves']),axis=0);s=np.median(np.asarray(anchor['waves']),axis=0)*factor
                assert w.shape==s.shape
                lung=(w-ans['S_first_per_m']*s)/ans['S_lung_per_m'];row['delta_lung_p2p_ohm_m']=float(np.ptp(lung))
                row['pulse_all_phases_positive']=bool(np.all(lung+ans['rho_lung_ohm_m']>0))
                for phase,v in zip(r['phase_rr'],lung):waves.append(dict(id=r['id'],conversion=conv,h_statistic=stat,phase=phase,delta_lung_ohm_m=float(v)))
            records.append(row)
        title=('Ник' if subject=='nik' else 'Георгий')+' · '+('МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion')
        fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True,gridspec_kw={'height_ratios':[1,1.5,1.3,.9]})
        group=[v for v in records if v['series']==series and v['subject']==subject]
        x=np.arange(len(rr));labels=[str(r['size_mm'])+'\n'+r['id'].replace('BMSTU-','').replace('SCV2-','') for r in rr]
        for j,(conv,stat,color,marker) in enumerate(modes):
            vv=[next(v for v in group if v['id']==r['id'] and v['conversion']==conv and v['h_statistic']==stat) for r in rr]
            label=('ρ₆₀: исходная плоская' if conv=='point' else 'ρ₆₀: КТ')+'; h '+('среднее' if stat=='mean' else 'медиана')
            shift=(j-1.5)*.10
            if conv=='point':axes[0].plot(x,[v['h_mm'] for v in vv],marker=marker,ls='-' if stat=='mean' else '--',label='h: '+('среднее' if stat=='mean' else 'медиана'))
            for ax,field in [(axes[1],'rho_lung_ohm_m'),(axes[2],'delta_lung_p2p_ohm_m')]:
                yy=[v[field] if v[field] is not None else np.nan for v in vv]
                ax.plot(x+shift,yy,color=color,marker=marker,ls='--' if stat=='median' else '-',ms=5,label=label)
            for i,v in enumerate(vv):
                if v['pulse_all_phases_positive'] is False:axes[2].scatter(i+shift,v['delta_lung_p2p_ohm_m'],marker='x',color='red',s=80,zorder=5)
            for i,v in enumerate(vv):
                symbol={'positive_root':'o','above_positive_range':'^','below_positive_range':'v','anchor_only':'s','endpoint_unresolved':'x'}[v['status']]
                axes[3].scatter(i+shift,j,marker=symbol,color=color,s=28)
        axes[0].set_ylabel('h, мм');axes[0].legend(fontsize=8,ncol=2)
        axes[1].set(yscale='log',ylabel='ρ лёгких, Ом·м');axes[1].axhspan(3.7,21.7,color='#36845a',alpha=.12);axes[1].axhline(11.2,color='#36845a',ls=':',lw=.8)
        axes[2].set(yscale='log',ylabel='Размах Δρ лёгких, Ом·м')
        pv=[v['delta_lung_p2p_ohm_m'] for v in group if v['delta_lung_p2p_ohm_m']]
        if not pv:
            axes[2].set_ylim(.001,1);axes[2].text(.5,.5,'Δρ не вычисляется: нет положительного базового решения',transform=axes[2].transAxes,ha='center')
        elif max(pv)/min(pv)<3:axes[2].set_ylim(min(pv)/1.8,max(pv)*1.8)
        if not any(v['rho_lung_ohm_m'] for v in group):axes[1].text(.5,.5,'Положительных решений нет при обоих h',transform=axes[1].transAxes,ha='center')
        for ax in axes[:3]:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.3g}'.replace('.',',')))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v,p:''))
        axes[3].set_yticks(range(4),['Плоская / среднее','Плоская / медиана','КТ / среднее','КТ / медиана'],fontsize=8)
        axes[3].set_xticks(x,labels,fontsize=8);axes[3].set_xlabel('Размер, мм / запись; повторы показаны отдельно')
        for ax in axes:ax.grid(alpha=.2)
        fig.suptitle(title+'\nИсходная двуслойная функция: решения при среднем и медианном h',fontsize=13)
        first=[next(v['rho_first_ohm_m'] for v in group if v['conversion']==c) for c in ['point','CT']]
        fig.text(.5,.925,f'Задано ρ₁: {first[0]:.4g} Ом·м из исходной плоской; {first[1]:.4g} Ом·м из КТ. Красный ×: ρ + δρ ≤ 0 в части цикла.',ha='center',fontsize=8)
        handles,labs=axes[1].get_legend_handles_labels();fig.legend(handles[:4],labs[:4],loc='lower center',ncol=2,fontsize=8,bbox_to_anchor=(.5,.025))
        fig.text(.5,.006,'Статус: ○ положительный корень; ▲ измеренный Z выше области функции; ▼ ниже; ■ опорные 60 мм; × предел не разрешён.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.105,1,.915]);key=series+'_'+subject
        fig.savefig(HERE/(key+'.svg'));fig.savefig(HERE/(key+'.png'),dpi=300);plt.close(fig);figs.append((key,title))
    csvout('solutions.csv',records)
    if waves:csvout('pulse_curves.csv',waves)
    intro='''<h1>Исходная двуслойная функция: среднее и медианное h</h1>
    <p>Для Ника и Георгия, обеих серий, всех 33 сохранённых обычных боковых записей, включая 50 мм и повторные варианты. Крестовые исключены по указанию автора. Запись 60 мм основного набора задаёт первый параметр; она отмечена как опора, без независимого лёгочного решения. Повторные 60 мм сравниваются с этой опорой. Дубликат 100 мм Ника / МГТУ отсутствует в исходном наборе.</p>
    <p><b>Источник формулы:</b> 30.01 «Прямая двуслойная модель боковой сборки», формулы (4)–(5), реализация two_layer_model.py. Использованы исходные точечные электроды: A=−a, M=−b, N=b, B=a, a=L/2, b=a/2. Это отличается от дисков 5 мм в предыдущем дополнении. Показаны две явно подписанные опоры ρ₆₀: однородное полупространство с теми же точечными электродами и сохранённая однородная КТ/CEM.</p>
    <p><b>Как выбрано h:</b> среднее и медиана сохранённых КТ-глубин в пределах −L/2…L/2 для каждого размера. Использован профиль текущей боковой области соответствующих участника и серии; шаг 2,5 мм. Это геометрические глубины по прежним трёхмерным нормалям, а не новые измерения в плоскости электродов и не доказанная электрическая эквивалентная толщина. Для повторов одного размера нет отдельных профилей: общий профиль области — явное допущение.</p>
    <p><b>Вычисление:</b> Z=ρ₁/π·(1/(a−b)−1/(a+b))+2ρ₁/π·Σ kⁿ[1/√((a−b)²+(2nh)²)−1/√((a+b)²+(2nh)²)], k=(ρ₂−ρ₁)/(ρ₂+ρ₁). Z — Ом; ρ₁,ρ₂ — Ом·м; a,b,h — метры; k,n безразмерны. Для заданных Z,ρ₁,h решено равенство по −1&lt;k&lt;1, затем ρ₂=ρ₁(1+k)/(1−k). Минимизация невязки и границы 0,1–100 не используются. Положительное ρ₂ может быть сколь угодно большим.</p>
    <p>При k→−1 и k→1 вычислены пределы Z. Использовано 65536 членов; оценка остатка не больше ρ₁[(a+b)²−(a−b)²]/(16πh³N²). Монотонность проверена численно на 101 точке. Каждое найденное решение проверено независимым вызовом канонического вычислителя с контролем сходимости. Если измерение вне области функции с учётом остатка, точка ρ отсутствует, а причина показана на нижней полосе. В CSV сохранены пределы и невязки.</p>
    <p>Пульсовое δρ₂=(δZ−S₁δρ₁)/S₂, где Sᵢ=∂Z/∂ρᵢ [м⁻¹], δρ₁ — кривая опоры 60 мм [Ом·м], δZ — медианная кривая [Ом]. Размах — max δρ₂−min δρ₂ [Ом·м]. Он вычислен только при положительном базовом решении и наличии циклов. Это локальная оценка; физическая синхронность разновременных записей и надёжность пульсовой опоры Scorpion не установлены.</p>
    <p>Зелёная полоса 3,7–21,7 Ом·м и линия 11,2 — базовые литературные ориентиры из предоставленных автором таблиц РФФИ 2021, не индивидуальная норма. Для пульсового Δρ диапазон этими таблицами не задан. Научные ограничения не снимаются существованием математического корня.</p>'''
    parts=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Двуслойная функция — h среднее и медиана</title><style>body{font:16px Arial;line-height:1.45;background:#eef1f3}section{max-width:1100px;margin:20px auto;background:white;padding:25px}img{width:100%}@page{size:A4 portrait;margin:10mm}@media print{section{break-after:page;padding:0;margin:0}img{max-height:240mm;object-fit:contain}button{display:none}}</style><body><section><button onclick="window.print()">Печатать</button>'+intro+'</section>']
    for key,title in figs:parts.append('<section><h2>'+html.escape(title)+'</h2><img src="data:image/svg+xml;base64,'+base64.b64encode((HERE/(key+'.svg')).read_bytes()).decode()+'"></section>')
    (HERE/'Графики_двуслойная_h_среднее_медиана.html').write_text(''.join(parts)+'</body></html>',encoding='utf-8')
    from collections import Counter
    report=dict(records=len(obs),calculations=len(records),statuses=dict(Counter(r['status'] for r in records)),sources=inputs,
                max_root_residual=max(abs(r['residual_ohm']) for r in records if r['residual_ohm'] is not None))
    (HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(report['statuses']);print(report['max_root_residual'])
if __name__=='__main__':
    with threadpool_limits(1):main()
    from four_figures import main as render_four
    render_four()
