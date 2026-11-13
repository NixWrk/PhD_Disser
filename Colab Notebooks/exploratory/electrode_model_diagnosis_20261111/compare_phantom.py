"""Bounded inversion of the isolated layer factors, including matched controls."""
import argparse
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,HERE,WORK,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
import study
study.WORK=WORK


def run(folder):
    job=read(folder/'jobs.local.json');rows=[];results=[]
    for planfile in job['jobs']:
        p=read(planfile);f=__import__('pathlib').Path(p['work']);m=study.Selected(study.model(p['h_mm']),[1,5,9])
        for contrast in [0,1]:
            paths=[f/f'fat{contrast}_phase{i}.local.json' for i in [-1,0,1]]
            data=list(map(read,paths));fits=[study.fit(m,r['Z_ohm']) for r in data]
            true=np.array(data[1]['rho_ohm_m']);true_delta=np.array(data[2]['rho_ohm_m'])-data[0]['rho_ohm_m']
            recovered=np.array(fits[2]['rho'])-fits[0]['rho'];Z=np.array(data[1]['Z_ohm'])
            zref,jref=m.evaluate(true[:2]);J=np.array(data[1]['J_logrho_ohm']);S=J/true
            D=np.array(fits[1]['jac_logrho'])/fits[1]['rho'];B=np.linalg.pinv(D)@S
            record=dict(subject=p['subject'],side=p['side'],structure=p['structure'],fat_contrast=contrast,h_mm=p['h_mm'],fat_mean_mm=p['fat_mean_mm'],
                rho_upper=fits[1]['rho'][0],rho_lung=fits[1]['rho'][1],delta_rho_upper=recovered[0],delta_rho_lung=recovered[1],
                true_rho_soft=true[0],true_rho_lung=true[1],true_delta_soft=true_delta[0],true_delta_lung=true_delta[1],
                boundary_upper=fits[1]['boundary'][0],boundary_lung=fits[1]['boundary'][1],relative_fit_error=fits[1]['relative_signal_error'],
                max_quadrature_relative_Z_error=float(np.max(abs(np.array(data[1]['coarse_Z_ohm'])/Z-1))),
                max_matched_flat_relative_Z_error=float(np.max(abs(Z/zref-1))) if p['structure']=='constant' and not contrast else None)
            rows.append(record);results.append(dict(**record,fits=fits,B=B.tolist(),J_logrho=J.tolist(),
                sources=[dict(path=str(path),sha256=sha(path)) for path in paths],plan_sha256=sha(planfile)))
    write(folder/'comparison.local.json',dict(results=results,producer_sha256=sha(__file__)))
    filename=HERE/('layer_factor_controls.csv' if folder.name=='phantom_R400_s1' else folder.name+'_layer_factor_controls.csv')
    with filename.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    labels=['Постоянные слои\nбез контраста жира','Меняется h\nбез контраста жира','Постоянные слои\nжир отдельно','Меняется h\nжир отдельно','Меняются h и слой жира']
    order=[('constant',0),('variable_h',0),('constant',1),('variable_h',1),('variable_h_fat',1)]
    fig,axes=plt.subplots(2,2,figsize=(14,8),sharex=True)
    for subject in ['nik','georg']:
        for side in ['right','left']:
            rr=[next(r for r in rows if r['subject']==subject and r['side']==side and (r['structure'],r['fat_contrast'])==key) for key in order]
            name=('Ник' if subject=='nik' else 'Георгий')+(' справа' if side=='right' else ' слева')
            for ax,key in zip(axes.flat,['rho_upper','rho_lung','delta_rho_upper','delta_rho_lung']):
                pulse=key.startswith('delta_');lung=key.endswith('lung')
                values=[r[key] if not (pulse and lung and r['boundary_lung']) else np.nan for r in rr]
                line,=ax.plot(range(5),values,'o-',label=name)
                if lung and not pulse:
                    bounds=[i for i,r in enumerate(rr) if r['boundary_lung']]
                    ax.scatter(bounds,[rr[i][key] for i in bounds],marker='v',facecolor='white',edgecolor=line.get_color(),s=70,zorder=6)
    titles=['ρ верхнего слоя, Ом·м','ρ лёгких, Ом·м','Пульсовое Δρ верхнего слоя, Ом·м','Пульсовое Δρ лёгких, Ом·м']
    truth=[rows[0]['true_rho_soft'],rows[0]['true_rho_lung'],rows[0]['true_delta_soft'],rows[0]['true_delta_lung']]
    for ax,title,t in zip(axes.flat,titles,truth):ax.set_ylabel(title);ax.axhline(t,color='black',ls=':',label='Заданное значение');ax.grid(alpha=.2);ax.set_xticks(range(5),labels,fontsize=8)
    handles,names=axes[0,0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=5)
    axes[1,1].text(.98,.55,'При достижении границы ρ\nпульсовое Δρ не определено',ha='right',va='center',transform=axes[1,1].transAxes,fontsize=9)
    fig.suptitle('Раздельная проверка толщины первого слоя и жира\nПлоская поверхность, конечные электроды; пустой треугольник — граница поиска, не тканевая оценка',fontsize=12)
    plotfile='layer_factor_recovery.png' if folder.name=='phantom_R400_s1' else folder.name+'_layer_factor_recovery.png'
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(HERE/plotfile,dpi=180);plt.close(fig)
    print('phantom comparisons',len(rows),'matched max',max(r['max_matched_flat_relative_Z_error'] or 0 for r in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',default='phantom_R400_s1');a=p.parse_args();run(WORK/a.folder)
