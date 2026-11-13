"""Five-tissue sensitivity curves at one explicitly matched resistivity vector."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import HERE,PIPE,WORK,BACK,BACK_SUBDIR,MATERIALS,read,write,sha

LABELS=['Мягкие ткани','Лёгкие','Кость','Сердце','Жировая ткань']
PLACEMENTS={'bmstu_lateral':'Бок · МГТУ / реокардиомонитор','back_right':'Спина справа',
            'back_left':'Спина слева','scorpion_lateral':'Бок · Scorpion','ttrkg':'ТТРКГ · L сопутствующей боковой сборки'}


def run():
    rows=[];sources=[];truth=None
    def append(subject,placement,size,z,j,rho):
        nonlocal truth
        rho=np.array(rho);j=np.array(j)
        if truth is None:truth=rho
        np.testing.assert_allclose(rho,truth,rtol=1e-12,atol=1e-12)
        for k,material in enumerate(MATERIALS):rows.append(dict(subject=subject,placement=placement,size_mm=size,tissue=material,
            rho_ohm_m=rho[k],Z_ohm=z,J_logrho_ohm=j[k],dZ_drho_per_m=j[k]/rho[k],absolute_J_share_pct=100*abs(j[k])/sum(abs(j))))
    for subject in ['nik','georg']:
        path=PIPE/f'output/exploratory/bmstu_inverse_20261111/{subject}/synthetic.local.json';p=read(path)
        source=next(s for s in p['scenarios'] if s['name']=='base');d=read(source['source']);sources+=[path,__import__('pathlib').Path(source['source'])]
        for r in d['rows']:
            if r['size_mm']>=60:append(subject,'bmstu_lateral',r['size_mm'],r['Z_ohm'],r['J_logrho_ohm'],d['rho_ohm_m'])
        if subject=='nik':
            path=WORK/'nik_lateral100/base.local.json';d=read(path);sources.append(path);r=d['rows'][0] if isinstance(d['rows'],list) else d['rows']
            append(subject,'bmstu_lateral',100,r['Z_ohm'],r['J_logrho_ohm'],r['rho_ohm_m'])
        path=BACK/subject/BACK_SUBDIR[subject]/'base.local.json';d=read(path);sources.append(path)
        for r in d['rows']:
            if r['size_mm']>=60:append(subject,'back_'+r['side'],r['size_mm'],r['Z_ohm'],r['J_logrho_ohm'],r['rho_ohm_m'])
        path=WORK/'scorpion'/subject/'fullcheck/matched_50kHz_rho_sensitivity.local.json';d=read(path);sources.append(path)
        for r in d['rows']:
            append(subject,'scorpion_lateral',r['size_mm'],r['Z_ohm'],r['J_logrho_ohm'],d['rho_ohm_m'])
            append(subject,'ttrkg',r['size_mm'],r['TTRKG_Z_ohm'],r['TTRKG_J_logrho_ohm'],d['rho_ohm_m'])
    with (HERE/'sensitivity_all_placements.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(WORK/'sensitivity_sources.local.json',dict(sources=[dict(path=str(p),sha256=sha(p)) for p in sources],
        common_rho_ohm_m=truth.tolist(),producer_sha256=sha(__file__),
        TTRKG_size_axis='associated lateral size; TTRKG geometry itself remains fixed',
        cross_series_geometry_and_contact_scenarios_identical=False,
        nik_lateral100_is_forward_only_no_new_measurement=True))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    for subject in ['nik','georg']:
        fig,axes=plt.subplots(5,2,figsize=(12,13),sharex=True)
        for k,tissue in enumerate(MATERIALS):
            for placement in PLACEMENTS:
                rr=sorted([r for r in rows if r['subject']==subject and r['placement']==placement and r['tissue']==tissue],key=lambda r:r['size_mm'])
                for col,key in enumerate(['dZ_drho_per_m','absolute_J_share_pct']):
                    axes[k,col].plot([r['size_mm'] for r in rr],[r[key] for r in rr],marker='.',ls='--' if placement=='ttrkg' else '-',label=PLACEMENTS[placement],lw=1.4)
            axes[k,0].set_ylabel(LABELS[k]+'\n∂Z/∂ρ, 1/м');axes[k,1].set_ylabel(LABELS[k]+'\nДоля |∂Z/∂lnρ|, %')
            for ax in axes[k]:ax.grid(alpha=.2);ax.set_xticks(range(60,141,10));ax.axhline(0,color='black',lw=.5)
        axes[-1,0].set_xlabel('Размер боковой сборки или сборки на спине, мм');axes[-1,1].set_xlabel('Размер боковой сборки или сборки на спине, мм')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=9)
        fig.suptitle(('Ник' if subject=='nik' else 'Георгий')+' · чувствительность к пяти тканям\nОдинаковые заданные ρ; отдельные геометрические сценарии приборов сохранены',fontsize=12)
        fig.tight_layout(rect=[0,.09,1,.95]);fig.savefig(HERE/f'{subject}_sensitivity_all_placements.png',dpi=180);plt.close(fig)
    print('sensitivity coefficients',len(rows),flush=True)


if __name__=='__main__':run()
