"""Export paired numerical controls and tissue-to-flat-model transfer matrices."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import HERE, WORK, MATERIALS, read, write, sha


def save_csv(name, rows):
    with (HERE/name).open('w', encoding='utf-8', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def run():
    controls=[];transfer=[];sources=[];ct=[]
    for folder in ['phantom_R400_s1','phantom_R800_s1','phantom_R400_s0.7']:
        path=WORK/folder/'comparison.local.json';sources.append(path);data=read(path)['results']
        for subject in ['nik','georg']:
            for side in ['right','left']:
                rows=[r for r in data if r['subject']==subject and r['side']==side]
                constant=next(r for r in rows if r['structure']=='constant' and r['fat_contrast']==0)
                variable=next(r for r in rows if r['structure']=='variable_h' and r['fat_contrast']==0)
                controls.append(dict(mesh=folder,subject=subject,side=side,
                    matched_constant_max_relative_Z_error=constant['max_matched_flat_relative_Z_error'],
                    matched_constant_rho_lung=constant['rho_lung'],
                    matched_constant_delta_lung=constant['delta_rho_lung'],
                    matched_constant_relative_rho_error=constant['rho_lung']/constant['true_rho_lung']-1,
                    matched_constant_relative_pulse_error=constant['delta_rho_lung']/constant['true_delta_lung']-1,
                    variable_h_minus_constant_rho_lung=variable['rho_lung']-constant['rho_lung'],
                    variable_h_minus_constant_delta_lung=variable['delta_rho_lung']-constant['delta_rho_lung'],
                    max_material_quadrature_relative_Z_error=max(r['max_quadrature_relative_Z_error'] for r in rows),
                    fat_on_cases=sum(r['fat_contrast']==1 for r in rows),
                    fat_on_lung_boundary_cases=sum(r['fat_contrast']==1 and r['boundary_lung'] for r in rows)))
        for r in data:
            for target,coefficients in zip(['upper_effective','lung'],r['B']):
                for tissue,value in zip(['soft_background','lung','fat'],coefficients):
                    transfer.append(dict(model=folder,subject=r['subject'],side=r['side'],
                        condition=r['structure']+'_fat'+str(r['fat_contrast']),h_rule='profile_mean',
                        recovered_parameter=target,true_tissue=tissue,d_recovered_rho_d_true_rho=value,
                        fitted_lung_at_boundary=r['boundary_lung']))
    for subject in ['nik','georg']:
        path=WORK/f'{subject}_uniform_comparison.local.json';sources.append(path);data=read(path)['results'];ct+=data
        for r in data:
            for target,coefficients in zip(['upper_effective','lung'],r['B']):
                for tissue,value in zip(MATERIALS,coefficients):
                    transfer.append(dict(model='individual_CT',subject=subject,side=r['side'],
                        condition=r['condition'],h_rule=r['h_rule'],recovered_parameter=target,
                        true_tissue=tissue,d_recovered_rho_d_true_rho=value,
                        fitted_lung_at_boundary=r['fits']['base']['boundary'][1]))
    save_csv('layer_numerical_controls.csv',controls)
    save_csv('model_transfer_coefficients.csv',transfer)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    conditions=['cem','uniform','fat_contrast_removed','nonlung_homogeneous']
    labels=['CEM','Равномерный ток','Жир = мягкие ткани','Все ткани вне лёгких\n= мягкие ткани']
    for row,subject in enumerate(['nik','georg']):
        for side,label in [('right','Справа'),('left','Слева')]:
            cases=[next(r for r in ct if r['subject']==subject and r['side']==side and r['condition']==condition and r['h_rule']=='plane_common_h') for condition in conditions]
            lung=[r['fits']['base']['rho'][1] for r in cases]
            pulse=[r['nonlinear_delta_rho'][1] if not r['fits']['base']['boundary'][1] else np.nan for r in cases]
            line,=axes[row,0].plot(range(4),lung,'o-',label=label)
            bounds=[i for i,r in enumerate(cases) if r['fits']['base']['boundary'][1]]
            if bounds:axes[row,0].scatter(bounds,[lung[i] for i in bounds],marker='^',facecolor='white',edgecolor=line.get_color(),s=80,zorder=5)
            axes[row,1].plot(range(4),pulse,'o-',color=line.get_color(),label=label)
        for col,(key,truth) in enumerate([('ρ лёгких, Ом·м',cases[0]['truth_rho'][1]),('Пульсовое Δρ лёгких, Ом·м',cases[0]['true_delta_rho'][1])]):
            ax=axes[row,col];ax.axhline(truth,color='black',ls=':',label='Заданное значение')
            ax.set_ylabel(('Ник' if subject=='nik' else 'Георгий')+' · '+key);ax.grid(alpha=.2)
            ax.set_xticks(range(4),labels,fontsize=8)
    axes[0,0].legend(fontsize=9)
    fig.suptitle('Восстановление плоской моделью сигналов индивидуальной КТ-модели\nОдна геометрия и контактные площадки; h — медиана в плоскости электродов',fontsize=12)
    fig.text(.5,.02,'Пустой треугольник — предел поиска 100 Ом·м; соответствующее Δρ не определено.\nКонтраст тканей и их пульсовые изменения изменяются совместно по заданным сценариям.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.10,1,.92]);fig.savefig(HERE/'CT_factor_recovery.png',dpi=180);plt.close(fig)
    write(WORK/'diagnostic_summary.local.json',dict(numerical_control_cases=len(controls),transfer_coefficients=len(transfer),
        sources=[dict(path=str(p),sha256=sha(p)) for p in sources],producer_sha256=sha(__file__),
        B_definition='unconstrained local transfer D_pseudoinverse @ S; not the derivative of the constrained estimator at a boundary'))
    print('numerical controls',len(controls),'transfer coefficients',len(transfer),flush=True)


if __name__=='__main__':run()
