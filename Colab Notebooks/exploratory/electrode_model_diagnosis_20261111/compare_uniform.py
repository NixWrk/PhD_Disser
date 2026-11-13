"""Reapply the same bounded two-layer inverse to matched CT diagnostics."""
import sys
import csv
import numpy as np
from common import ROOT,HERE,WORK,BACK,BACK_SUBDIR,read,write,sha,SIZES
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
import study
study.WORK=WORK


class VariableH:
    def __init__(self,hs,sizes):
        self.rows=[(study.model(h),int((size-50)//10)) for h,size in zip(hs,sizes)]
    def evaluate(self,rho):
        pairs=[m.evaluate(rho) for m,i in self.rows]
        return np.array([a[0][i] for a,(_,i) in zip(pairs,self.rows)]),np.array([a[1][i] for a,(_,i) in zip(pairs,self.rows)])


def compare(subject):
    plane=read(WORK/f'{subject}_planes.local.json');results=[];table=[];signals=[]
    for side in ['right','left']:
        h=plane['placements'][side]['h_by_size']['140']['median_mm'];hs=[plane['placements'][side]['h_by_size'][str(s)]['median_mm'] for s in SIZES]
        for condition in ['cem','uniform','fat_contrast_removed','nonlung_homogeneous']:
            folder=BACK/subject/BACK_SUBDIR[subject] if condition=='cem' else WORK/subject/'uniform'
            prefix='' if condition in ['cem','uniform'] else condition+'_'
            scenarios={};sources=[]
            for name in ['base','pulse_plus','pulse_minus']:
                path=folder/(prefix+name+'.local.json');d=read(path);sources.append(dict(path=str(path),sha256=sha(path)))
                rows=sorted([r for r in d['rows'] if r['side']==side and r['size_mm'] in SIZES],key=lambda r:r['size_mm'])
                scenarios[name]=dict(Z=np.array([r['Z_ohm'] for r in rows]),J=np.array([r['J_logrho_ohm'] for r in rows]),rho=np.array(rows[0]['rho_ohm_m']))
            base=scenarios['base'];true_delta=scenarios['pulse_plus']['rho']-scenarios['pulse_minus']['rho']
            for rule in ['old_3D_h','plane_common_h','plane_size_h']:
                hvalues=[plane['placements'][side]['old_h_mm']]*len(SIZES) if rule=='old_3D_h' else ([h]*len(SIZES) if rule=='plane_common_h' else hs)
                m=VariableH(hvalues,SIZES);fits={k:study.fit(m,v['Z']) for k,v in scenarios.items()};f=fits['base']
                D=np.asarray(f['jac_logrho'])/f['rho'];S=base['J']/base['rho'];B=np.linalg.pinv(D,rcond=1e-12)@S
                delta=np.array(fits['pulse_plus']['rho'])-fits['pulse_minus']['rho']
                # Coupled changes in diagnostic materials are accounted for by the true five-rho vector.
                record=dict(subject=subject,side=side,condition=condition,h_rule=rule,h_mm=hvalues,
                    fits=fits,truth_rho=base['rho'].tolist(),true_delta_rho=true_delta.tolist(),
                    nonlinear_delta_rho=delta.tolist(),B=B.tolist(),sources=sources)
                results.append(record);table.append(dict(subject=subject,side=side,condition=condition,h_rule=rule,
                    rho_upper=f['rho'][0],rho_lung=f['rho'][1],delta_rho_upper=delta[0],delta_rho_lung=delta[1],
                    true_rho_soft=base['rho'][0],true_rho_lung=base['rho'][1],true_delta_soft=true_delta[0],true_delta_lung=true_delta[1],
                    relative_signal_error=f['relative_signal_error'],boundary_upper=f['boundary'][0],boundary_lung=f['boundary'][1]))
            for i,size in enumerate(SIZES):signals.append(dict(subject=subject,side=side,condition=condition,size_mm=size,Z_ohm=base['Z'][i]))
    write(WORK/f'{subject}_uniform_comparison.local.json',dict(results=results,producer_sha256=sha(__file__),plane_sha256=sha(WORK/f'{subject}_planes.local.json')))
    return table,signals


if __name__=='__main__':
    tables=[];signals=[]
    for subject in ['nik','georg']:
        t,s=compare(subject);tables+=t;signals+=s
    for name,rows in [('electrode_and_tissue_controls.csv',tables),('controlled_CT_signals.csv',signals)]:
        with (HERE/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for row in tables:
        if row['h_rule']=='plane_common_h':print(row,flush=True)
