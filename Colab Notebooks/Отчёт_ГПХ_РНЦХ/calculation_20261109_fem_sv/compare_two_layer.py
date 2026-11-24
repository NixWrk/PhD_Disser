"""Separate comparison only. Its outputs are never read by the FEM inverse."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from prepare_fem import HERE,ROOT,OUT,read,write,sha,relative
sys.path.insert(0,str(ROOT/'Colab Notebooks/scorpion_v2'))
from lateral_pilot import DiskModel

def main():
    sig=read(OUT/'signals.json');jobs=read(OUT/'jobs.json')['jobs'];out=[];ph=[];details=[]
    for sub,info in sig['subjects'].items():
        records=info['records'];sizes=[r['size_mm'] for r in records]
        z=np.array([r['signal']['lateral']['Z0_ohm'] for r in records]);yp=np.array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        for h in [20,60,120]:
            model=DiskModel(sizes,h,diameter_mm=5,radial=4,angular=16,terms=256)
            def fun(x):return model.evaluate(np.exp(x))[0]-z
            def jac(x):return model.evaluate(np.exp(x))[1]
            fitted=least_squares(fun,np.log([2.5,7]),jac=jac,bounds=(np.log([2,2]),np.log([3,12])),max_nfev=80,
                ftol=1e-10,xtol=1e-10,gtol=1e-10)
            rho=np.exp(fitted.x);pred,j=model.evaluate(rho);dlog=np.linalg.pinv(j)@yp
            details.append(dict(subject=sub,h_mm=h,model='two_layer_separate_comparison',rho_ohm_m=rho.tolist(),
                rmse_ohm=float(np.sqrt(np.mean((pred-z)**2))),J_logrho=j.tolist(),dlogrho=dlog.tolist(),
                condition_number=float(np.linalg.cond(j)),nfev=fitted.nfev,status=int(fitted.status),
                rho_definition='effective upper layer including tissues which FEM keeps separate; lower layer lung',
                A0_ml=None,A1_ml=None,TT_ohm=None,SV_status='no_compatible_TT_sphere_operator_in_two_layer_model'))
            for c,r in enumerate(records):
                out.append(dict(subject=sub,record_id=r['record_id'],model='two_layer_own_fit',h_mm=h,
                    rho_soft_ohm_m=rho[0],rho_lung_ohm_m=rho[1],Zb_observed_ohm=z[c],Zb_predicted_ohm=pred[c],
                    Jb_soft_logrho=j[c,0],Jb_lung_logrho=j[c,1],A0_ml=None,A1_ml=None,
                    rho_mapping_status='effective_upper_layer_not_identical_to_FEM_soft_background'))
            for k,p in enumerate(sig['phase_rr']):
                ph.append(dict(subject=sub,h_mm=h,phase_rr=p,dlogrho_soft=dlog[0,k],dlogrho_lung=dlog[1,k],
                    delta_rho_soft_ohm_m=rho[0]*np.expm1(dlog[0,k]),delta_rho_lung_ohm_m=rho[1]*np.expm1(dlog[1,k])))
            for job in [j for j in jobs if j['subject']==sub]:
                path=OUT/'fem'/(job['id']+'.json')
                if not path.exists():continue
                result=read(path);rho=np.array(result['fit']['rho_ohm_m']);pred,j=model.evaluate(rho[:2])
                for c,r in enumerate(records):
                    out.append(dict(subject=sub,record_id=r['record_id'],job_id=job['id'],model='two_layer_at_same_numeric_rho',h_mm=h,
                       rho_soft_ohm_m=rho[0],rho_lung_ohm_m=rho[1],Zb_observed_ohm=z[c],Zb_predicted_ohm=pred[c],
                       Jb_soft_logrho=j[c,0],Jb_lung_logrho=j[c,1],A0_ml=None,A1_ml=None,
                       rho_mapping_status='same_numeric_values_only; different_compartment_definitions_and_boundaries'))
    pd.DataFrame(out).to_csv(HERE/'two_layer_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(ph).to_csv(HERE/'two_layer_pulses.csv',index=False,encoding='utf-8-sig')
    write(OUT/'two_layer_comparison.json',dict(source=relative(ROOT/'Colab Notebooks/scorpion_v2/lateral_pilot.py'),
        source_sha256=sha(ROOT/'Colab Notebooks/scorpion_v2/lateral_pilot.py'),
        ranges=dict(rho_soft=[2,3],rho_lung=[2,12],h_nodes_mm=[20,60,120]),
        geometry=dict(A_M_N_B_relative_to_L=[-.5,-.25,.25,.5],contact_diameter_mm=5,radial_nodes=4,angular_nodes=16,image_terms=256),
        h_anatomical=False,uniform_disk_current=True,CEM_contact_impedance=False,results=details))
    print('Separate two-layer comparison:',len(out),'baseline rows')
if __name__=='__main__':main()
