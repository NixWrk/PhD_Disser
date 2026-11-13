"""Export posterior 160/180/200 mm responses with hashes and 140 mm bridge."""
import csv,json
import numpy as np
from pathlib import Path
from prepare import WORK,read,sha

P=Path(__file__).resolve().parent
ORDER=['soft_background','lung','bone','heart','fat']
FIELDS=['subject','placement','size_mm','tissue','rho_ohm_m','Z_ohm','J_logrho_ohm','dZ_drho_per_m','absolute_J_share_pct']

def main():
    rows=[];checks=[];bridges=[];receipts=[]
    for subject in ['nik','georg']:
        folder=WORK/subject/'extended_fresh_20261113'
        plan=read(folder/'plan.local.json');qc=read(folder/'contact_qc.local.json')
        assert qc['passed'] and read(folder/'complete.local.json')['completed']
        result=read(folder/'base.local.json');assert len(result['rows'])==8
        parent=read(plan['extension_parent_plan'])
        old=read(Path(parent['work'])/'base.local.json')
        for row in result['rows']:
            assert row['plan_sha256']==sha(folder/'plan.local.json')
            assert row['qc']['system_relative_residual']<1e-10
            assert row['qc']['reciprocity_ohm']<1e-8
            rho=np.array(row['rho_ohm_m']);j=np.array(row['J_logrho_ohm']);share=100*abs(j)/abs(j).sum()
            assert np.isfinite(j).all() and np.isfinite(row['Z_ohm'])
            if row['size_mm']==140:
                original=next(r for r in old['rows'] if r['id']==row['id'])
                before=np.array(original['J_logrho_ohm']);oldshare=100*abs(before)/abs(before).sum()
                bridges.append(dict(subject=subject,side=row['side'],Z_old_ohm=original['Z_ohm'],Z_new_ohm=row['Z_ohm'],
                    Z_relative_change_pct=100*(row['Z_ohm']/original['Z_ohm']-1),J_old_ohm=before.tolist(),J_new_ohm=j.tolist(),
                    lung_share_old_pct=oldshare[1],lung_share_new_pct=share[1],max_share_difference_percentage_points=float(max(abs(share-oldshare)))))
                continue
            for i,tissue in enumerate(ORDER):
                rows.append(dict(zip(FIELDS,[subject,'back_'+row['side'],row['size_mm'],tissue,rho[i],row['Z_ohm'],j[i],j[i]/rho[i],share[i]])))
        checks.append(dict(subject=subject,contact_qc=qc,assembly_qc=read(folder/'assembly_qc.local.json'),
                           refinement_history=plan['refinement_history'],solver_results=result))
        receipts.append(dict(subject=subject,plan=plan,plan_sha256=sha(folder/'plan.local.json'),
                             base_sha256=sha(folder/'base.local.json'),contact_qc_sha256=sha(folder/'contact_qc.local.json')))
    with (P/'extended_sensitivity.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    assert len(rows)==60
    (P/'extended_verification.json').write_text(json.dumps(dict(rows=len(rows),bridge_140=bridges,checks=checks,provenance=receipts,
        status='exploratory_forward_calculation_not_independent_validation',source_sha256=sha(__file__)),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(bridges,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
