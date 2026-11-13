"""Expose tissue-specific numerical errors and representative pair diagnostics."""
import numpy as np
from prepare import HERE,WORK,read,MATERIALS
from compare import SUBDIRS,csvfile,summary


def run():
    numerical=[];pairs=[];common=[];attribution=[]
    for subject,sub in SUBDIRS.items():
        control=read(WORK/subject/sub/'numerical_controls.local.json')
        for kind in ['quadrature','lateral_original_vs_refined_bulk']:
            for row in control[kind]:
                before=np.asarray(row['J_q4096_ohm'] if kind=='quadrature' else row['J_original_mesh_ohm'])
                after=np.asarray(row['J_q1024_ohm'] if kind=='quadrature' else row['J_refined_mesh_ohm'])
                for k,tissue in enumerate(MATERIALS):
                    numerical.append(dict(subject=subject,control=kind,id=row.get('id','lateral'),
                        size_mm=row['size_mm'],tissue=tissue,J_reference_ohm=before[k],J_test_ohm=after[k],
                        absolute_difference_ohm=abs(after[k]-before[k]),
                        relative_difference=abs(after[k]-before[k])/abs(before[k]) if before[k]!=0 else None))
        for side in ['right','left']:
            r=read(WORK/f'{subject}_{side}.local.json')
            for h in sorted(set([r['geometrical_proxy']['median_mm'],r['best_h_mm']])):
                full=next(v for v in r['rows'] if v['h_mm']==h)
                for k,tissue in enumerate(MATERIALS):
                    attribution.append(dict(subject=subject,side=side,h_mm=h,tissue=tissue,
                        true_delta_rho_ohm_m=full['true_pulse_delta_rho'][k],B_lung=full['B'][1][k],
                        attributed_lung_delta_rho_ohm_m=full['B'][1][k]*full['true_pulse_delta_rho'][k],
                        unconstrained_local_sensitivity_at_boundary=full['unconstrained_local_sensitivity_at_boundary']))
                pp=[v for v in r['pairs'] if v['h_mm']==h]
                for rule,v in [('extreme_sizes',next(v for v in pp if v['sizes_mm']==[50,140])),
                               ('minimum_unused_size_RMSE',min(pp,key=lambda v:v['heldout_rmse_ohm']))]:
                    item=summary(r,v);item.update(pair_rule=rule,small_mm=v['sizes_mm'][0],large_mm=v['sizes_mm'][1],
                        unused_sizes_RMSE_ohm=v['heldout_rmse_ohm'],
                        h_selected_using_all_signals=h==r['best_h_mm'])
                    pairs.append(item)
            if r['common_sizes_with_historical_lateral']:
                for v in r['common_sizes_with_historical_lateral']['rows']:
                    item=summary(r,v);item.update(size_count=9,L100_omitted=True);common.append(item)
    csvfile('numerical_tissue_checks.csv',numerical)
    csvfile('representative_pairs.csv',pairs);csvfile('nik_common_nine_sizes.csv',common)
    csvfile('pulse_attribution.csv',attribution)
    print('Detailed numerical checks',len(numerical),'pair summaries',len(pairs),flush=True)


if __name__=='__main__':run()
