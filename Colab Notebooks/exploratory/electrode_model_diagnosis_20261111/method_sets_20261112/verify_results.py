"""Check published per-size estimates against the saved full operator and signals."""
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from compute import HERE, ROOT, WORK, LOCAL, GROUPS, read, write, sha
from sequential_by_size import OUT, setup, METHODS


def csvread(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    data=csvread('lung_from60_by_size.csv');waves=csvread('lung_from60_waveforms.csv')
    local=read(OUT/'checked.local.json')['results']
    key=lambda r:(r['series'],r['subject'],r['method'],int(r['size_mm']))
    lookup={key(r):r for r in data};detail={key(r):r for r in local}
    assert len(data)==len(lookup)==len(detail)==84
    expected_samples=0
    checks=0;max_wave_error=0.;max_derivative_error=0.;source_files=set()
    for series,subject in GROUPS:
        planfile,p,op,model,r60,h=setup(series,subject)
        group_cases=4*sum(L>60 for L in p['sizes_mm'])
        assert len([r for r in data if (r['series'],r['subject'])==(series,subject)])==group_cases
        expected_samples+=group_cases*len(p['phase_rr'])
        candidate=read(OUT/series/subject/'candidates.local.json')
        for source in candidate['sources']:
            assert sha(source['path'])==source['sha256'];source_files.add(source['path'])
        for L in p['sizes_mm']:
            if L<=60:continue
            i=p['sizes_mm'].index(L);i60=p['sizes_mm'].index(60)
            measured=float(p['measured_Z_ohm'][i]);pulse=np.array(p['median_pulse_ohm'])
            for method in METHODS:
                k=(series,subject,method,L);r=lookup[k];d=detail[k]
                conv=r['rho60_conversion'];rho=np.array(d['rho_all'])
                assert r['source_record_id']==p['record_sources'][i]['record_id']
                assert r['rho60_source_id']==r60['id']
                assert float(r['rho_soft_from60_ohm_m'])==r60['rho_'+conv]
                assert float(r['rho_lung_ohm_m'])==rho[1]
                if 'FEM' in method:
                    source=d['full_source'];assert sha(source['path'])==source['sha256']
                    full=read(source['path']);source_files.add(source['path'])
                    np.testing.assert_allclose(rho,full['rho_ohm_m'],rtol=0,atol=1e-12)
                    row=full['rows'][0] if isinstance(full['rows'],list) else full['rows']
                    assert row['size_mm']==L
                    z=float(row['Z_ohm']);J=np.array(row['J_logrho_ohm'])
                else:
                    zz,jj=model.evaluate(rho);z=float(zz[i]);J=jj[i]
                    for t in [0,1]:
                        plus=rho.copy();minus=rho.copy();plus[t]*=np.exp(1e-4);minus[t]*=np.exp(-1e-4)
                        fd=(model.evaluate(plus)[0][i]-model.evaluate(minus)[0][i])/(2e-4)
                        np.testing.assert_allclose(fd,J[t],rtol=5e-5,atol=2e-7)
                        max_derivative_error=max(max_derivative_error,abs(fd-J[t]))
                D=J/rho;ds=D[0]+(D[4] if 'fat_merged' in method else 0);dl=D[1]
                np.testing.assert_allclose([float(r['predicted_Z_ohm']),float(r['residual_ohm']),float(r['sensitivity_to_first_per_m']),float(r['sensitivity_to_lung_per_m'])],
                    [z,z-measured,ds,dl],rtol=1e-12,atol=1e-12)
                sw=pulse[i60]*r60[conv+'_factor'];lw=np.array(d['lung_curve'])
                np.testing.assert_allclose(d['soft_curve'],sw,rtol=0,atol=1e-12)
                error=float(np.max(np.abs(ds*sw+dl*lw-pulse[i])))
                max_wave_error=max(max_wave_error,error);assert error<1e-12
                published=[w for w in waves if key(w)==k]
                np.testing.assert_allclose([float(w['phase_RR']) for w in published],p['phase_rr'],rtol=0,atol=1e-14)
                np.testing.assert_allclose([float(w['delta_lung_ohm_m']) for w in published],lw,rtol=0,atol=1e-12)
                np.testing.assert_allclose(float(r['delta_lung_p2p_ohm_m']),np.ptp(lw),rtol=1e-12)
                np.testing.assert_allclose(float(r['soft_error_to_lung_gain']),-ds/dl,rtol=1e-12)
                assert float(r['scaled_projected_gradient'])<.003
                checks+=1
    assert sum(r['boundary']=='True' for r in data)==62
    assert len(waves)==expected_samples
    assert sum(r['in_RFBR_baseline_envelope']=='True' and r['boundary']=='False' for r in data)==11
    assert sum(int(r['refinement_iterations']) for r in data)==8
    report=dict(cases_checked=checks,curves_checked=84,curve_samples_checked=len(waves),
        source_hashes_checked=len(source_files),full_CEM_baseline_and_derivative_states=42,
        flat_log_derivatives_checked_by_central_difference=84,
        max_flat_derivative_absolute_error_ohm=max_derivative_error,
        max_reconstructed_pulse_error_ohm=max_wave_error,
        max_abs_Z_residual_interior_ohm=max(abs(float(r['residual_ohm'])) for r in data if r['boundary']=='False'),
        maximum_scaled_projected_gradient=max(float(r['scaled_projected_gradient']) for r in data),
        original_observed_sha256=sha(WORK/'observed.local.json'),
        physiological_validation=False,direct_FEM_pulse_extrema_checked=False,
        respiratory_annotations_changed=False,cross_FEM_computed=False)
    write(HERE/'results_verification.json',report);print(report,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main()
