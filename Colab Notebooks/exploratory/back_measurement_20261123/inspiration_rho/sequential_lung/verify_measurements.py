"""Read-only independent measurement audit for the sequential lung experiment.

python -B verify_measurements.py --archive <Scorp_19_11_26.zip> [--verify-bin] [--json]
NumPy only. Reuses the existing low-level TXT reader and optional complete
TXT/BIN verifier; imports neither inverse model nor MATLAB wrappers. No files
are written, including bytecode. Source paths are resolved relative to this file.

Checks all 16 back_arm BEI1 raw medians over the ORIGINAL 8000-sample windows,
not extended windows and not pulse-selected cycles. Compares independent reads
with pulse_levels, flat_fields, common_absolute FEM fields/calibrations and the
local FEM measurement manifest when available. ZIP/TXT header/COUNT checks are
performed by iter_exports. The BEI1/right-posterior link is a working assignment
from the described switching protocol plus ECG comparison (RESULTS_20261119.md,
lines 13--20), not an independently confirmed anatomical label in a packet.

common_absolute is a model calibration: ONE equal absolute rho for soft tissues
and fat fitted on Z60 at fixed lung rho=9.315252924705511 ohm m. It is not an
instrument gain calibration or independent estimation of two tissue properties.
The new sequential stage fixes this rho, uses Z100/Z140 with equal residual
weights in ohms, and reserves Z200 for prediction checking. This script verifies
the inputs, not the new optimizer or forward solution. Different sizes are
sequential observations. Holding out 200 is not a repeatability/physiology test;
it also transfers from the small mesh to an existing extended mesh.

100 kHz comes from TXT column labels; 1000 Hz is the working nominal sampling
rate supported by source settings and file-time checks, not calibrated oscillator
accuracy. --verify-bin reruns the existing all-25-export/all-11-column source
comparison including actual BIN settings and ZIP timestamp cross-check.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
INSPIRATION = HERE.parent
STUDY = INSPIRATION.parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(STUDY))
import numpy as np
from analyze_recordings_20261119 import ARCHIVE_SHA256, HEADER, iter_exports


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(r):
    return r['participant'], r['posture'], r['pair'], int(r['size_mm'])


def near(a, b, atol=1e-9):
    np.testing.assert_allclose(float(a), float(b), rtol=0, atol=atol)


def verify(archive, verify_bin=False):
    windows = {key(r): r for r in read(STUDY/'inspiration_windows_20261119.csv')}
    old = {key(r): r for r in read(STUDY/'pulse_levels_20261119.csv')
           if r['window']=='inspiration_candidate'}
    flat = {key(r): r for r in read(INSPIRATION/'flat_fields.csv') if r['model']=='joint_all'}
    fields = {key(r): r for r in read(INSPIRATION/'fem60_fields.csv') if r['scenario']=='common_absolute'}
    fits = {(r['participant'],r['posture']): r for r in read(INSPIRATION/'fem60_fits.csv')
            if r['scenario']=='common_absolute'}
    expected = {(u,p,'back_arm',s) for u in ('U1','U2') for p in ('seated','lying') for s in (60,100,140,200)}
    assert set(fields)==set(flat)==expected and len(fits)==4
    from verify_exports_20261119 import read_intervals
    intervals = {key(r): r for r in read_intervals(STUDY/'bin_intervals_20261119.csv')}
    private = ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/fem60/manifest.local.json'
    manifest = json.loads(private.read_text(encoding='utf-8')) if private.exists() else None
    if manifest:
        assert manifest['windows_sha256']==sha(STUDY/'inspiration_windows_20261119.csv')
        assert manifest['parser_sha256']==sha(STUDY/'analyze_recordings_20261119.py')
        local_obs = {key(r): r for r in manifest['observations']}
        assert set(local_obs)==expected
    assert HEADER[3]=='BEI1ohm_100kHz'
    measured=[];calibrations=[];old_errors=[];field_errors=[];flat_errors=[]
    for k,data in iter_exports(archive):
        if k not in expected:continue
        w=windows[k];f=fields[k];fit=fits[k[:2]];i=intervals[k]
        start,stop=float(w['start_s']),float(w['stop_s'])
        a,b=round(start*1000),round(stop*1000)
        assert stop-start==8 and b-a==8000 and 0<=a<b<=len(data)
        assert len(data)==i['samples'] and int(data[0,0])==i['first_count'] and int(data[-1,0])==i['last_count']
        z=data[a:b,3];median=float(np.median(z))
        pair_median=float(np.median(z.reshape(-1,2).mean(axis=1)))
        array_sha=hashlib.sha256(data.astype('<f8').tobytes()).hexdigest()
        near(median,old[k]['ch1_median_Z_ohm'],5.1e-7)
        near(median,f['measured_Z_ohm']);near(median,flat[k]['measured_Z_ohm'])
        near(pair_median,f['pair_mean_measured_Z_ohm'])
        near(start,f['own_observation_window_start_s']);near(stop,f['own_observation_window_stop_s'])
        near(start,flat[k]['start_s']);near(stop,flat[k]['stop_s'])
        near(float(f['predicted_Z_ohm'])-median,f['prediction_error_ohm'])
        assert f['placement']=='back_right' and f['pair']=='back_arm' and f['root_converged']=='True'
        assert int(f['frequency_hz'])==100000 and f['material_base']=='gabriel100_proxy'
        assert f['archive_sha256']==ARCHIVE_SHA256 and f['windows_sha256']==sha(STUDY/'inspiration_windows_20261119.csv')
        for name in ('rho_soft_ohm_m','rho_fat_ohm_m','rho_lung_ohm_m','rho_bone_ohm_m','rho_heart_ohm_m'):
            near(f[name],fit[name])
        near(f['rho_soft_ohm_m'],f['rho_fat_ohm_m'])
        near(f['rho_lung_ohm_m'],9.315252924705511)
        assert int(f['calibration_size_mm'])==60
        assert f['mesh_family']==('extended' if k[3]==200 else 'small')
        assert f['cross_mesh_from_calibration']==str(k[3]==200)
        if manifest:
            o=local_obs[k]
            near(median,o['measured_Z_ohm']);near(start,o['start_s']);near(stop,o['stop_s'])
            assert o['array_sha256']==array_sha and o['archive_sha256']==ARCHIVE_SHA256
            assert f['manifest_sha256']==sha(private)
        old_errors.append(abs(median-float(old[k]['ch1_median_Z_ohm'])))
        field_errors.append(abs(median-float(f['measured_Z_ohm'])))
        flat_errors.append(abs(median-float(flat[k]['measured_Z_ohm'])))
        measured.append(dict(participant=k[0],posture=k[1],pair=k[2],size_mm=k[3],channel='BEI1',
            start_s=start,stop_s=stop,window_samples=b-a,measured_Z_ohm=median,
            pair_mean_Z_ohm=pair_median,pair_mean_minus_raw_median_mohm=1000*(pair_median-median),
            window_evidence=w['interpretation'],record_samples=len(data),source_array_sha256=array_sha,
            source_bin_start_data_index=i['start_data_index'],source_bin_end_data_index_exclusive=i['end_data_index_exclusive'],
            sequential_role={60:'fixed_wall_calibration_at_reference_lung',100:'lung_fit',140:'lung_fit',200:'held_size_prediction'}[k[3]]))
        if k[3]==60:
            near(median,fit['measured_Z60_ohm']);near(pair_median,fit['pair_mean_Z60_ohm'])
            near(start,fit['calibration_window_start_s']);near(stop,fit['calibration_window_stop_s'])
            near(f['predicted_Z_ohm'],median+float(fit['root_residual_ohm']))
            assert abs(float(fit['root_residual_ohm']))<float(fit['root_tolerance_ohm'])
            assert fit['source_array_sha256']==array_sha
            calibrations.append(dict(participant=k[0],posture=k[1],rho_common_ohm_m=float(fit['rho_soft_ohm_m']),
                fixed_reference_lung_ohm_m=float(fit['rho_lung_ohm_m']),root_residual_ohm=float(fit['root_residual_ohm'])))
    assert len(measured)==16 and len(calibrations)==4
    bin_result=None
    if verify_bin:
        from verify_exports_20261119 import verify as verify_binary
        bin_result=verify_binary(archive,read_intervals(STUDY/'bin_intervals_20261119.csv'))
    sources=[STUDY/'inspiration_windows_20261119.csv',STUDY/'pulse_levels_20261119.csv',
        STUDY/'analyze_recordings_20261119.py',STUDY/'verify_exports_20261119.py',STUDY/'bin_intervals_20261119.csv',
        INSPIRATION/'fem60_fits.csv',INSPIRATION/'fem60_fields.csv',INSPIRATION/'flat_fields.csv']
    return dict(status='PASS',observations=measured,common_absolute_calibrations=calibrations,
        max_abs_delta_vs_fem60_fields_ohm=max(field_errors),max_abs_delta_vs_flat_fields_ohm=max(flat_errors),
        max_abs_delta_vs_rounded_pulse_levels_ohm=max(old_errors),
        local_FEM_measurement_manifest_verified=manifest is not None,
        frequency_hz=100000,nominal_fs_hz=1000,bin_verification=bin_result,
        right_BEI1_assignment='protocol_plus_ECG_comparison_working_assignment',
        new_lung_optimizer_verified=False,holdout_200_not_used_for_parameter_selection='experiment_contract_not_optimizer_audit',
        physiological_validation=False,archive_sha256=ARCHIVE_SHA256,
        source_sha256={str(p.relative_to(STUDY)):sha(p) for p in sources})


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--verify-bin',action='store_true')
    parser.add_argument('--json',action='store_true',help='Full aggregate report on stdout; no raw data or private source names')
    args=parser.parse_args();r=verify(args.archive,args.verify_bin)
    if args.json:print(json.dumps(r,ensure_ascii=False,indent=2));return
    print('PASS: 16 original8 BEI1 observations, 4 common_absolute calibrations; no files written.')
    print('participant posture size_mm window_s median_ohm pairmean_minus_median_mohm')
    for x in r['observations']:
        print(x['participant'],x['posture'],x['size_mm'],f"[{x['start_s']:g},{x['stop_s']:g})",
              f"{x['measured_Z_ohm']:.9f}",f"{x['pair_mean_minus_raw_median_mohm']:.9f}")
    for x in r['common_absolute_calibrations']:print('common_absolute',x)
    for k in ('max_abs_delta_vs_fem60_fields_ohm','max_abs_delta_vs_flat_fields_ohm',
              'max_abs_delta_vs_rounded_pulse_levels_ohm','local_FEM_measurement_manifest_verified'):
        print(k,r[k])
    if r['bin_verification']:print('BIN verification',json.dumps(r['bin_verification'],ensure_ascii=False))
    print('200: held SIZE prediction, sequential record, extended mesh; not a repeat or physiological validation.')
    print('BEI1/right posterior: protocol_plus_ECG_comparison_working_assignment, not an encoded or independently confirmed side label.')
    print('1000 Hz nominal; no oscillator calibration. Original8 breathing labels remain candidates.')


if __name__=='__main__':main()
