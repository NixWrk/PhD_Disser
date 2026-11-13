"""Measured lateral signals: unchanged primary packs plus separate cross records."""
import csv
import sys
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,PIPE,HERE,WORK,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/scorpion_v2'))
from lateral_pilot import DiskModel,candidate_windows
from scorpion_qc import bei_filter,pair_match
sys.path.insert(0,str(PIPE/'tools'))
from scorpion_pulse_resistivity import cycle_data

SERIES={'bmstu':'МГТУ / реокардиомонитор','scorpion':'Scorpion'}
PEOPLE={'nik':'Ник','georg':'Георгий'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})


def collect():
    paths=[PIPE/'output/exploratory/bmstu_pulse_20261107/inputs/pulse.local.json',
           PIPE/'output/exploratory/scorpion_pulse_20261108/inputs/pulse.local.json']
    b,s=map(read,paths);records=[]
    for subject in b['subjects']:
        for r in subject['records']:
            waves=np.asarray([c['centered_native_mohm'] for c in r['cycles']])*1e-3
            records.append(dict(series='bmstu',subject=subject['subject_alias'],id=r['record_id'],size_mm=r['size_mm'],
                variant='боковая',cross=False,channel=2,Z0_ohm=r['Z0_ohm'],rho_CT=r['rho0_ohm_m'],
                CT_factor=r['rho0_ohm_m']/r['dZ_dlogrho_ohm'],waves=waves.tolist(),
                phase_rr=b['phase_rr'],amplitudes_Z=np.ptp(waves,axis=1).tolist(),
                n_cycles=len(waves),qrs_F1=None,pulse_status='primary_pack_QC_not_independent_validation',
                source_sha256=r['source_sha256']))
    for r in s['records']:
        if r['subject_alias'] not in PEOPLE:continue
        waves=np.asarray([c['centered_Z_ohm'] for c in r['cycles']])
        records.append(dict(series='scorpion',subject=r['subject_alias'],id=r['record_id'],size_mm=r['size_mm'],
            variant='ТТРКГ '+r['ttrkg_variant'],cross=False,channel=r['channel'],Z0_ohm=r['Z_ohm'],
            rho_CT=r['rho0_ohm_m'],CT_factor=r['rho0_ohm_m']/r['dZ_dlogrho_ohm'],
            waves=waves.tolist(),phase_rr=s['phase_rr'],amplitudes_Z=np.ptp(waves,axis=1).tolist(),
            n_cycles=len(waves),qrs_F1=r['in_window_QRS_pair_match']['F1'],
            pulse_status='pending_manual_review',source_sha256=r['source_sha256'],fs_hz=r['fs_hz']))
    summarypath=ROOT/'Experiments/scorpion_v2_georg/derived/scorpion_review/summary.local.json'
    annpath=ROOT/'Experiments/scorpion_v2_georg/annotations/scorpion_review/annotations_candidates.local.json'
    samplingpath=ROOT/'Experiments/scorpion_v2_georg/derived/scorpion_bin_review/working_sampling_rates.local.json'
    summary,annotations=read(summarypath),read(annpath);paths += [summarypath,annpath,samplingpath]
    rates={r['record_id']:r for r in read(samplingpath)['records']}
    for existing in records:
        if existing['series']=='scorpion' and existing['subject']=='georg':
            assert rates[existing['id']]['working_sample_rate_hz']==1000
    for rid,size in [('SCV2-G-005',140),('SCV2-G-006',140),('SCV2-G-011',60)]:
        fs=rates[rid]['working_sample_rate_hz'];cross=rid!='SCV2-G-005'
        r=next(r for r in summary['records'] if r['record_id']==rid and r['fs_hz_scenario']==fs)
        ann=next(a for a in annotations['records'] if a['record_id']==rid and a['fs_hz_scenario']==fs)
        assert r['source_sha256']==ann['source_sha256']
        source=ROOT/'Experiments/scorpion_v2_georg'/r['source_relative_path']
        assert sha(source)==r['source_sha256'];paths.append(source)
        cache=summarypath.parent/(r['key']+'.npz');paths.append(cache);arrays=np.load(cache)
        bounds=candidate_windows(ann['breathing'],fs,r['rows'])['inhale'];start,end=bounds
        peaks=[arrays[f'qrs_samples_{c}'] for c in (1,2)]
        match=pair_match(*[v[(v>=start)&(v<end)] for v in peaks],fs)
        for ch,axis in ([(1,'горизонтальная'),(2,'вертикальная')] if cross else [(2,'вертикальная')]):
            raw=arrays[f'bei_raw_{ch}'];pulse=arrays[f'bei_pulse_band_{ch}']
            assert np.max(abs(bei_filter(raw,fs)[2]-pulse))<1e-9
            reference=r['selected_ecg_channel_candidate']
            if reference is None:cycles=[];rejected=[]
            else:cycles,rejected,_=cycle_data(pulse,raw,peaks[reference-1],bounds,fs)
            waves=np.asarray([c['centered_Z_ohm'] for c in cycles])
            records.append(dict(series='scorpion',subject='georg',id=rid+f'_ch{ch}',size_mm=size,
                variant=('крест · '+axis) if cross else 'вертикальная · ТТРКГ 1×4',cross=cross,channel=ch,Z0_ohm=float(np.median(raw[start:end])),
                rho_CT=None,CT_factor=None,waves=waves.tolist(),phase_rr=s['phase_rr'],
                amplitudes_Z=np.ptp(waves,axis=1).tolist() if len(waves) else [],n_cycles=len(waves),
                qrs_F1=match['F1'],pulse_status='no_usable_QRS' if reference is None else ('pending_manual_review' if len(cycles)>=3 else 'no_complete_QC_ensemble'),
                window_samples=bounds,raw_window_pulse_ohm=pulse[start:end:5].tolist(),
                time_s=(np.arange(start,end,5)/fs).tolist(),source_sha256=r['source_sha256'],fs_hz=fs,
                sampling_status=rates[rid]['status'],n_excluded=len(rejected)))
    nik_summary_path=ROOT/'Experiments/scorpion_20261022/derived/exploratory/session_3340/summary.local.json'
    nik_summary=read(nik_summary_path);paths.append(nik_summary_path)
    for rid in ['SCV2-N-003','SCV2-N-008']:
        r=next(r for r in nik_summary['records'] if r['record_id']==rid);fs=r['fs'];ch=r['physical_channel_roles']['lateral']
        source=ROOT/'Experiments/scorpion_20261022'/r['source_relative_path'];assert sha(source)==r['source_sha256'];paths.append(source)
        cache=nik_summary_path.parent/(rid+'.local.npz');assert sha(cache)==r['arrays_sha256'];paths.append(cache);arrays=np.load(cache)
        start,end=r['windows']['inhale'];raw=arrays[f'raw_{ch}'];pulse=arrays[f'pulse_{ch}'];peaks=[arrays[f'qrs_{c}'] for c in [1,2]]
        assert np.max(abs(bei_filter(raw,fs)[2]-pulse))<1e-9
        cycles,rejected,_=cycle_data(pulse,raw,peaks[r['ecg_reference']-1],(start,end),fs)
        waves=np.asarray([c['centered_Z_ohm'] for c in cycles]);match=pair_match(*[v[(v>=start)&(v<end)] for v in peaks],fs)
        records.append(dict(series='scorpion',subject='nik',id=rid,size_mm=r['context']['lateral_size_mm'],
            variant='Только боковая' if rid.endswith('003') else 'Боковая при пробе взаимности ТТРКГ',cross=False,channel=ch,
            Z0_ohm=float(np.median(raw[start:end])),rho_CT=None,CT_factor=None,waves=waves.tolist(),phase_rr=s['phase_rr'],
            amplitudes_Z=np.ptp(waves,axis=1).tolist(),n_cycles=len(waves),qrs_F1=match['F1'],pulse_status='pending_manual_review',
            source_sha256=r['source_sha256'],fs_hz=fs,n_excluded=len(rejected),extra_control_record=True))
    sizes=sorted({r['size_mm'] for r in records});model=DiskModel(sizes,40,radial=4,angular=16,terms=16)
    K=dict(zip(sizes,model.evaluate([1,1])[0]))
    for r in records:
        r['flat_factor']=float(1/K[r['size_mm']]);r['rho_flat']=r['Z0_ohm']*r['flat_factor']
        for tag,factor in [('CT',r['CT_factor']),('flat',r['flat_factor'])]:
            r['pulse_'+tag]=((np.quantile(r['amplitudes_Z'],[.25,.5,.75])*factor).tolist()
                            if factor is not None and r['n_cycles'] else None)
    write(WORK/'observed.local.json',dict(records=records,sources=[dict(path=str(p),sha256=sha(p)) for p in paths],
        producer_sha256=sha(__file__),definitions=dict(flat='homogeneous halfspace; finite 5 mm disks; own source',
            CT='homogeneous own CT; fixed finite CEM; inherited primary calculation',
            pulse='median of per-cycle peak-to-peak amplitudes; Q25/Q75 are cycle spread, not confidence limits'),
        supersedes=str(WORK/'initial_timebase_diagnostic/observed.local.json'),
        corrected_sampling_rule='Georg 005/006: 400 Hz; other records: 1000 Hz; existing BIN-based working profile',
        missing=dict(bmstu_nik_100='source duplicate of 90 mm',scorpion_nik_cross='not recorded in this session',
            scorpion_georg_cross_CT='no prepared cross-specific CT/CEM operator',
            scorpion_georg_cross60_pulse='no usable QRS reference; filtered time series retained')))
    return records


def draw(records):
    table=[];waves_table=[]
    for r in records:
        row={k:r[k] for k in ['series','subject','id','size_mm','variant','cross','channel','Z0_ohm','rho_CT','rho_flat','n_cycles','qrs_F1','pulse_status']}
        row['fs_hz']=r.get('fs_hz')
        for tag in ['CT','flat']:
            for i,q in enumerate(['q25','median','q75']):row[f'delta_rho_{tag}_{q}']=r['pulse_'+tag][i] if r['pulse_'+tag] else None
        table.append(row)
        if r['n_cycles']:
            waves=np.asarray(r['waves']);q=np.quantile(waves,[.25,.5,.75],axis=0)
            for i,t in enumerate(r['phase_rr']):waves_table.append(dict(series=r['series'],subject=r['subject'],id=r['id'],phase_RR=t,
                median_delta_Z_ohm=q[1,i],q25_delta_Z_ohm=q[0,i],q75_delta_Z_ohm=q[2,i],
                median_delta_rho_flat=q[1,i]*r['flat_factor'],median_delta_rho_CT=q[1,i]*r['CT_factor'] if r['CT_factor'] else None))
    for name,rows in [('apparent_values.csv',table),('pulse_ensemble_values.csv',waves_table)]:
        with (HERE/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for series in SERIES:
        for subject in PEOPLE:
            rr=[r for r in records if r['series']==series and r['subject']==subject]
            fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
            for variant in dict.fromkeys(r['variant'] for r in rr):
                group=sorted([r for r in rr if r['variant']==variant],key=lambda r:r['size_mm']);cross=group[0]['cross']
                for col,tag in enumerate(['CT','flat']):
                    valid=[r for r in group if r['rho_'+tag] is not None]
                    axes[0,col].plot([r['size_mm'] for r in valid],[r['rho_'+tag] for r in valid],
                        marker='X' if cross else 'o',ls='--' if cross else '-',label=variant)
                    valid=[r for r in group if r['pulse_'+tag] is not None]
                    if valid:
                        vals=np.array([r['pulse_'+tag] for r in valid]);axes[1,col].errorbar([r['size_mm'] for r in valid],vals[:,1],
                            yerr=np.array([vals[:,1]-vals[:,0],vals[:,2]-vals[:,1]]),marker='X' if cross else 'o',
                            ls='--' if cross else '-',capsize=3,label=variant)
            for col,title in enumerate(['Однородная индивидуальная КТ / CEM','Однородное полупространство / диски 5 мм']):
                axes[0,col].set_title(title,fontsize=11);axes[0,col].set_ylabel('Кажущееся ρ, Ом·м')
                axes[1,col].set_ylabel('Пульсовой размах кажущегося Δρ, Ом·м');axes[1,col].set_xlabel('Размер сборки, мм')
            for ax in axes.flat:ax.grid(alpha=.2);ax.set_xticks(range(50,141,10))
            handles,labels=axes[0,1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
            note='Предварительные окна вдоха; разметка Scorpion не принята вручную.' if series=='scorpion' else '50 мм показаны дополнительно.'
            if series=='bmstu' and subject=='nik':note+=' 100 мм исключены как дубликат 90 мм.'
            if subject=='georg' and series=='scorpion':note+=' Крест 60 мм: пульсовая оценка отсутствует из-за ЭКГ.'
            fig.suptitle(PEOPLE[subject]+' · '+SERIES[series]+'\n'+note,fontsize=11)
            fig.tight_layout(rect=[0,.10,1,.91]);fig.savefig(HERE/f'{series}_{subject}_apparent.png',dpi=170);plt.close(fig)
            regular=sorted([r for r in rr if not r['cross']],key=lambda r:(r['size_mm'],r['variant']))
            ncols=3;nrows=int(np.ceil(len(regular)/ncols));fig,axes=plt.subplots(nrows,ncols,figsize=(12,3.2*nrows),squeeze=False)
            for ax,r in zip(axes.flat,regular):
                waves=np.asarray(r['waves'])*1000;t=r['phase_rr'];q=np.quantile(waves,[.25,.5,.75],axis=0)
                ax.plot(t,waves.T,color='#abc1d4',alpha=.28,lw=.55);ax.fill_between(t,q[0],q[2],color='#6599c0',alpha=.25)
                ax.plot(t,q[1],color='#154c76',lw=1.5);ax.grid(alpha=.2)
                title=textwrap.fill(f"{r['size_mm']} мм · {r['variant']} · n={r['n_cycles']}",width=38)
                if r['qrs_F1'] is not None and r['qrs_F1']<.65:title+='\nЭКГ: низкое согласие'
                ax.set_title(title,fontsize=9)
                ax.set(xlabel='Фаза RR',ylabel='ΔZ, мОм')
            for ax in list(axes.flat)[len(regular):]:ax.set_visible(False)
            fig.suptitle(PEOPLE[subject]+' · '+SERIES[series]+' · пульсовые сигналы\nТонкие линии — циклы; толстая — медиана; полоса — Q25–Q75',fontsize=12)
            fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(HERE/f'{series}_{subject}_pulse_waves.png',dpi=170);plt.close(fig)
    rr=[r for r in records if r['cross']];fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,r in zip(axes.flat,rr):
        ax.plot(r['time_s'],np.asarray(r['raw_window_pulse_ohm'])*1000,lw=.8)
        ax.set(title=f"Крест {r['size_mm']} мм · {r['variant'].split(' · ')[1]}",xlabel='Время записи, с',ylabel='Пульсовая полоса ΔZ, мОм');ax.grid(alpha=.2)
    fig.suptitle('Георгий · Scorpion · крестовые сборки\nПрименена прежняя поправка: 140 мм — 400 Гц; 60 мм — 1000 Гц, опорная ЭКГ непригодна',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.89]);fig.savefig(HERE/'scorpion_georg_cross_pulses.png',dpi=170);plt.close(fig)
    available=[r for r in rr if r['n_cycles']]
    fig,axes=plt.subplots(1,len(available),figsize=(12,4),squeeze=False)
    for ax,r in zip(axes.flat,available):
        waves=np.asarray(r['waves'])*1000;t=r['phase_rr'];q=np.quantile(waves,[.25,.5,.75],axis=0)
        ax.plot(t,waves.T,color='#abc1d4',alpha=.35,lw=.65);ax.fill_between(t,q[0],q[2],color='#6599c0',alpha=.25)
        ax.plot(t,q[1],color='#154c76',lw=1.5);ax.grid(alpha=.2)
        ax.set(title=f"Крест {r['size_mm']} мм · {r['variant'].split(' · ')[1]} · n={r['n_cycles']}",xlabel='Фаза RR',ylabel='ΔZ, мОм')
    fig.suptitle('Георгий · Scorpion · пульсовые циклы крестовых сборок\n400 Гц; кандидатная разметка. Тонкие линии — циклы; толстая — медиана; полоса — Q25–Q75',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.82]);fig.savefig(HERE/'scorpion_georg_cross_ensembles.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    data=collect();draw(data);print('observed records',len(data),flush=True)
