"""Show the effect of the already documented 005/006 sampling-rate correction."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from observed import ROOT,HERE,WORK,read,write,sha,candidate_windows,cycle_data,DiskModel,pair_match


def run():
    summarypath=ROOT/'Experiments/scorpion_v2_georg/derived/scorpion_review/summary.local.json'
    annpath=ROOT/'Experiments/scorpion_v2_georg/annotations/scorpion_review/annotations_candidates.local.json'
    ratepath=ROOT/'Experiments/scorpion_v2_georg/derived/scorpion_bin_review/working_sampling_rates.local.json'
    rates={r['record_id']:r['working_sample_rate_hz'] for r in read(ratepath)['records']}
    summary=read(summarypath);annotations=read(annpath);rows=[];results=[];sources=[summarypath,annpath,ratepath]
    for rid,size in [('SCV2-G-006',140),('SCV2-G-011',60)]:
        factor=1/DiskModel([size],40,radial=4,angular=16,terms=16).evaluate([1,1])[0][0]
        for fs in [1000,400]:
            r=next((r for r in summary['records'] if r['record_id']==rid and r['fs_hz_scenario']==fs),None)
            if r is None:continue
            a=next(a for a in annotations['records'] if a['record_id']==rid and a['fs_hz_scenario']==fs)
            file=summarypath.parent/(r['key']+'.npz');sources.append(file);arrays=np.load(file)
            bounds=candidate_windows(a['breathing'],fs,r['rows']).get('inhale');assert bounds
            start,end=bounds;peaks=[arrays[f'qrs_samples_{i}'] for i in [1,2]]
            match=pair_match(*[p[(p>=start)&(p<end)] for p in peaks],fs)
            for ch in [1,2]:
                pulse,raw=arrays[f'bei_pulse_band_{ch}'],arrays[f'bei_raw_{ch}'];ref=r['selected_ecg_channel_candidate']
                cycles,rejected,_=cycle_data(pulse,raw,peaks[ref-1],bounds,fs) if ref else ([],[],[])
                waves=np.array([c['centered_Z_ohm'] for c in cycles]);valid=len(cycles)>=3
                amplitude=float(np.median(np.ptp(waves,axis=1))*factor) if valid else None
                row=dict(record_id=rid,size_mm=size,channel=ch,fs_hz=fs,start_s=start/fs,end_s=end/fs,
                    Z0_ohm=float(np.median(raw[start:end])),rho_apparent_flat=float(np.median(raw[start:end])*factor),
                    pulse_delta_rho_flat=amplitude,n_cycles=len(cycles),qrs_F1=match['F1'],
                    status='conditional_timebase_and_candidate_QRS' if valid else 'no_usable_QC_ensemble',
                    reference_ECG_channel=ref,current_working_rate=fs==rates[rid])
                rows.append(row);results.append(dict(**row,waves_ohm=waves.tolist(),rejected=rejected,
                    time_s=(np.arange(start,end,4)/fs).tolist(),filtered_ohm=pulse[start:end:4].tolist()))
    with (HERE/'cross_timebase_scenarios.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(WORK/'cross_timebase.local.json',dict(results=results,sources=[dict(path=str(p),sha256=sha(p)) for p in sources],
        producer_sha256=sha(__file__),working_rate_from_existing_BIN_profile=True))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    fig,axes=plt.subplots(4,2,figsize=(12,10))
    for row,(rid,ch) in enumerate([(rid,ch) for rid in ['SCV2-G-006','SCV2-G-011'] for ch in [1,2]]):
        for col,fs in enumerate([1000,400]):
            r=next((r for r in results if r['record_id']==rid and r['channel']==ch and r['fs_hz']==fs),None);ax=axes[row,col]
            if r is None:
                ax.axis('off');ax.text(.5,.5,'Для этой записи в исходном разборе\nсценарий 400 Гц отсутствует',ha='center',va='center',transform=ax.transAxes);continue
            ax.plot(r['time_s'],np.array(r['filtered_ohm'])*1000,lw=.8);ax.grid(alpha=.2)
            ax.set_title(f"{r['size_mm']} мм · {'горизонтальная' if ch==1 else 'вертикальная'} · {fs} Гц · циклов {r['n_cycles']}"+(' · принятая шкала' if r['current_working_rate'] else ' · ошибочная шкала'),fontsize=9)
            ax.set(xlabel='Время при данной частоте, с',ylabel='Пульсовая полоса, мОм')
    fig.suptitle('Георгий · крестовые записи Scorpion · влияние поправки частоты отсчётов\nДля записи 006 используются 400 Гц по прежнему разбору BIN; для записи 011 — 1000 Гц',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.93]);fig.savefig(HERE/'cross_timebase_comparison.png',dpi=170);plt.close(fig)
    print(rows,flush=True)


if __name__=='__main__':run()
