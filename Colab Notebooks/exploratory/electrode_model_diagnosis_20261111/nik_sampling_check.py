"""Audit Nik's Scorpion timebase and pulse repeatability without tissue inversion."""
import base64
import csv
import html
import json
import sys
from pathlib import Path
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from common import ROOT, HERE, WORK, read, sha, write

sys.path.insert(0,str(ROOT/'Colab Notebooks/scorpion_v2'))
sys.path.insert(0,str(ROOT/'MATLAB_TRKG4_real_subjects/tools'))
from audit_scorpion_session import load_txt
from scorpion_qc import ecg_filter, bei_filter, qrs_candidates, pair_match
from session_20261022 import confirmed_sampling, suppress_close_candidates
from scorpion_pulse_resistivity import cycle_data

EXP=ROOT/'Experiments/scorpion_20261022'
CACHE=EXP/'derived/exploratory/session_3340'
OUT=HERE/'sampling_check_nik'
LOCAL=WORK/'sampling_check_nik'
ORDER=['001','005','006','007','008','003']
LABELS=['140 мм · 2×2','100 мм · 2×2','60 мм · 2×2','60 мм · 1×1','60 мм · взаимность','140 мм · только боковая']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'axes.spines.top':False,
    'axes.spines.right':False,'svg.fonttype':'path','savefig.facecolor':'white'})


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True);LOCAL.mkdir(exist_ok=True,parents=True)
    paths=[EXP/'metadata/inventory.local.json',EXP/'derived/scorpion_bin_review/txt_binary_matches.local.json',
        EXP/'derived/scorpion_bin_review/binary_structure.local.json',CACHE/'summary.local.json',WORK/'observed.local.json']
    inventory,matches,structure,summary,observed=map(read,paths)
    sampling=confirmed_sampling(inventory,matches)
    match_by_id={r['record_id']:r for r in matches['matches']}
    record_by_id={r['record_id']:r for r in summary['records']}
    obs_by_id={r['id']:r for r in observed['records'] if r['series']=='scorpion' and r['subject']=='nik'}
    for binary in structure['files']:
        entry=next(f for f in inventory['files'] if f['record_id']==binary['file_id'])
        path=EXP/entry['raw_relative_path'];paths.append(path)
        assert sha(path)==entry['sha256']==binary['sha256']
    compact=[];scenarios=[];arrays={};sources=[]
    for short,label in zip(ORDER,LABELS):
        rid='SCV2-N-'+short;r=record_by_id[rid];o=obs_by_id[rid]
        source=EXP/r['source_relative_path'];cache=CACHE/(rid+'.local.npz');paths.extend([source,cache])
        assert sha(source)==r['source_sha256']==o['source_sha256']==match_by_id[rid]['txt_sha256']
        assert sha(cache)==r['arrays_sha256']
        frame=load_txt(source);a=np.load(cache);start,end=r['windows']['inhale'];ref=r['ecg_reference']
        assert np.all(np.diff(frame.COUNT.to_numpy(int))%256==1)
        for ch in (1,2):
            assert np.array_equal(frame[f'EMG{ch}mV'].to_numpy(float),a[f'ecg_raw_{ch}'])
            assert np.array_equal(frame[f'BEI{ch}ohm_100kHz'].to_numpy(float),a[f'raw_{ch}'])
        peaks=a[f'qrs_{ref}'];inner=peaks[(peaks>=start)&(peaks<end)]
        waves=np.array(o['waves']);corr=np.corrcoef(waves);pair_corr=float(np.median(corr[np.triu_indices(len(waves),1)]))
        f,p=signal.welch(a[f'ecg_raw_{ref}'],fs=1,nperseg=8192)
        selection=(f>=.02)&(f<=.2);line=float(f[selection][np.argmax(p[selection])])
        fp,pp=signal.welch(a['pulse_2'][start:end],fs=1000,nperseg=min(4000,end-start))
        high=float(pp[(fp>=4)&(fp<=12)].sum()/pp[(fp>=.7)&(fp<=12)].sum())
        match=match_by_id[rid]
        compact.append(dict(record_id=rid,label=label,rows=r['n'],working_fs_hz=1000,
            BIN_control_u16_at_2=';'.join(str(x['control']['u16_at_2']) for x in match['settings_states_in_record']),
            full_TXT_BIN_rows_match=match['counter_equal_all_rows'] and match['matched_rows']==r['n'],
            source_count_discontinuities=0,ECG_reference=ref,
            spectral_line_cycles_per_sample=line,line_period_samples=1/line,
            line_hz_at_1000=line*1000,line_hz_at_400=line*400,
            median_saved_RR_s_at_1000=float(np.median(np.diff(inner))/1000),
            median_saved_RR_s_at_400=float(np.median(np.diff(inner))/400),
            n_cycles=len(waves),ECG_pair_F1=o['qrs_F1'],median_pairwise_pulse_correlation=pair_corr,
            pulse_4_12Hz_power_fraction=high,
            phase_status='low_repeatability_not_validated_pulse' if short in ['006','007','008'] else 'candidate_not_manually_accepted'))
        for fs in (1000,400):
            ecg=ecg_filter(a[f'ecg_raw_{ref}'],fs)[1]
            detected=suppress_close_candidates(qrs_candidates(ecg,fs),ecg,fs)
            pulse=bei_filter(a['raw_2'],fs)[2]
            if fs==1000:
                assert np.array_equal(detected,peaks)
                assert np.max(abs(pulse-a['pulse_2']))<1e-9
            cycles,rejected,_=cycle_data(pulse,a['raw_2'],detected,(start,end),fs)
            w=np.array([c['centered_Z_ohm'] for c in cycles])
            pc=None
            if len(w)>1:
                cc=np.corrcoef(w);pc=float(np.median(cc[np.triu_indices(len(w),1)]))
            inner_detected=detected[(detected>=start)&(detected<end)]
            scenarios.append(dict(record_id=rid,assumed_fs_hz=fs,same_window_start_sample=start,same_window_end_sample=end,
                ECG_reference=ref,n_QRS_redetected=len(inner_detected),n_retained_cycles=len(cycles),n_excluded_cycles=len(rejected),
                saved_QRS_median_RR_s=float(np.median(np.diff(inner))/fs),
                redetected_median_RR_s=float(np.median(np.diff(inner_detected))/fs) if len(inner_detected)>1 else None,
                median_pairwise_pulse_correlation=pc,
                median_cycle_peak_to_peak_mohm=float(np.median(np.ptp(w,axis=1))*1000) if len(w) else None,
                status='working_timebase' if fs==1000 else 'counterfactual_not_accepted'))
        arrays[rid]={k:a[k] for k in a.files};sources.append((rid,f,p,fp,pp))
    table(OUT/'sampling_and_quality.csv',compact);table(OUT/'frequency_scenarios.csv',scenarios)
    all_nik=[m for m in matches['matches'] if m['record_id'].startswith('SCV2-N-')]
    assert len(all_nik)==8 and all(m['counter_equal_all_rows'] for m in all_nik)
    write(LOCAL/'provenance.local.json',dict(sources=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in paths],
        sampling=sampling,all_8_Nik_BIN_matches=all_nik,producer_sha256=sha(__file__),
        source_annotations_changed=False,tissue_inversion_recomputed=False,
        note='Missing binary decoding and matching derivatives regenerated from immutable input files; old summary not rewritten.'))
    fig,axes=plt.subplots(4,2,figsize=(8.4,8.2),sharex=True)
    for row,short in enumerate(['005','006','007','008']):
        rid='SCV2-N-'+short;r=record_by_id[rid];a=arrays[rid];start,end=r['windows']['inhale'];start+=500;end=min(end,start+4000)
        t=np.arange(start,end)/1000;peaks=a['qrs_1'];peaks=peaks[(peaks>=start)&(peaks<end)]
        for col,key,unit in [(0,'ecg_1','ЭКГ-1, мВ'),(1,'pulse_2','Боковое ΔZ, мОм')]:
            ax=axes[row,col];scale=1000 if col else 1
            ax.plot(t-t[0],a[key][start:end]*scale,color='#195e83',lw=.9)
            for peak in peaks:ax.axvline(peak/1000-t[0],color='#a64e20',ls=':',lw=.8)
            if not col:ax.scatter(peaks/1000-t[0],a[key][peaks],s=15,color='#a64e20',zorder=3)
            ax.set_title(LABELS[ORDER.index(short)]+(' · опорная ЭКГ' if not col else ' · боковой сигнал'))
            ax.set_ylabel(unit);ax.grid(alpha=.2);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
            if row==3:ax.set_xlabel('Время от начала показанного участка, с')
    fig.tight_layout();save(fig,'ecg_and_lateral_signal')
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.7))
    colors=['#195e83','#3b7856','#a34c24','#955d92','#555555','#4f8393']
    for i,((rid,f,p,fp,pp),entry) in enumerate(zip(sources,compact)):
        mask=(f>=.035)&(f<=.14);db=10*np.log10(np.maximum(p,1e-30)/p[(f>=.02)&(f<=.2)].max())
        axes[0].plot(f[mask],db[mask],color=colors[i],lw=.9,label=rid[-3:])
    for x,label in [(.05,'50 Гц при 1000 Гц'),(.125,'50 Гц при 400 Гц')]:
        axes[0].axvline(x,color='black',ls=':',lw=.7);axes[0].text(x+.002,-4,label,rotation=90,va='top',fontsize=7.5)
    axes[0].set(xlabel='Частота, циклов на отсчёт',ylabel='Спектр опорной ЭКГ, дБ',ylim=(-55,2));axes[0].legend(ncol=3,fontsize=7,loc='lower right');axes[0].grid(alpha=.2)
    axes[1].bar(range(6),[r['median_pairwise_pulse_correlation'] for r in compact],color=colors)
    axes[1].set(ylim=(-.12,1.12),ylabel='Медиана корреляций пар циклов',xlabel='Запись Ника')
    axes[1].set_xticks(range(6),['001\n140','005\n100','006\n60','007\n60','008\n60','003\n140'],fontsize=8)
    axes[1].axhline(0,color='#333',lw=.7);axes[1].grid(axis='y',alpha=.2)
    for i,r in enumerate(compact):axes[1].text(i,r['median_pairwise_pulse_correlation']+.03,f"{r['median_pairwise_pulse_correlation']:.2f}".replace('.',','),ha='center',fontsize=8)
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
    fig.tight_layout();save(fig,'timebase_and_repeatability')
    build_report()
    print(json.dumps(compact,ensure_ascii=False,indent=2),flush=True)
    print('Alternative 400 Hz:',json.dumps([r for r in scenarios if r['assumed_fs_hz']==400],ensure_ascii=False),flush=True)


def build_report():
    title='Ник, Scorpion: проверка частоты и качества пульсовых сигналов'
    sections=[dict(title='Проверка временной шкалы',figure='timebase_and_repeatability',
        before='Повод проверки — неровные пульсовые формы трёх записей 60 мм. Повторно разобраны исходные BIN и сопоставлены с TXT. Во всех восьми записях Ника совпали все строки COUNT и оба ЭКГ-поля с точностью текстового округления; поле настроек u16 +2 равно 1000 на всей длине. Смена этого поля, подобная записям Георгия 005/006, не найдена.',
        caption='Рисунок 1. Слева — спектры исходной опорной ЭКГ в циклах на отсчёт, каждый нормирован к собственному максимуму в диапазоне 0,02–0,20. Линия с периодом около 20 отсчётов соответствует 50 Гц при fs = 1000 Гц и 20 Гц при fs = 400 Гц. Её трактовка как сетевой помехи служит дополнительным, условным доводом. Справа — медиана корреляций всех пар боковых циклов, приведённых к общей фазе RR; нижняя строка подписей — размер в мм.',
        after='В трёх записях 60 мм медианные интервалы между сохранёнными метками ЭКГ равны 0,904; 0,851 и 0,758 с при 1000 Гц. При 400 Гц те же интервалы стали бы 2,260; 2,128 и 1,895 с. Повторная фильтрация и автоматическая разметка при 400 Гц не дали ни одного полного цикла в этих окнах. Это контроль альтернативного сценария, а не независимая калибровка часов. Совокупность признаков поддерживает прежнюю рабочую частоту 1000 Гц. Единицы двоичных полей производителем не подтверждены.'),
        dict(title='Проблема находится в боковом сигнале 60 мм',figure='ecg_and_lateral_signal',
        before='Для проверки привязки показаны опорная ЭКГ-1 и боковой сигнал на одном временном участке каждой записи. Участки выбраны одинаковым правилом: первые четыре секунды после отступа 0,5 с от начала прежнего окна вдоха. Границы дыхания и метки ЭКГ остаются кандидатными.',
        caption='Рисунок 2. ЭКГ после прежних фильтров 0,5–40 Гц и режекторов 50/100/150 Гц; боковой импеданс в прежней полосе 0,7–12 Гц. Пунктир — сохранённые метки комплексов QRS. В каждом ряду обе панели имеют общую временную шкалу. При 60 мм последовательность опорных меток сохраняется, но колебания бокового сигнала плохо повторяются между ними.',
        after='Медианы межцикловых корреляций равны 0,136; 0,087 и −0,005 для трёх записей 60 мм. Для 100 и 140 мм при двух подключённых сборках — 0,989 и 0,973. При 60 мм на полосу 4–12 Гц приходится 61–64% мощности внутри 0,7–12 Гц; у 100–140 мм — менее 1%. Это описание спектра, а не установленная доля помехи. Источник неповторяющихся колебаний пока не определён.'),
        dict(title='Что это меняет в интерпретации',paragraphs=[
            'Низкое согласие двух ЭКГ не означало, что циклы 60 мм нарезаны по плохому второму каналу: опорным был первый. Отдельный случай — запись 003 «только боковая 140 мм»: канал ТТРКГ отключён, опора берётся по ЭКГ-2. Её сравнение с отключённым ЭКГ-1 не является критерием браковки пульса. Повторяемость боковых циклов этой записи высокая: медианная корреляция 0,998.',
            'Размах полосового бокового сигнала 60 мм нельзя без дополнительной проверки считать амплитудой сердечного пульса. Следовательно, полученные из него Δρ тканей и способы с подстановкой Δρ₆₀ пока не обоснованы. Это новое ограничение пульсового входа; базовые Z и ранее рассчитанные ρ этой проверкой не пересчитывались.',
            'Частота в основном материале сохранена. Подписи к пульсовым графикам уточнены: отдельно отмечены слабая повторяемость бокового сигнала 60 мм и отключение первого канала в записи 003. Исходные сигналы, границы дыхания, метки QRS и численные тканевые оценки не заменены.'],
        )]
    style='''body{font:11pt/1.4 Arial,sans-serif;color:#171b20;background:#edf0f2;margin:0}header,section{max-width:850px;margin:20px auto;padding:26px 32px;background:white}h1{font-size:22pt}h2{font-size:17pt}img{display:block;width:100%;height:auto}figure{margin:14px 0}figcaption{font-size:9pt}button{padding:8px 14px}a{color:#195e83}@page{size:A4;margin:12mm}@media print{body{background:white;font-size:10pt}header{display:none}section{margin:0;padding:0;max-width:none;break-after:page}section:last-of-type{break-after:auto}img{max-height:165mm;object-fit:contain}h2{font-size:15pt}figcaption{font-size:8.5pt}p{margin:8px 0}}'''
    output=['<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+html.escape(title)+'</title><style>'+style+'</style><body>',
        '<header><h1>'+html.escape(title)+'</h1><p>11 ноября 2026 года · проверка по исходным данным</p><button onclick="window.print()">Печатать</button></header>']
    md=['# '+title,'','11 ноября 2026 года.','']
    for section in sections:
        output.append('<section><h2>'+html.escape(section['title'])+'</h2>');md+=['## '+section['title'],'']
        if 'figure' in section:
            raw=(OUT/(section['figure']+'.svg')).read_bytes();uri='data:image/svg+xml;base64,'+base64.b64encode(raw).decode('ascii')
            output+=['<p>'+html.escape(section['before'])+'</p>','<figure><img src="'+uri+'" alt="'+html.escape(section['title'])+'"><figcaption>'+html.escape(section['caption'])+'</figcaption></figure>','<p>'+html.escape(section['after'])+'</p>']
            md+=[section['before'],'',f"![{section['title']}]({section['figure']}.svg)",'',section['caption'],'',section['after'],'']
        else:
            for paragraph in section['paragraphs']:output.append('<p>'+html.escape(paragraph)+'</p>');md+=[paragraph,'']
            output.append('<p>Числа: <a href="sampling_and_quality.csv">частота и качество</a>; <a href="frequency_scenarios.csv">сценарии 1000/400 Гц</a>. Код: <a href="../nik_sampling_check.py">nik_sampling_check.py</a>.</p>')
        output.append('</section>')
    output.append('</body></html>')
    (OUT/'sampling_check.html').write_text('\n'.join(output),encoding='utf-8')
    (OUT/'README.md').write_text('\n'.join(md),encoding='utf-8')


if __name__=='__main__':main()
