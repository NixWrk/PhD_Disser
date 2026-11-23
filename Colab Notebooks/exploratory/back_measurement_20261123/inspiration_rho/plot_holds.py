"""Local, full-sample plots of all accepted 2026-11-19 inspiration candidates.

Run: python -B plot_holds.py --archive PATH_TO_PRIMARY_ZIP
Requires NumPy, SciPy, matplotlib, reportlab, pypdf and Pillow. Existing
small_arrays/recover_pulse.py supplies the unchanged primary processing.
Only plot_manifest.csv is written beside this script (50 channel rows for all
25 exports). All images, 25 waveform NPZs (two empty unaccepted windows), PDFs
and an audit JSON stay under the already ignored local figures/У1 and У2.

Each source BEI is in ohms; apply the primary centred FIR and .7--12 Hz
zero-phase bandpass to the COMPLETE recording, then take the old [start,stop)
8-second window and multiply by 1000. No decimation, polarity inversion,
within-window centring, clipping of stored arrays, cycle-based time masking,
template selection, or new respiratory annotation. All 8000 samples/channel
are passed to matplotlib with path simplification and Agg chunking disabled.
The time axis is 0--8 s; the last sample is at 7.999 s. No artificial endpoint.

Full scale = 50-mOhm ceiling of 1.05 times the largest absolute sample across
ALL accepted windows/channels/participants. Zoom = 25-mOhm ceiling of 1.10
times the same maximum excluding size 60, globally (not per panel). Both are
symmetric about zero, with full > zoom. On this source: +/-550 and +/-100 mOhm.
Zoom excursions are counted separately above/below each boundary and marked
by one triangle per contiguous excursion. The full PNG/PDF remains available.

QC is annotation, never a BEI trace-selection rule. The existing ECG-only N
and the older strict common-pulse N are separately labelled. A missing ECG
does not suppress an existing BEI window. A missing accepted respiratory
window yields an explicit empty panel, never a made-up interval. All 60-mm
panels remain diagnostic. Old strict N<5 and current ECG N=0 are explicit.

Manifest joins: participant U1/U2, posture, pair, size_mm, channel BEI1/BEI2.
Raw TXT row references: source_data_row_start_0based inclusive,
source_data_row_stop_exclusive; source_txt_line_first/last_1based include the
one-line header. No personal archive member names or machine paths in CSV.
NPZ filtered_mohm has shape (8000,2), or (0,2) if no accepted window; channels
are BEI1/BEI2. NPZ time_s is relative to the old window start. Original hashes,
QC, source indices and scales are in metadata_json (Unicode, no pickle).
PDFs embed the high-resolution PNG figures as independent pages with Russian
titles and complete axis/processing notes. There is no web publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY/'small_arrays'))
import recover_pulse as recovery
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader
from PIL import Image

OUT = recovery.ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/figures'
COLORS = ('#075985', '#b54708')
GROUPS = [('seated','back_arm'), ('lying','back_arm'), ('seated','bilateral'), ('lying','bilateral')]
POSTURE = {'seated':'Сидя', 'lying':'Лёжа'}
PAIR = {'back_arm':'правое заднее отведение и ТТРКГ', 'bilateral':'правое и левое задние отведения'}
GROUP_FILE = {('seated','back_arm'):'сидя_справа_ТТРКГ', ('lying','back_arm'):'лёжа_справа_ТТРКГ',
              ('seated','bilateral'):'сидя_двусторонние', ('lying','bilateral'):'лёжа_двусторонние'}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.titlesize':11,
    'axes.labelsize':11, 'xtick.labelsize':10, 'ytick.labelsize':10,
    'path.simplify':False, 'agg.path.chunksize':0, 'axes.unicode_minus':True,
    'axes.spines.top':False, 'axes.spines.right':False, 'savefig.facecolor':'white'})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ru(value, decimals=0):
    return f'{value:.{decimals}f}'.replace('.',',')


def role(pair, ch):
    return 'Правое заднее' if ch==0 else 'ТТРКГ с рук' if pair=='back_arm' else 'Левое заднее'


def code_label(u):
    return u.replace('U','У')


def flags(record):
    if record['bounds'] is None:
        return 'Окно не принято; BEI записан'
    notes = []
    if record['key'][3]==60:
        notes.append('60 мм: диагностическая кривая, пульс не подтверждён')
    if record['timing_N']==0:
        notes.append('Нет принятых ЭКГ-циклов; BEI показан')
    if record['strict_N']<5:
        notes.append(f"Прежний строгий QC: {record['strict_N']} < 5 общих циклов")
    return '\n'.join(notes) if notes else 'Исходные статусы сохранены; окно предполагаемое'


def excursions(y, limit):
    return int(np.sum(y>limit)), int(np.sum(y < -limit))


def mark_excursions(ax, t, y, limit, color):
    for mask, sign, marker in ((y>limit,1,'^'), (y < -limit,-1,'v')):
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
        mids=[(a+b-1)//2 for a,b in zip(edges[::2],edges[1::2])]
        if mids:
            ax.scatter(t[mids],np.full(len(mids),sign*limit*.965),marker=marker,s=19,
                       color=color,zorder=4,linewidths=0)


def axis_setup(ax, limit):
    ax.set_xlim(0,8); ax.set_ylim(-limit,limit)
    ax.set_xticks(np.arange(9))
    ax.set_yticks([-limit,-limit/2,0,limit/2,limit])
    ax.set_yticklabels([ru(v,1 if v%1 else 0) for v in [-limit,-limit/2,0,limit/2,limit]])
    ax.grid(color='#d9e0e6',linewidth=.65)
    ax.axhline(0,color='#72808c',linewidth=.7,zorder=1)


def draw_channel(ax, rec, ch, limit, zoom):
    axis_setup(ax,limit)
    size=rec['key'][3]; pair=rec['key'][2]
    top=f'{size} мм · {role(pair,ch)} (BEI{ch+1})'
    if rec['bounds'] is None:
        ax.set_title(top+'\nПринятого интервала нет',loc='left',pad=9)
        ax.text(.5,.52,'Предполагаемая задержка вдоха\nне выделена однозначно.\n\nBEI записан; 8-секундное окно не выбиралось.',
                transform=ax.transAxes,ha='center',va='center',fontsize=11,color='#4b5563',
                bbox=dict(facecolor='white',edgecolor='none',alpha=.92))
    else:
        lo,hi=rec['bounds']; y=rec['waves'][:,ch]
        ax.plot(rec['t'],y,color=COLORS[ch],linewidth=.83,antialiased=True)
        assert len(ax.lines[-1].get_xdata())==8000
        ax.set_title(top+f'\n{lo:g}–{hi:g} с записи · ЭКГ: {rec["timing_N"]} · строгие пары: {rec["strict_N"]}',loc='left',pad=9)
        if zoom:
            up,down=excursions(y,limit)
            mark_excursions(ax,rec['t'],y,limit,COLORS[ch])
            ax.text(.98,.95,f'Вне шкалы: {up} ↑ / {down} ↓ из 8000',transform=ax.transAxes,
                    ha='right',va='top',fontsize=9,color='#9a3412' if up+down else '#475569',
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))
        ax.text(.015,.025,flags(rec),transform=ax.transAxes,fontsize=8.6,va='bottom',
                color='#9a3412' if rec['key'][3]==60 or rec['timing_N']==0 or rec['strict_N']<5 else '#475569',
                bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))
    ax.set_xlabel('Время от начала окна, с')
    ax.set_ylabel('Фильтрованный BEI, мОм')


def page(records, u, group, limit, zoom, page_number):
    lab=code_label(u); selected=sorted([r for r in records if r['key'][0]==u and r['key'][1:3]==group],key=lambda r:r['key'][3])
    height=13.7 if len(selected)==4 else 5.6
    fig,axes=plt.subplots(len(selected),2,figsize=(16,height),squeeze=False)
    fig.subplots_adjust(left=.065,right=.98,bottom=.09 if len(selected)==4 else .20,
                        top=.87 if len(selected)==4 else .68,hspace=.76,wspace=.20)
    for i,rec in enumerate(selected):
        for ch in (0,1):draw_channel(axes[i,ch],rec,ch,limit,zoom)
    title=f'{lab} · Предполагаемая задержка на глубоком вдохе'
    subtitle=f'{POSTURE[group[0]]} · {PAIR[group[1]]} · 19.11.2026'
    scale=('Увеличенный общий масштаб' if zoom else 'Полный общий масштаб, без обрезания')+f': ±{ru(limit)} мОм'
    fig.suptitle(title,fontsize=19,fontweight='bold',x=.065,ha='left',y=.975)
    fig.text(.065,.939 if len(selected)==4 else .895,subtitle,fontsize=14,color='#334155')
    fig.text(.065,.909 if len(selected)==4 else .80,scale,fontsize=12,color='#075985')
    foot='FIR ¼–½–¼ и полоса 0,7–12 Гц применены к полной записи до вырезания. 1000 Гц; все 8000 отсчётов каждого окна.'
    fig.text(.065,.042 if len(selected)==4 else .09,foot,fontsize=9.5,color='#475569')
    foot2='Полярность сохранена. ЭКГ и прежний строгий QC подписаны отдельно; они не исключают BEI из графика.'
    fig.text(.065,.022 if len(selected)==4 else .045,foot2,fontsize=9.5,color='#475569')
    fig.text(.98,.022 if len(selected)==4 else .045,f'{lab} · страница {page_number}',ha='right',fontsize=9)
    mode='увеличенный' if zoom else 'полный'
    path=OUT/lab/'страницы'/f'{page_number:02d}_{GROUP_FILE[group]}_{mode}.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=220)
    plt.close(fig)
    return path,(16*72,height*72),selected


def assemble_pdf(u,pages):
    path=OUT/code_label(u)/f'{code_label(u)}_окна_вдоха_20261119.pdf'
    pdf=canvas.Canvas(str(path),pagesize=pages[0][1],pageCompression=1)
    pdf.setTitle(f'{code_label(u)}. Предполагаемые задержки на глубоком вдохе. 19.11.2026')
    pdf.setAuthor('Исследовательский проект; обезличенные графики')
    for png,(width,height) in pages:
        pdf.setPageSize((width,height))
        pdf.drawImage(ImageReader(str(png)),0,0,width=width,height=height)
        pdf.showPage()
    pdf.save()
    if len(PdfReader(str(path)).pages)!=len(pages):raise ValueError('PDF page count mismatch')
    return path


def overview(records,u,zoom):
    lab=code_label(u)
    fig,axes=plt.subplots(3,4,figsize=(15,9.5))
    fig.subplots_adjust(left=.065,right=.985,bottom=.13,top=.80,wspace=.20,hspace=.58)
    for i,group in enumerate(GROUPS[:3]):
        for j,size in enumerate((60,100,140,200)):
            ax=axes[i,j];rec=next(r for r in records if r['key']==(u,*group,size))
            axis_setup(ax,zoom);ax.tick_params(labelsize=8)
            ax.set_xticks([0,2,4,6,8]);ax.set_yticks([-zoom,0,zoom]);ax.set_yticklabels([f'−{zoom:g}','0',f'{zoom:g}'])
            if rec['bounds'] is None:
                ax.text(.5,.5,'Окно не принято\nBEI записан',ha='center',va='center',transform=ax.transAxes,fontsize=10)
                summary='Без выбранного интервала'
            else:
                for ch in (0,1):
                    ax.plot(rec['t'],rec['waves'][:,ch],color=COLORS[ch],linewidth=.65)
                    mark_excursions(ax,rec['t'],rec['waves'][:,ch],zoom,COLORS[ch])
                count=int(np.sum(abs(rec['waves'])>zoom))
                summary=f'ЭКГ {rec["timing_N"]}; строгих {rec["strict_N"]}; вне шкалы {count}'
                ax.text(.015,.025,summary,transform=ax.transAxes,fontsize=7.8,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1))
            condition=POSTURE[group[0]]+' · '+('справа + ТТРКГ' if group[1]=='back_arm' else 'две стороны')
            ax.set_title(f'{size} мм · {condition}'+('\n60 мм: диагностика' if size==60 else ''),fontsize=10,loc='left')
            if j==0:ax.set_ylabel('мОм',fontsize=10)
            if i==2:ax.set_xlabel('Время окна, с',fontsize=9)
    fig.suptitle(f'{lab} · Все заданные 8-секундные окна · общий масштаб ±{ru(zoom)} мОм',
                 x=.065,y=.98,ha='left',fontsize=17,fontweight='bold')
    fig.text(.065,.925,'Предполагаемая задержка на глубоком вдохе · 19.11.2026 · без прореживания и инверсии',fontsize=11)
    fig.legend([Line2D([],[],color=c,lw=2) for c in COLORS],
               ['BEI1: правое заднее','BEI2: ТТРКГ с рук или левое заднее (по условию)'],
               loc='upper left',bbox_to_anchor=(.06,.90),frameon=False,ncol=2,fontsize=10)
    fig.text(.065,.065,'Треугольники отмечают выходы за шкалу; полный вариант ±550 мОм сохранён в PDF. Наличие BEI не означает подтверждённый пульс.',fontsize=9)
    extra='Дополнительная двусторонняя запись У2 лёжа, 100 мм: принятого окна нет; отдельная страница есть в PDF.' if u=='U2' else 'Все 12 записей участника представлены. ЭКГ и прежний строгий отбор подписаны раздельно.'
    fig.text(.065,.038,extra,fontsize=9)
    path=OUT/lab/f'{lab}_краткий_обзор.png';fig.savefig(path,dpi=160);plt.close(fig)
    return path


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--archive',required=True,type=Path);args=ap.parse_args()
    assert OUT.resolve().is_relative_to((recovery.ROOT/'MATLAB_TRKG4_real_subjects/output').resolve())
    if subprocess.run(['git','check-ignore','-q',str(OUT/'probe.png')],cwd=recovery.ROOT).returncode:
        raise ValueError('Private figure directory is not ignored')
    inputs=dict(windows=STUDY/'inspiration_windows_20261119.csv',old_pulse=STUDY/'pulse_levels_20261119.csv',
        signals=STUDY/'small_arrays/coherent_signals.csv',recovery_code=STUDY/'small_arrays/recover_pulse.py',
        parser=STUDY/'analyze_recordings_20261119.py',bin_intervals=STUDY/'bin_intervals_20261119.csv')
    hashes={k+'_sha256':sha(v) for k,v in inputs.items()};hashes['plot_code_sha256']=sha(Path(__file__))
    source={(recovery.condition(r),r['window'],r['channel']):r for r in recovery.load_csv(inputs['signals'])}
    old={(recovery.condition(r),r['window']):r for r in recovery.load_csv(inputs['old_pulse'])}
    intervals={recovery.condition(r):r for r in recovery.load_csv(inputs['bin_intervals'])}
    windows=recovery.review_windows();records=[]
    for key,data in recovery.iter_exports(args.archive):
        bounds,evidence=windows[key];rid='_'.join(map(str,key));binrow=intervals[key]
        assert len(data)==int(binrow['samples'])
        whole=source[key,'whole','BEI1']
        if whole['code_sha256']!=hashes['recovery_code_sha256']:raise ValueError('Recovery code differs from the source CSV')
        filtered=np.column_stack([recovery.filtered(data[:,j],'primary') for j in (3,4)])
        first,last=(int(round(v*recovery.FS)) for v in bounds) if bounds else (None,None)
        y=filtered[first:last]*1000 if bounds else np.empty((0,2))
        if bounds:assert y.shape==(8000,2) and np.isfinite(y).all()
        refs=[source[key,'inspiration_candidate',f'BEI{j}'] for j in (1,2)] if bounds else []
        strict=old[key,'inspiration_candidate'] if bounds else None
        if bounds:
            assert all(float(r['start_s'])==bounds[0] and float(r['stop_s'])==bounds[1] for r in refs)
            assert refs[0]['N']==refs[1]['N'] and refs[0]['cycle_set_sha256']==refs[1]['cycle_set_sha256']
        records.append(dict(key=key,rid=rid,bounds=bounds,evidence=evidence,waves=y,t=np.arange(len(y))/recovery.FS,
            timing_N=int(refs[0]['N']) if refs else None,strict_N=int(strict['common_cycles']) if strict else None,
            refs=refs,strict=strict,binrow=binrow,samples=len(data),first=first,last=last,
            source_array_sha256=hashlib.sha256(np.asarray(data,dtype='<f8').tobytes()).hexdigest()))
    assert len(records)==25 and sum(r['bounds'] is not None for r in records)==23
    peak=max(float(np.max(abs(r['waves']))) for r in records if r['bounds'])
    non60=max(float(np.max(abs(r['waves']))) for r in records if r['bounds'] and r['key'][3]!=60)
    full=float(np.ceil(1.05*peak/50)*50);zoom=float(np.ceil(1.10*non60/25)*25)
    assert full>zoom and full>peak and zoom>non60
    for name,path in inputs.items():
        if sha(path)!=hashes[name+'_sha256']:raise ValueError('Source changed while reading: '+name)
    manifest=[];outputs={};pdfs={}
    for u in ('U1','U2'):
        pages=[];page_number=0
        for group in GROUPS:
            group_records=[r for r in records if r['key'][0]==u and r['key'][1:3]==group]
            if not group_records:continue
            for mode,limit in [('full',full),('zoom',zoom)]:
                if mode=='zoom' and all(r['bounds'] is None for r in group_records):continue
                page_number+=1
                png,shape,_=page(records,u,group,limit,mode=='zoom',page_number)
                pages.append((png,shape))
                outputs[u,group,mode]=(png.relative_to(OUT).as_posix(),page_number)
        pdfs[u]=assemble_pdf(u,pages)
        overview(records,u,zoom)
        print(code_label(u),len(pages),'PDF pages created',flush=True)
    for rec in records:
        u,posture,pair,size=rec['key'];lab=code_label(u)
        npz=OUT/lab/'волны'/f'{lab}_{posture}_{pair}_{size}_окно.npz';npz.parent.mkdir(parents=True,exist_ok=True)
        metadata=dict(participant=u,posture=posture,pair=pair,size_mm=size,window_bounds_s=rec['bounds'],
            window_evidence=rec['evidence'],timing_N=rec['timing_N'],old_strict_N=rec['strict_N'],
            full_y_limit_mohm=full,zoom_y_limit_mohm=zoom,source_array_sha256=rec['source_array_sha256'],
            archive_sha256=recovery.ARCHIVE_SHA256,**hashes)
        np.savez_compressed(npz,time_s=rec['t'],filtered_mohm=rec['waves'],channels=np.array(['BEI1','BEI2']),
                            metadata_json=np.asarray(json.dumps(metadata,ensure_ascii=False)))
        for ch in (0,1):
            y=rec['waves'][:,ch];up,down=excursions(y,zoom)
            fp,pg=outputs[u,(posture,pair),'full'];zp,zpg=outputs.get((u,(posture,pair),'zoom'),('',None))
            current=rec['refs'][ch] if rec['refs'] else {}
            manifest.append(dict(participant=u,posture=posture,pair=pair,size_mm=size,record_id=rec['rid'],channel=f'BEI{ch+1}',
                role='right_back' if ch==0 else 'TTRKG' if pair=='back_arm' else 'left_back',
                window='inspiration_candidate' if rec['bounds'] else 'not_accepted',window_evidence=rec['evidence'],
                start_s=rec['bounds'][0] if rec['bounds'] else None,stop_s=rec['bounds'][1] if rec['bounds'] else None,
                source_record_samples=rec['samples'],source_data_row_start_0based=rec['first'],source_data_row_stop_exclusive=rec['last'],
                source_txt_line_first_1based=rec['first']+2 if rec['bounds'] else None,
                source_txt_line_last_1based=rec['last']+1 if rec['bounds'] else None,
                source_bin_start_data_index=int(rec['binrow']['start_data_index']),
                source_bin_stop_data_index_exclusive=int(rec['binrow']['end_data_index_exclusive']),
                samples_plotted=len(y),fs_hz=1000,probe_khz=100,source_BEI_unit='ohm',plot_unit='mOhm',
                polarity_multiplier=1,decimation_factor=1,matplotlib_path_simplification=False,
                processing='full_record_recover_pulse_primary_then_original_window_then_times1000',
                full_y_min_mohm=-full,full_y_max_mohm=full,zoom_y_min_mohm=-zoom,zoom_y_max_mohm=zoom,
                trace_min_mohm=float(y.min()) if len(y) else None,trace_max_mohm=float(y.max()) if len(y) else None,
                full_out_of_range_samples=int(np.sum(abs(y)>full)),zoom_above_samples=up,zoom_below_samples=down,
                zoom_out_of_range_samples=up+down,zoom_out_of_range_fraction=(up+down)/len(y) if len(y) else None,
                N_current_ecg=rec['timing_N'],N_original_strict_common=rec['strict_N'],
                timing_qc=current.get('timing_qc','no_accepted_respiratory_window'),
                cycle_set_sha256=current.get('cycle_set_sha256',''),source_status=current.get('status','no_accepted_respiratory_window'),
                source_physical_use=current.get('physical_use','no_window'),old_strict_qc=rec['strict']['qc'] if rec['strict'] else '',
                display_status=flags(rec).replace('\n','; '),diagnostic_60mm=size==60,
                full_png_relative=fp,zoom_png_relative=zp,pdf_relative=pdfs[u].relative_to(OUT).as_posix(),
                pdf_full_page_1based=pg,pdf_zoom_page_1based=zpg,npz_relative=npz.relative_to(OUT).as_posix(),npz_sha256=sha(npz),
                source_array_sha256=rec['source_array_sha256'],archive_sha256=recovery.ARCHIVE_SHA256,**hashes))
    assert len(manifest)==50 and sum(r['samples_plotted']==8000 for r in manifest)==46
    assert not any(r['full_out_of_range_samples'] for r in manifest)
    recovery.write_csv(HERE/'plot_manifest.csv',manifest)
    receipt=dict(records=25,accepted_windows=23,unaccepted_windows=2,channel_rows=50,plotted_channel_samples=46*8000,
        full_y_limit_mohm=full,zoom_y_limit_mohm=zoom,global_max_abs_mohm=peak,non60_max_abs_mohm=non60,
        total_zoom_outside_samples=sum(r['zoom_out_of_range_samples'] for r in manifest),
        plot_manifest_sha256=sha(HERE/'plot_manifest.csv'),pdf_sha256={u:sha(p) for u,p in pdfs.items()},**hashes)
    (OUT/'plot_audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':
    main()
