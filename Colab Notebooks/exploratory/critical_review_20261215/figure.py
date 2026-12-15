"""КР1. Intervals for volume change conditional on a supplied linear translation term."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
with (HERE / 'outer_volume.csv').open(encoding='utf-8-sig') as file:
    rows = [r for r in csv.DictReader(file) if r['motion'] == 'known']
assert len(rows) == 10 and all(r['tied_refused']=='0' for r in rows)

ink, gray, blue, red = '#142f43', '#4b6579', '#1d8194', '#b34226'
fig, ax = plt.subplots(figsize=(12,7.8))
fig.subplots_adjust(left=.185, right=.965, bottom=.16, top=.775)
fig.text(.032,.942,'Изменение наружного объёма сердца по двум отведениям',
         size=18, weight='bold', color=ink)
fig.text(.032,.897,'У1  ·  100 кГц  ·  Расчёт по фазам КТ с учётом линейного вклада смещения центра',
         size=12, color=gray)
ax.set(xlim=(-82,82), ylim=(9.65,-.65), xticks=range(-80,81,20))
ax.set_yticks(range(10), [r['start']+' → '+r['stop']+' %' for r in rows])
ax.spines[:].set_visible(False)
ax.tick_params(colors=ink, labelsize=11, length=0, pad=8)
ax.set_xlabel('Изменение от начала к концу перехода, мл', color=ink, fontsize=11, labelpad=9)
ax.axvspan(-82,-60,color='#f2f3f5')
ax.axvspan(60,82,color='#f2f3f5')
ax.axhspan(7.5,9.65, color='#e8f3fa', alpha=.64)
ax.axhline(7.5, color='#97adbd', lw=1)
ax.grid(axis='x', color='#d5dee6', lw=.75)
ax.axvline(0,color='#718597',lw=1)
for i,r in enumerate(rows):
    if i in (0,8):
        ax.text(-.19, i, r['rr']+'-й R–R', va='center', color=ink, weight='bold',
                transform=ax.get_yaxis_transform(), fontsize=10)
    color = blue if r['tied_contains_truth']=='1' else red
    lo, hi, ct, fit = (float(r[k]) for k in ('tied_low_ml','tied_high_ml','external_ml','unconstrained_ml'))
    ax.plot([lo,hi],[i,i],color=color,lw=5,solid_capstyle='butt',zorder=3)
    ax.plot([lo,hi],[i,i],'|',color=color,ms=11,mew=1.5,zorder=4)
    if r['in_box']=='1':
        ax.plot(fit,i,'o',color='white',mec=ink,ms=8,mew=1.6,zorder=5)
    else:
        ax.plot(fit,i,'x',color=red,ms=8,mew=2,zorder=5)
    ax.plot(ct,i,'D',color=ink,mec='white',ms=8,zorder=6)
    if i in (4,8,9):
        ax.text(ct+2.2,i-.17, f'{ct:+.2f}'.replace('.',',').replace('-','−'), color=ink,
                size=10,ha='left',va='bottom',weight='bold')
items = [('D',ink,'КТ'),('o',ink,'Точное решение'),('x',red,'За пределами ±60 мл'),
         ('-',blue,'Интервал включает КТ'),('-',red,'Интервал исключает КТ')]
handles = [Line2D([],[],color=c,marker=m if m!='-' else None,lw=4 if m=='-' else 0,
                  ms=7,mew=1.6,mfc='white' if m=='o' else c,label=t) for m,c,t in items]
fig.legend(handles=handles,ncol=5,loc='center left',bbox_to_anchor=(.021,.839),frameon=False,
           fontsize=10,handlelength=1.5,columnspacing=1.6,labelcolor=ink)
fig.text(.032,.032,'Допуск ±1 мОм на канал. Общее изменение ln ρ мягких тканей и жира ограничено ±0,001. Все входные ρ постоянны.',
         size=10, color=gray)
fig.savefig(HERE / 'intervals.png', dpi=140, facecolor='white')
