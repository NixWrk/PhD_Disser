"""Summary plot from anonymous aggregates only."""
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
cache = HERE.parents[2]/'.notebook-runs'/'heart_eit_20261214'/'H7'/'mpl'
os.environ['MPLCONFIGDIR'] = str(cache)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


def data(name):
    with (HERE/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def fmt(v, pos=None):
    return f'{v:g}'.replace('.', ',').replace('-', '−')


def plot():
    navy, blue, red, green = '#193550', '#176D9D', '#BA492D', '#007663'
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#a1acb8',
                         'text.color': navy, 'xtick.color': navy, 'ytick.color': navy})
    fig = plt.figure(figsize=(11, 6.4), facecolor='white')
    ax = fig.add_axes([.072,.152,.47,.649])
    ax2 = fig.add_axes([.638,.152,.32,.649])
    fig.text(.028,.925,'А   Выбор фазы в записи A08', size=15, weight='bold')
    fig.text(.593,.925,'Б   Добавки к сигналу', size=15, weight='bold')
    fig.text(.028,.863,'Δρ сердечной области, Ом·м', size=12)
    fig.text(.593,.863,'Остаток в другом сигнале, %', size=12)
    for a in (ax, ax2):
        a.set_axisbelow(True)
        a.tick_params(axis='both', length=0, pad=7)
        a.yaxis.set_major_formatter(FuncFormatter(fmt))
        a.grid(axis='y', color='#d7e0e6', lw=.8)
    ax.axhline(0, color=navy, lw=1.1)
    ax.axvspan(6.6,7.4,color='#edf0f4')
    pairs = [r for r in data('swaps') if r['code']=='A08' and r['mode']=='box']
    for i,(tag,label,col,marker) in enumerate([('GG','Обе метки GREIT',blue,'o'),
                                             ('DG','Заменён минимум',green,'s'),
                                             ('GD','Заменён максимум',red,'^'),
                                             ('DD','Заменены обе',navy,'D')]):
        sub = [r for r in pairs if r['start']+r['end']==tag]
        x = np.arange(1,8)+(i-1.5)*.11
        ax.scatter(x, [float(r['heart']) for r in sub], label=label, c=col, s=35, marker=marker)
    ax.set_xticks(range(1,8))
    ax.set_xlim(.55,7.45)
    ax.set_ylim(-.065,.335)
    ax.set_yticks(np.arange(-1,7)*.05)
    ax.legend(loc='upper left', ncol=2, fontsize=9.6, frameon=False, handletextpad=.1, columnspacing=.7)
    ax.set_xlabel('Ступень вдоха', color=navy, labelpad=10)
    calls = [r for r in data('probes') if r['region']=='change' and r['code'] in ('A08','B04')
             and r['cutoff_Hz'] in ('','0.7')]
    for j,(method,label,col) in enumerate([('MA','Среднее за 1 с',blue),('BP','Полосовой фильтр',red)]):
        h = [float(r[k]) for k in ('slow_in_pulse_pct','pulse_in_low_pct') for r in calls
             if r['method']==method]
        bars = ax2.bar(np.array([0,1,2.4,3.4])+(j-.5)*.38,h,width=.36,label=label,color=col)
        ax2.bar_label(bars, labels=[fmt(round(v,2 if v<1 else 1)) for v in h], padding=4, fontsize=9)
    ax2.set_xticks([0,1,2.4,3.4],['A08','B04']*2)
    ax2.set_ylim(0,21.5)
    ax2.set_yticks([0,4,8,12,16,20])
    ax2.set_xlim(-.62,4.02)
    ax2.legend(loc='upper left', fontsize=9.8, frameon=False)
    ax2.text(.5,-3.3,'В пульсовом',ha='center')
    ax2.text(2.9,-3.3,'В дыхательном',ha='center')
    fig.savefig(HERE/'comparison.png',dpi=155,metadata={'Software':'Matplotlib'})
    plt.close(fig)


if __name__ == '__main__':
    plot()
