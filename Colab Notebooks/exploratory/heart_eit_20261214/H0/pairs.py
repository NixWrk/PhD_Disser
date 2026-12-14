"""Audit E05 phase intervals and the definition of the relative resistivity change.

Uses only previously saved fits and original EIT frame data. No refitting of
baseline parameters, no change to the original frame selection. All derived
files remain outside Git. Run from this directory with python -B pairs.py.
"""
from pathlib import Path
import csv
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / '.notebook-runs'
REF = RUNS / 'eit_september_20261214'
OUT = RUNS / HERE.parent.name / 'H0'
FS = 20


def moving_residual(signal):
    # MATLAB movmean(signal,20) includes 10 samples before and 9 after.
    return np.array([v-signal[max(i-10, 0):i+10].mean() for i, v in enumerate(signal)])


def table(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as file:
        w = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    windows, samples, checks, series = [], [], [], {}
    for step in range(8):
        record = '08' if step else '06'
        d = loadmat(REF/'arc'/('solo08.mat' if step else 'frames06.mat'), simplify_cells=True)
        j = max(0, step-1)
        lo, hi, anchor = [int(np.atleast_1d(d[k])[j]) for k in ('st', 'sp', 'frames')]
        pairs = (d['pairs'][j] if step else d['pairs']).astype(int)
        a, b = pairs.T
        assert np.all((lo <= a) & (a < b) & (b <= hi) & (b-a < FS))
        assert np.all(b[:-1] < a[1:])
        assert np.all(np.isin(a, d['low'])) and np.all(np.isin(b, d['high']))
        lows = d['low'][(lo <= d['low']) & (d['low'] <= hi)]
        assert anchor == lows[np.argmin(abs(lows - (lo+hi)/2))]
        ac = (moving_residual(d['z'])[lo-1:hi] if step
              else moving_residual(d['z'][lo-1:hi]))
        assert np.all(ac[b-lo] > ac[a-lo])
        dt = (b-a)*50
        dv = d['vv'][:, b-1] - d['vv'][:, a-1]
        assert dv.shape == (208, len(a))
        for mode in ('box', 'free'):
            for fat in (5, 10, 15, 20, 25, 30, 40):
                fit = loadmat(REF/'e05'/mode/f's{step}_f{fat:02d}.mat', simplify_cells=True)
                f, pulse = fit['f'], fit['pulse']
                assert np.array_equal(f['pairs'], pairs) and f['frame']==anchor
                assert np.array_equal(f['y'], d['vv'][:, anchor-1])
                assert list(f['names']) == ['background', 'blood', 'bones', 'lungs', 'fat']
                mask = pulse['free'].astype(bool)
                assert np.array_equal(mask, [1,1,0,1,1])
                w = 1/np.abs(f['V_pred'])
                A = w[:,None]*f['S'][:,mask]*f['sigma'][mask]
                c, _, rank, _ = np.linalg.lstsq(A, w[:,None]*dv, rcond=None)
                assert rank == 4
                heart = c[1]
                each = 100*np.expm1(-heart)
                np.testing.assert_allclose(each, 100*pulse['cycle_delta'][1], atol=1e-8)
                rho = 1/f['sigma'][1]
                fraction = np.expm1(-np.median(heart))
                np.testing.assert_allclose([rho*fraction, 100*fraction],
                                           [pulse['delta'][1],pulse['pct'][1]], atol=1e-9)
                leave = 100*np.expm1(-np.array([np.median(np.delete(heart, m)) for m in range(len(a))]))
                checks.append(dict(record=record, step=step, mode=mode, fat_set=fat,
                                   full_pct=100*fraction, omit_first_pct=leave[0],
                                   min_leave_one_pct=leave.min(), max_leave_one_pct=leave.max(),
                                   max_abs_shift_pp=np.max(abs(leave-100*fraction))))
                if mode != 'box' or fat != 5:
                    continue
                windows.append(dict(record=record, step=step, start_s=(lo-1)/FS, end_s=(hi-1)/FS,
                    anchor_frame=anchor, anchor_s=(anchor-1)/FS, n=len(a),
                    min_ms=dt.min(), median_ms=np.median(dt), max_ms=dt.max(),
                    rho_heart=rho, log_sigma_median=np.median(heart),
                    delta_rho=rho*fraction, relative_pct=100*fraction))
                for m, (low, high) in enumerate(pairs):
                    samples.append(dict(record=record, step=step, ordinal=m+1, minimum=low, maximum=high,
                        time_min_s=(low-1)/FS, time_max_s=(high-1)/FS, interval_ms=dt[m],
                        log_sigma_change=heart[m], relative_pct=each[m], without_this_pair_pct=leave[m]))
                series[step] = ((np.arange(lo, hi+1)-1)/FS, ac, a-lo, b-lo, anchor-lo, each, 100*fraction)
    assert len(samples)==68 and len(windows)==8 and len(checks)==112
    assert Counter(s['interval_ms'] for s in samples)=={250:9,300:18,350:36,400:4,550:1}
    table('windows.csv', windows)
    table('pairs.csv', samples)
    table('leave_one.csv', checks)
    plot(series)
    print('Verified', len(samples), 'pairs and', len(checks), 'fits')
    print(windows[7])
    print(samples[-8])


def plot(series):
    fig, grid = plt.subplots(3, 2, figsize=(14, 9.5), gridspec_kw={'width_ratios':[1.8,1]})
    navy, blue, red, green = '#143149', '#235c86', '#b84224', '#006e62'
    fig.subplots_adjust(left=.085, right=.97, top=.827, bottom=.125, hspace=.94, wspace=.23)
    fig.text(.048, .952, 'Как выбраны фазы для расчёта Δρ/ρ сердечной области', size=19, weight='bold', color=navy)
    fig.text(.048, .915, 'ЭИТ, 20 кадров в секунду  ·  ρ жира задано равным 5 Ом·м  ·  Изменение ρ жира оценивается по сигналу', size=11, color=navy)
    fig.legend(handles=[Line2D([],[], marker=m, color=c, linestyle='none', label=s, markersize=7) for m,c,s in
                [('o',blue,'Минимум'),('^',green,'Следующий максимум'),('D',red,'Опорный кадр для базового ρ')]],
               loc='upper left',bbox_to_anchor=(.04,.907),frameon=False,ncol=3,fontsize=10)
    for (left,right), step in zip(grid, (0,6,7)):
        t, signal, a, b, anchor, each, pct = series[step]
        title = '06  ·  Задержка на выдохе' if step==0 else f'08  ·  Ступень вдоха {step}'
        left.set_title(title, loc='left', fontsize=13, weight='bold', color=navy)
        signal = signal/1000
        left.plot(t, signal, color=navy, lw=1.35)
        for k, (i,j) in enumerate(zip(a,b)):
            left.axvspan(t[i], t[j], color=red if step==7 and k==0 else blue, alpha=.12)
        left.scatter(t[a],signal[a],s=22,color=blue,zorder=3)
        left.scatter(t[b],signal[b],s=30,color=green,marker='^',zorder=3)
        left.scatter(t[anchor],signal[anchor],s=36,color=red,marker='D',zorder=4)
        left.set_xlim(t.min()-.08,t.max()+.08)
        left.set_xlabel('Время от начала записи, с')
        left.set_ylabel('Сигнал ЭИТ,\nтыс. усл. ед.')
        x = np.arange(1,len(a)+1)
        right.set_title(('По области за окно   '+f'{pct:.3f} %').replace('.',','),loc='left',fontsize=12,color=green,weight='bold')
        right.scatter(x,each,c=[red if step==7 and k==1 else blue for k in x],s=30,zorder=4)
        right.set_ylim(0,17)
        right.set_xlim(0.35,len(x)+.65)
        right.set_xticks(x)
        right.axhline(pct,color=green,linestyle='--',lw=1.5)
        right.set_xlabel('Номер пары кадров')
        right.set_ylabel('100 Δρ/ρ, %')
        if step==7:
            right.annotate('550 мс,  +15,26 %', (1,each[0]),xytext=(2.05,13.2),arrowprops={'arrowstyle':'->','color':red},color=red)
        for ax in (left,right):
            ax.grid(axis='y',alpha=.14)
            ax.spines[['right','top']].set_visible(False)
            ax.tick_params(labelsize=9)
    fig.text(.05,.042,'Слева сумма реконструкции после вычитания скользящего среднего за 1 с. Справа оценка по 208 напряжениям.\nЗаштрихованы интервалы от минимума до максимума. Независимой разметки по ЭКГ нет. Масштаб слева свой для каждого окна.',fontsize=10,color=navy)
    fig.savefig(OUT/'pairs.png',dpi=123)
    plt.close(fig)


if __name__ == '__main__':
    run()
