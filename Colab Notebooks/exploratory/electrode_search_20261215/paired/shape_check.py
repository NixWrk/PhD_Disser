"""Independent least squares and a private plot of the held-out median curves."""
import argparse
import csv
import numpy as np
from scalar_limit import HERE, IDS, require
from transfer import folder, frozen, SOURCE, load_arrays
from report import WORK, read, sha


def run(draw=False):
    _, arm = frozen(folder(SOURCE))
    root = folder('forecast_v1')/'score'
    src = root/'observations.npz'
    require(sha(src) == read(root/'receipt.json')['files'][src.name], 'observations')
    chest = load_arrays(src)
    with (HERE/'residual_halves.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 22 and {r['record'] for r in rows} == set(IDS), 'missing rows')
    selected = []
    for r in rows:
        key = r['record']
        x = arm[key+'_main'][:, :, 0]
        y = chest[key+'_main']
        n = len(x)
        if r['status'] != 'descriptive':
            require(n == 5 and key == '016', 'unexpected rejection')
            continue
        take = np.arange(n) < n//2 if r['split'] == 'time' else np.arange(n)%2 == 0
        if r['fit_part'] == '2':
            take = ~take
        require(sum(take) == int(r['n_fit']) and sum(~take) == int(r['n_test']), 'split')
        a, b = [np.median(t[take], axis=0) for t in (x, y)]
        c, d = [np.median(t[~take], axis=0) for t in (x, y)]

        def coefficient(u, v):
            return np.linalg.lstsq(u[:, None], v, rcond=None)[0].item()

        def matches(v, col):
            np.testing.assert_allclose(v, float(r[col]), rtol=0., atol=1e-8)

        ar = b-coefficient(a, b)*a
        cr = d-coefficient(c, d)*c
        matches(np.dot(ar/np.linalg.norm(ar), cr/np.linalg.norm(cr)), 'residual_cos')
        targets = b[20:180]
        scores = []
        for offset in range(41):
            u = a[offset:offset+160]
            k = coefficient(u, targets)
            scores.append(np.linalg.norm(targets-u*k))
        best = int(np.argmin(scores))
        matches((20-best)/2, 'shift_pct')
        pred = []
        for label, offset in [('scale', 20), ('shift', best)]:
            k = coefficient(a[offset:offset+160], targets)
            pred.append(k*c[offset:offset+160])
            matches(np.linalg.norm(d[20:180]-pred[-1])/np.sqrt(160.), 'test_'+label+'_mohm')
        if key == '014' and r['split'] == 'time':
            selected.append((r, d[20:180], *pred, cr))
    print('Independent split and lag check passed.', len(rows), 'rows.')
    if draw:
        figure(selected)


def figure(selected):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    require(len(selected)==2, 'halves')
    ink, gold, green, purple = '#132e41', '#af5417', '#08776c', '#75539d'
    fmt = lambda x: f'{float(x):.2f}'.replace('.', ',')
    fig, grid = plt.subplots(2, 2, figsize=(13.4,8.2), gridspec_kw={'height_ratios':[1.45,1]})
    fig.subplots_adjust(left=.072, right=.972, top=.775, bottom=.15, wspace=.18, hspace=.48)
    labels = ['Измерение на груди', 'Один множитель', 'Множитель и сдвиг']
    colors = [ink, gold, green]
    styles = ['-', '--', '-']
    fig.text(.037,.933,'ТЕПС-4   /   Почему одного множителя недостаточно',size=19,weight='bold',color=ink)
    fig.text(.039,.889,'У2, проба 014   •   Для каждого прогноза параметры определяли на другой половине записи',size=12,color=ink)
    fig.legend([Line2D([0],[0],color=c,ls=s,lw=2.4) for c,s in zip(colors,styles)],
               labels,loc='upper left',bbox_to_anchor=(.027,.874),ncol=3,frameon=False,fontsize=11.4)
    for col,(r,actual,simple,shifted,_) in enumerate(sorted(selected,key=lambda t:-int(t[0]['fit_part']))):
        title = ('Первые 8 циклов' if col==0 else 'Последние 9 циклов')
        top, bottom = grid[:,col]
        phase=np.arange(20,180)*.5
        for line, color, ls in zip([actual,simple,shifted],colors,styles):
            top.plot(phase,line,color=color,ls=ls,lw=2.3)
        top.set_title(title+'    •    сдвиг '+fmt(r['shift_pct']).replace('-','−')+' % R–R',loc='left',size=12.4,color=ink,weight='bold')
        top.set_ylim(-85,62)
        top.set_ylabel('ΔZ, мОм')
        for line, color, ls in zip([simple,shifted],colors[1:],styles[1:]):
            bottom.plot(phase,actual-line,color=color,ls=ls,lw=2.1)
        bottom.set_title('RMSE     '+fmt(r['test_scale_mohm'])+'   →   '+fmt(r['test_shift_mohm'])+' мОм',loc='left',size=12.2,weight='bold',color=ink)
        bottom.set_ylim(-52,52)
        bottom.set_ylabel('Измерение − прогноз, мОм')
        bottom.set_xlabel('Доля интервала R–R, %')
        for ax in (top, bottom):
            ax.set_xlim(10,90)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=6,colors=ink)
            ax.grid(color='#e1e9ed')
            ax.axhline(0,color='#9aadb6',lw=.8)
            ax.set_axisbelow(True)
            for line in ax.lines:
                vals=line.get_ydata()
                require(min(vals)>=ax.get_ylim()[0] and max(vals)<=ax.get_ylim()[1], 'clipped curve')
    fig.text(.038,.044,'Показаны медианные кривые на 10–89,5 % R–R. Отрицательный сдвиг означает опережение грудной кривой относительно ТТРКГ.',size=11,color=ink)
    fig.savefig(WORK/'shape014.png',dpi=115,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--plot', action='store_true')
    run(cli.parse_args().plot)
