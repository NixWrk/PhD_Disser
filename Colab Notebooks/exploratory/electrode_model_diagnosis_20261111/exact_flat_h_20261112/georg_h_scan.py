"""Thickness sensitivity of exact two-resistivity pair solutions for Georg."""
import sys,csv,json,base64
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import k0e, logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import rfbr_pairs as src
from nonlinear_nik_60_140 import eq,tab
OUT=P/'georg_h_scan';OUT.mkdir(exist_ok=True)
def dump(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def main():
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:rr=[r for r in csv.DictReader(f) if r['subject']=='georg' and r['size_mm']!='60']
    ids=list(dict.fromkeys(r['id'] for r in rr));allrows=[];summ=[];checks=[]
    for rid in ids:
        bs=[r for r in rr if r['id']==rid];b=bs[0];L=int(b['size_mm']);z=np.array([float(b['Z60_ohm']),float(b['ZL_ohm'])]);target=z[1]/z[0]
        def minus_ratio(h):
            def logF(size):
                a,b=src.model.geometry_from_size(size/1000);hm=h/1000
                m=np.arange(200);x=(2*m+1)*np.pi*(a-b)/(2*hm);y=(2*m+1)*np.pi*(a+b)/(2*hm)
                lx=np.log(k0e(x))-x;ly=np.log(k0e(y))-y
                return np.log(2/(np.pi*hm))+logsumexp(lx+np.log1p(-np.exp(ly-lx)))
            return np.exp(np.clip(logF(L)-logF(60),-700,700))
        def endpoint(h,k):
            if k==-1 and h<5:return minus_ratio(h)-target
            fs=[src.kernel(s,h/1000,65536) for s in [60,L]]
            return fs[1](k)/fs[0](k)-target
        def solution(h,N=4096):
            N=max(N,int(4096/max(h,.1)))
            fs=[src.kernel(s,h/1000,N) for s in [60,L]]
            def f(k):return (minus_ratio(h) if k==-1 and h<5 else fs[1](k)/fs[0](k))-target
            if f(-1)*f(1)>=0:return None
            k=brentq(f,-1,1,xtol=1e-13);r1=z[0]/fs[0](k);r2=r1*(1+k)/(1-k)
            if r1<=0 or r2<=0:return None
            return r1,r2,k
        hs=np.arange(5.,150.001,.5);values=[solution(h) for h in hs]
        boundaries=[]
        for i in range(len(hs)-1):
            if (values[i] is None)!=(values[i+1] is None):
                for k in [-1,1]:
                    if endpoint(hs[i],k)*endpoint(hs[i+1],k)<0:boundaries.append(brentq(lambda h:endpoint(h,k),hs[i],hs[i+1],xtol=1e-9))
        crossings={}
        for rho_target in [3.7,11.2,21.7]:
            roots=[]
            for i in range(len(hs)-1):
                if values[i] is not None and values[i+1] is not None and (values[i][1]-rho_target)*(values[i+1][1]-rho_target)<0:
                    roots.append(brentq(lambda h:solution(h)[1]-rho_target,hs[i],hs[i+1],xtol=1e-9))
            crossings[rho_target]=roots
        # Exact crossing intervals, with any unresolved singular segment stated separately.
        cut=sorted([5.,150.]+boundaries+crossings[3.7]+crossings[21.7]);bands=[];finite=[]
        edges=sorted([5.,150.]+boundaries)
        for a,c in zip(edges[:-1],edges[1:]):
            if solution((a+c)/2) is not None:finite.append([a,c])
        for a,c in zip(cut[:-1],cut[1:]):
            sol=solution((a+c)/2)
            if sol is not None and 3.7<=sol[1]<=21.7:bands.append([a,c])
        for h,v in zip(hs,values):
            allrows.append(dict(id=rid,series=b['series'],size_mm=L,h_mm=h,status='finite' if v else 'no_positive_root',rho_soft=v[0] if v else None,rho_lung=v[1] if v else None,k=v[2] if v else None))
        summary=dict(id=rid,series=b['series'],size_mm=L,anchor_id=b['anchor_id'],Z60=z[0],ZL=z[1],h_CT_mean=float(next(t['h_mm'] for t in bs if t['h_statistic']=='mean')),h_CT_median=float(next(t['h_mm'] for t in bs if t['h_statistic']=='median')),finite_intervals_mm=finite,lung_reference_intervals_mm=bands,h_at_lung_11p2_mm=crossings[11.2],boundaries_mm=boundaries)
        for h in crossings[11.2]+[sum(x)/2 for x in bands]:
            sol=solution(h,65536);r1,r2,k=sol
            pred=[src.model._evaluate_n(r1,r2,h/1000,*src.model.geometry_from_size(s/1000),131072).z for s in [60,L]]
            residual=float(max(abs(np.array(pred)-z)));assert residual<1e-6,(rid,h,r1,r2,k,residual)
            checks.append(dict(id=rid,h_mm=h,rho_soft=r1,rho_lung=r2,max_residual_ohm=residual))
        summary['rho_soft_at_lung_11p2']=[solution(h)[0] for h in crossings[11.2]]
        summ.append(summary)
    dump('h_scan.csv',allrows);dump('checked_solutions.csv',checks)
    (OUT/'intervals.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2),encoding='utf-8')
    render(allrows,summ,checks)
    print(json.dumps(summ,ensure_ascii=False,indent=2))

def render(rows,summ,checks):
    plt.rcParams.update({'font.size':10,'svg.fonttype':'path'})
    figs=[]
    for series in ['bmstu','scorpion']:
        ss=[r for r in summ if r['series']==series];title='МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion'
        fig,ax=plt.subplots(figsize=(12,7));ys=np.arange(len(ss))
        for y,r in zip(ys,ss):
            for a,b in r['finite_intervals_mm']:ax.plot([a,b],[y,y],color='#b8cad5',lw=10,solid_capstyle='butt')
            for a,b in r['lung_reference_intervals_mm']:ax.plot([a,b],[y,y],color='#26834d',lw=10,solid_capstyle='butt');ax.text((a+b)/2,y-.16,f'{a:.2f}–{b:.2f}',ha='center',fontsize=9,color='#17632d')
            for h in r['h_at_lung_11p2_mm']:ax.scatter(h,y,color='black',marker='|',s=160,zorder=5)
            ax.scatter(r['h_CT_mean'],y+.12,color='#17658c',marker='o',s=45);ax.scatter(r['h_CT_median'],y-.12,color='#bd571c',marker='s',s=40)
            ax.text(max(r['h_CT_mean'],r['h_CT_median'])+1.4,y,f"{r['h_CT_mean']:.2f} / {r['h_CT_median']:.2f}",va='center',fontsize=9)
            if not r['finite_intervals_mm']:ax.text(20,y,'Нет решения при h=5–150 мм',va='center',fontsize=9)
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0],[0],color='#b8cad5',lw=7,label='Конечное положительное решение'),Line2D([0],[0],color='#26834d',lw=7,label='ρ лёгких 3,7–21,7 Ом·м'),Line2D([0],[0],color='black',marker='|',ls='',label='ρ лёгких 11,2 Ом·м'),Line2D([0],[0],color='#17658c',marker='o',ls='',label='КТ: среднее h'),Line2D([0],[0],color='#bd571c',marker='s',ls='',label='КТ: медиана h')],loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3,fontsize=9)
        ax.set_yticks(ys,[f"60/{r['size_mm']} · "+r['id'].replace('BMSTU-','').replace('SCV2-','') for r in ss]);ax.invert_yaxis();ax.set_xlim(0,90);ax.set_xlabel('h, мм');ax.grid(axis='x',alpha=.2);ax.set_title('Георгий · '+title+'\nДиапазоны h решения и сравнение с КТ; поиск 5–150 мм')
        fig.tight_layout(rect=[0,.1,1,1]);path=OUT/(series+'_intervals.svg');fig.savefig(path);fig.savefig(path.with_suffix('.png'),dpi=200);plt.close(fig);figs.append((title+' — интервалы',path))
        fig,axs=plt.subplots(3,3,figsize=(13,10),sharex=True,sharey=True)
        for ax,r in zip(axs.flat,ss):
            rr=[v for v in rows if v['id']==r['id']];yy=[v['rho_lung'] if v['rho_lung'] is not None else np.nan for v in rr]
            ax.plot([v['h_mm'] for v in rr],yy,color='#17658c');ax.axhspan(3.7,21.7,color='green',alpha=.1);ax.axhline(11.2,color='green',ls=':',lw=.8)
            ax.axvline(r['h_CT_mean'],color='#17658c',ls='--');ax.axvline(r['h_CT_median'],color='#bd571c',ls=':')
            for h in r['h_at_lung_11p2_mm']:ax.scatter(h,11.2,color='black',s=16);ax.annotate(f'h={h:.2f}',(h,11.2),xytext=(3,8),textcoords='offset points',fontsize=8)
            ax.set_title(f"60/{r['size_mm']} · "+r['id'].replace('BMSTU-','').replace('SCV2-',''),fontsize=10);ax.set_yscale('log');ax.set_ylim(.1,1000);ax.set_xlim(0,85);ax.grid(alpha=.15)
            if not r['finite_intervals_mm']:ax.text(.5,.5,'Нет положительных решений',ha='center',transform=ax.transAxes,fontsize=8)
        for ax in list(axs.flat)[len(ss):]:ax.set_visible(False)
        fig.supxlabel('h, мм (поиск выполнен до 150 мм)');fig.supylabel('ρ лёгких, Ом·м; логарифмическая шкала');fig.suptitle('Георгий · '+title+'\nЗависимость восстановленного ρ лёгких от h; вертикали — среднее и медианное h КТ');fig.tight_layout(rect=[.02,.02,1,.94]);path=OUT/(series+'_curves.svg');fig.savefig(path);fig.savefig(path.with_suffix('.png'),dpi=180);plt.close(fig);figs.append((title+' — зависимости',path))
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Георгий: поиск толщины h</title><style>body{font:17px/1.5 Arial;max-width:1250px;margin:auto;padding:25px}img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}td,th{border:1px solid #ccc;padding:7px}th{background:#edf3f6}.equation{margin:20px 0}@page{size:A4 landscape;margin:12mm}@media print{section{break-before:page}tr{break-inside:avoid}}</style><h1>Георгий: при каких h двуслойная модель допускает решение</h1><p>Для каждой пары 60/L обоих приборов изменяется одна общая h. Базовые ρ мягких тканей и лёгких определяются из двух измеренных импедансов. Поиск h выполнен от 5 до 150 мм с шагом 0,5 мм; переходы и пересечения с литературными ориентирами уточнены численным поиском корня. Выводы о наличии/отсутствии решения относятся к этому диапазону h.</p><p>«Физиологический диапазон» здесь означает только принятый литературный ориентир ρ лёгких 3,7–21,7 Ом·м из таблиц РФФИ, а не индивидуальную норму. Отдельно показано 11,2 Ом·м, приведённое для вдоха. Попадание в диапазон не проверяет истинность выбранной h или восстановленных тканевых параметров.</p>''']
    for title,path in figs:parts.append('<section><h2>'+title+'</h2><img src="data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()+'"></section>')
    parts.append('<h2>Метод и параметры</h2>')
    for t in [r'\frac{F_L(k,h)}{F_{60}(k,h)}=\frac{Z_L}{Z_{60}},\quad\rho_1=\frac{Z_{60}}{F_{60}(k,h)},\quad\rho_2=\rho_1\frac{1+k}{1-k}',r'-1<k<1,\quad\rho_1>0,\quad\rho_2>0']:parts.append(eq(t))
    parts.append('<p>Исходная функция — РФФИ (47), точечные электроды; a=L/2, b=L/4. Z — Ом, ρ — Ом·м, h/a/b — м, F — м⁻¹, k безразмерен. При каждом h решается исходная система, без фиксации ρ₁ равным кажущемуся ρ₆₀. Жир включён в эффективные мягкие ткани первого слоя; отдельные параметры жира, кости и сердца не вводятся. Пульсовые Δρ в этой проверке не рассчитываются.</p><p>Для ряда использованы 4096 членов, границы области решения уточнялись с 65536. Решения при ρ лёгких=11,2 и в середине каждого допустимого литературного интервала дополнительно проверены канонической прямой формулой со 131072 членами ряда; максимальная невязка '+f"{max(r['max_residual_ohm'] for r in checks):.3g}"+' Ом. Конечные интервалы имеют открытые границы там, где ρ₂ обращается в 0 или ∞; нижняя граница 5 мм означает предел проведённого поиска.</p><h2>Числа для каждой пары</h2>')
    def interval(v):return '; '.join(f'{a:.3f}–{b:.3f}' for a,b in v) or 'Нет в 5–150 мм'
    parts.append(tab(['Пара / запись','h конечного решения, мм','h при ρ₂=3,7–21,7, мм','h при ρ₂=11,2, мм','ρ₁ при ρ₂=11,2, Ом·м','КТ среднее / медиана, мм'],[[r['id'],interval(r['finite_intervals_mm']),interval(r['lung_reference_intervals_mm']),'; '.join(f'{h:.3f}' for h in r['h_at_lung_11p2_mm']) or 'Нет','; '.join(f'{v:.3f}' for v in r['rho_soft_at_lung_11p2']) or '—',f"{r['h_CT_mean']:.3f} / {r['h_CT_median']:.3f}"] for r in summ]))
    parts.append('<h2>Как интерпретировать сравнение с КТ</h2><p><b>Область ниже 5 мм остаётся нерешённой численно.</b> Расширение поиска до 0,1 мм выявило неустойчивые формальные корни около k=−1, не прошедшие прямую подстановку. Они исключены. Поэтому надпись «нет» относится только к 5–150 мм; она не исключает решения или литературного значения при меньшей h.</p><p>h в этой проверке — параметр плоской модели. КТ-значения — прежние средние и медианные глубины под большей сборкой пары по трёхмерным нормалям; их электрическая эквивалентность h не установлена. Уменьшение расчётной h может сделать лёгкие электрически доступнее для данной сборки и расширить диапазон отношений импедансов, но не означает, что анатомическое лёгкое действительно находится ближе.</p><p>У каждой пары имеется своя кривая решений. При трёх неизвестных ρ₁, ρ₂, h и двух импедансах единственная h не определяется: выбор ρ₂=11,2 добавляет литературное допущение. Если разные пары требуют несовместимых h или разные ρ при одинаковой анатомии, это аргумент против общего описания данных выбранной плоской моделью; подобрать отдельную h для каждого измерения ещё не значит подтвердить модель.</p><p>Сравнивать следует не только наличие корня, но и расхождение требуемой h с КТ, согласованность восстановленных ρ между размерами и неопределённость дыхательных состояний последовательных записей. Неверность физического размещения электродных сборок здесь не предполагается.</p><p>Источники: rfbr_pairs/solutions.csv (оба измеренных Z и h КТ), каноническая функция two_layer_model.py. Результаты: h_scan.csv, intervals.json, checked_solutions.csv. Код: georg_h_scan.py. HTML самодостаточен; все рисунки и формулы встроены.</p></html>')
    (OUT/'Георгий_h_решения_и_сравнение_КТ.html').write_text(''.join(parts),encoding='utf-8')
if __name__=='__main__':
    with threadpool_limits(1):main()
