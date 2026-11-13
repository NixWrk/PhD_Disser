"""Four requested figures: apparent and lung quantities for each participant."""
import sys,csv,json,base64,html,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from bs4 import BeautifulSoup
P=Path(__file__).resolve().parent;ROOT=P.parents[3]
sys.path.insert(0,str(ROOT/'Colab Notebooks'));sys.path.insert(0,str(P.parent))
import two_layer_model as model
from common import WORK,read,sha
TARGET=P/'Графики_двуслойная_h_среднее_медиана.html'
ASSETS=P/'four_figures';ASSETS.mkdir(exist_ok=True)
def fmt(v,d=2):return f'{float(v):,.{d}f}'.replace(',',' ').replace('.',',')
def image(p):return 'data:image/svg+xml;base64,'+base64.b64encode(p.read_bytes()).decode()

def main():
    with (P/'solutions.csv').open(encoding='utf-8-sig') as f:solutions=[r for r in csv.DictReader(f) if r['conversion']=='point']
    obs=[r for r in read(WORK/'observed.local.json')['records'] if not r['cross']]
    assert len(solutions)==66 and len(obs)==33
    assert all(int(r['h_profile_size_mm'])==max(60,int(r['size_mm'])) for r in solutions)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    figures=[];apparent=[]
    for subject in ['nik','georg']:
      person='Ник' if subject=='nik' else 'Георгий'
      for kind in ['apparent','lung']:
        fig,axes=plt.subplots(2,2,figsize=(12.2,8.8),sharex='col')
        captions=[]
        for col,series in enumerate(['bmstu','scorpion']):
          rr=sorted([r for r in obs if r['series']==series and r['subject']==subject],key=lambda r:(r['size_mm'],r['id']))
          group=[r for r in solutions if r['series']==series and r['subject']==subject]
          anchor=group[0]['anchor_id'];rho1=float(group[0]['rho_first_ohm_m']);x=np.arange(len(rr))
          label='МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion'
          axes[0,col].set_title(label+'\n'+('Кажущееся ρ каждого размера' if kind=='apparent' else 'ρ₁ из 60 мм = '+fmt(rho1,3)+' Ом·м'),fontsize=12,pad=16)
          labels=[]
          for r in rr:
            short=r['id'].replace('BMSTU-','').replace('SCV2-','')
            text=str(r['size_mm'])+'\n'+short
            if kind=='lung':
                h=[next(v['h_mm'] for v in group if v['id']==r['id'] and v['h_statistic']==s) for s in ['mean','median']]
                text+='\n'+fmt(h[0],2)+'\n'+fmt(h[1],2)
            labels.append(text)
          if kind=='apparent':
            baseline=[];pulse=[]
            for r in rr:
                a,b=model.geometry_from_size(r['size_mm']/1000);factor=model.apparent_resistivity(1,a,b)
                baseline.append(r['Z0_ohm']*factor)
                pulse.append(float(np.median(r['amplitudes_Z']))*factor if len(r['amplitudes_Z']) else np.nan)
                apparent.append(dict(id=r['id'],rho_apparent_ohm_m=baseline[-1],delta_apparent_median_p2p_ohm_m=pulse[-1]))
            for row,yy in enumerate([baseline,pulse]):
                ax=axes[row,col];ax.plot(x,yy,'o-',color='#195e83',ms=5,lw=1.2)
                for i,v in enumerate(yy):
                    if np.isfinite(v):
                        offset=10 if i%2==0 else (-17 if v>max(t for t in yy if np.isfinite(t))*.18 else 23)
                        ax.annotate(fmt(v,2 if row==0 else 4),(i,v),xytext=(0,offset),textcoords='offset points',ha='center',fontsize=9,color='#195e83',fontweight='bold')
                    else:ax.text(i,.12,'Нет циклов',transform=ax.get_xaxis_transform(),ha='center',rotation=90,fontsize=8)
                vals=[v for v in yy if np.isfinite(v)];ax.set_ylim(0,max(vals)*1.25)
          else:
            for stat,color,marker,ls in [('mean','#195e83','o','-'),('median','#b5571e','s','--')]:
                vv=[next(v for v in group if v['id']==r['id'] and v['h_statistic']==stat) for r in rr]
                for row,field in enumerate(['rho_lung_ohm_m','delta_lung_p2p_ohm_m']):
                    ax=axes[row,col];yy=[float(v[field]) if v[field] else np.nan for v in vv]
                    ax.plot(x,yy,color=color,marker=marker,ls=ls,ms=5,lw=1.3,label='h среднее' if stat=='mean' else 'h медианное')
                    for i,v in enumerate(yy):
                        if np.isfinite(v):
                            scale=max([float(t[field]) for t in group if t[field]]+[25 if row==0 else 0])
                            offset=12 if stat=='mean' else (-18 if v>scale*.15 else 30)
                            ax.annotate(fmt(v,2 if row==0 else 4),(i,v),xytext=(0,offset),textcoords='offset points',ha='center',fontsize=9,color=color,fontweight='bold',bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=.4))
            for i,r in enumerate(rr):
                statuses=[v['status'] for v in group if v['id']==r['id']]
                if 'positive_root' not in statuses:
                    msg='Опора 60 мм' if r['id']==anchor else 'Нет решения'
                    for ax in axes[:,col]:ax.text(i,.06,msg,transform=ax.get_xaxis_transform(),ha='center',rotation=90,fontsize=9,color='#606870')
            for row,field in enumerate(['rho_lung_ohm_m','delta_lung_p2p_ohm_m']):
                vals=[float(v[field]) for v in group if v[field]]
                axes[row,col].set_ylim(0,max(vals,default=25 if row==0 else 1)*1.32)
                if not vals:axes[row,col].text(.5,.65,'Нет положительных базовых решений' if row==0 else 'Δρ не вычисляется без базового решения',transform=axes[row,col].transAxes,ha='center',fontsize=10)
            axes[0,col].axhspan(3.7,21.7,color='#4c9669',alpha=.12)
            axes[0,col].axhline(11.2,color='#4c9669',lw=.9,ls=':')
            # Ensure reference band and the complete result range remain visible.
            axes[0,col].set_ylim(0,max(25,axes[0,col].get_ylim()[1]))
            axes[0,col].legend(loc='upper left',fontsize=9)
            captions.append(label+': опорная запись '+anchor+', ρ₁ = '+fmt(rho1,4)+' Ом·м.')
          for ax in axes[:,col]:
            ax.grid(alpha=.2);ax.set_xticks(x,labels,fontsize=8);ax.set_xlim(-.55,len(rr)-.45)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
          axes[1,col].set_xlabel('Размер, мм / запись'+('\nДве нижние строки: h среднее, затем медианное [мм]' if kind=='lung' else ''),fontsize=10)
        axes[0,0].set_ylabel('Кажущееся ρ, Ом·м' if kind=='apparent' else 'ρ лёгких, Ом·м')
        axes[1,0].set_ylabel('Размах кажущегося Δρ, Ом·м' if kind=='apparent' else 'Размах Δρ лёгких, Ом·м')
        title=person+' · '+('Кажущиеся ρ и пульсовое Δρ' if kind=='apparent' else 'Рассчитанные ρ и пульсовое Δρ лёгких')
        fig.suptitle(title,fontsize=16,y=.985)
        note=('Кажущиеся величины не зависят от h. Только запись 60 мм принята за свойства мягких тканей.' if kind=='apparent' else
              'Две линии: h среднее и h медианное. h вычислено под большей сборкой каждой пары. Оценки Δρ локальные.')
        fig.text(.5,.025,note,ha='center',fontsize=10)
        fig.subplots_adjust(left=.085,right=.985,top=.86,bottom=.20,hspace=.25,wspace=.20)
        key=subject+'_'+kind;fig.savefig(ASSETS/(key+'.svg'));fig.savefig(ASSETS/(key+'.png'),dpi=300);plt.close(fig)
        figures.append(dict(key=key,title=title,caption=' '.join(captions)))
    equations=[
      (r'a=L/2,\quad b=a/2,\quad K_L=\frac{1}{\pi}\left(\frac{1}{a-b}-\frac{1}{a+b}\right)=\frac{8}{3\pi L}',
       'L — расстояние между токовыми электродами [м]; a и b — половины токовой и измерительной баз [м]. K — геометрический коэффициент [м⁻¹]. Электроды точечные, порядок A–M–N–B.'),
      (r'\rho_{a,L}=Z_{0,L}/K_L,\quad\delta\rho_{a,L}(\varphi)=\delta Z_L(\varphi)/K_L,\quad\rho_1=\rho_{a,60}',
       'Z₀ — базовый импеданс [Ом]; δZ — пульсовая кривая [Ом]; φ — безразмерная фаза RR. ρa и δρa — кажущиеся величины [Ом·м]. На первом рисунке они приведены для каждого размера. Только 60 мм используется как гипотетическая оценка мягких тканей.'),
      (r'L_{\max}=\max(60\ {\rm mm},L),\quad\bar h=\frac{1}{N}\sum_{j=1}^{N}d_j,\quad h_{\rm med}=\operatorname{median}(d_1,\ldots,d_N)',
       'dⱼ — глубины до лёгкого на сохранённом КТ-профиле в пределах ±Lmax/2; N — число лучей. Среднее и медиана взяты под большей сборкой пары. На графиках h в мм, в электрической формуле — в метрах. Это прежние глубины по трёхмерным нормалям; их электрическая эквивалентность не установлена.'),
      (r'Z_L=\frac{\rho_1}{\pi}\left(\frac{1}{a-b}-\frac{1}{a+b}\right)+\frac{2\rho_1}{\pi}\sum_{n=1}^{\infty}k^n g_n',
       'Исходная функция из 30.01, формулы (4)–(5), two_layer_model.py. ρ₁ — сопротивление верхнего слоя [Ом·м], фиксированное по 60 мм; ZL — импеданс [Ом].'),
      (r'g_n=\frac{1}{\sqrt{(a-b)^2+(2nh)^2}}-\frac{1}{\sqrt{(a+b)^2+(2nh)^2}},\quad k=\frac{\rho_2-\rho_1}{\rho_2+\rho_1}',
       'gₙ имеет единицу м⁻¹; n — номер члена ряда; k безразмерен. ρ₂ — сопротивление единого лёгочного компартмента [Ом·м]. h задаётся отдельно средним и медианным значениями.'),
      (r'Z_L(k;\rho_1,h)=Z_{0,L},\quad -1<k<1,\qquad \rho_2=\rho_1\frac{1+k}{1-k}',
       'Решается равенство по k; затем вычисляется ρ₂. Произвольных ограничений 0,1–100 Ом·м нет. При измерении вне области значений функции положительного решения нет: вместо числа это подписано на графике. Базовые решения проверены обратной подстановкой.'),
      (r'T=\sum_{n=1}^{\infty}n k^{n-1}g_n,\quad S_2=\frac{4\rho_1^2T}{\pi(\rho_1+\rho_2)^2},\quad S_1=\frac{Z_L}{\rho_1}-\frac{4\rho_1\rho_2T}{\pi(\rho_1+\rho_2)^2}',
       'S₁ = ∂Z/∂ρ₁ и S₂ = ∂Z/∂ρ₂ — чувствительности [м⁻¹] в найденной базовой точке; T имеет единицу м⁻¹. Геометрия фиксирована.'),
      (r'\delta\rho_1(\varphi)=\frac{\delta Z_{60}(\varphi)}{K_{60}},\quad\delta\rho_2(\varphi)=\frac{\delta Z_L(\varphi)-S_1\delta\rho_1(\varphi)}{S_2}',
       'δρ₁ и δρ₂ — локальные пульсовые изменения [Ом·м]. Используются медианные кривые, приведённые к RR; разновременные записи не становятся физически синхронными. При отсутствии базового решения δρ₂ не вычисляется.'),
      (r'A_2=\max_\varphi\delta\rho_2-\min_\varphi\delta\rho_2,\quad A_a=\operatorname{median}_i\left(\max_\varphi\delta\rho_{a,i}-\min_\varphi\delta\rho_{a,i}\right)',
       'На пульсовых графиках показаны положительные размахи [Ом·м]. Для кажущихся величин — медиана размахов отдельных циклов i; для лёгких — размах восстановленной кривой. Эти статистики различаются. Ненадёжность исходных 60-мм пульсов Scorpion сохраняется.')]
    css='body{font:16px Arial;line-height:1.45;background:#eef1f3;margin:0;color:#18242b}section,nav{max-width:1250px;margin:20px auto;background:white;padding:24px}.chart img{width:100%}.eq img{max-width:100%;max-height:90px}.eq{margin:20px 0}h2{font-size:21px}button{padding:10px}@page{size:A4 landscape;margin:10mm}@media print{section{margin:0;padding:0;break-after:page}.chart h2{display:none}.chart img{max-height:173mm;object-fit:contain}.chart p{font-size:9pt}nav{display:none}.methods{break-after:auto}.eq{break-inside:avoid}}'
    doc=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Четыре графика: кажущиеся величины и лёгкие</title><style>'+css+'</style><body><nav><button onclick="window.print()">Печатать</button><p>Четыре рисунка: два для Ника и два для Георгия. В каждом — две серии; сверху базовое ρ, снизу пульсовой размах Δρ. Расчёт полностью по исходной плоской модели с точечными электродами. Опора 60 мм принята за мягкие ткани как гипотеза. <a href="#formulas">Формулы и единицы</a>.</p></nav>']
    for v in figures:doc.append('<section class="chart"><h2>'+html.escape(v['title'])+'</h2><img src="'+image(ASSETS/(v['key']+'.svg'))+'"><p>'+html.escape(v['caption'])+'</p></section>')
    doc.append('<section class="methods" id="formulas"><h2>Формулы расчёта и определение h</h2>')
    for n,(expr,description) in enumerate(equations,1):
        path=ASSETS/f'equation_{n}.svg';math_to_image('$'+expr+'$',path,prop=FontProperties(size=14),format='svg')
        doc.append('<div class="eq"><b>'+str(n)+'.</b><p><img src="'+image(path)+'"></p><p>'+html.escape(description)+'</p></div>')
    doc.append('<p>Зелёная полоса 3,7–21,7 Ом·м и пунктир 11,2 Ом·м — ориентиры базового ρ лёгких из таблиц РФФИ 2021, предоставленных автором; это не индивидуальная норма. Для пульсового Δρ диапазон не задан. Исходные дыхательные окна не изменялись. Повторы одного размера используют общий КТ-профиль области; отдельная геометрия повторов отсутствует.</p></section></body></html>')
    document=''.join(doc);TARGET.write_text(document,encoding='utf-8')
    with zipfile.ZipFile(P/'Графики_PNG_SVG.zip','w',zipfile.ZIP_DEFLATED) as z:
        for v in figures:
            for ext in ['.png','.svg']:z.write(ASSETS/(v['key']+ext),v['key']+ext)
    soup=BeautifulSoup(document,'html.parser');assert len(soup.select('.chart'))==4 and not soup.select('table,script[src],link[href]')
    assert all(x['src'].startswith('data:') for x in soup.select('img'))
    check=dict(figures=figures,formula_groups=9,observations=33,lung_cases=66,h_from_larger_array_verified=True,
               solutions_sha256=sha(P/'solutions.csv'),observed_sha256=sha(WORK/'observed.local.json'),standalone=True)
    (P/'four_figures_verification.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    print('4 figures; 9 formula groups; h=max(60,L) verified for all 66 displayed cases')
if __name__=='__main__':main()
