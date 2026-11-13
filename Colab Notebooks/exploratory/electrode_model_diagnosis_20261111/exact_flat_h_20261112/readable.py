"""Render the saved results with explicit numbers, without recalculation."""
import csv,json,base64,hashlib,zipfile,html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from bs4 import BeautifulSoup
P=Path(__file__).resolve().parent
TARGET=P/'Графики_двуслойная_h_среднее_медиана.html'
def number(v,depth=False):
    v=float(v)
    digits=2 if depth or abs(v)>=1 else 4
    return f'{v:,.{digits}f}'.replace(',',' ').replace('.',',')
def main():
    source=P/'solutions.csv';before=hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    old=BeautifulSoup(TARGET.read_text(encoding='utf-8'),'html.parser')
    intro=str(next(s for s in old.select('section') if 'chart' not in s.get('class',[]))).replace('а причина показана на нижней полосе','а причина подписана вместо значения')
    assets=P/'readable';assets.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    figures=[]
    for series in ['bmstu','scorpion']:
      for subject in ['nik','georg']:
        group=[r for r in rows if r['series']==series and r['subject']==subject]
        ids=sorted(set(r['id'] for r in group),key=lambda rid:(int(next(r['size_mm'] for r in group if r['id']==rid)),rid))
        person='Ник' if subject=='nik' else 'Георгий'
        title=person+' · '+('МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion')
        tasks=[('point','h_mm','Глубина h','мм')]+[(conv,field,label,'Ом·м') for conv in ['point','CT'] for field,label in [('rho_lung_ohm_m','Базовое ρ лёгких'),('delta_lung_p2p_ohm_m','Пульсовой размах Δρ лёгких')]]
        for conv,field,label,unit in tasks:
            isdepth=field=='h_mm';ispulse=field.startswith('delta')
            fig,axes=plt.subplots(1,2,figsize=(11.6,max(5.5,2.8+.5*len(ids))),sharex=True,sharey=True)
            values=[float(r[field]) for r in group if r['conversion']==conv and r[field]]
            cutoff=10 if ispulse else 100
            normal=values if isdepth else [v for v in values if v<=cutoff]
            maximum=max(normal,default=1 if ispulse else 25)
            xmax=maximum*1.35 if ispulse or isdepth else max(25,maximum*1.35)
            xmin=0
            if isdepth:xmin=max(0,min(values)-2);xmax=max(values)+3
            for ax,stat,color in zip(axes,['mean','median'],['#165f8b','#b45a18']):
                ax.set_title('При среднем h' if stat=='mean' else 'При медианном h',fontsize=14,pad=14)
                if not isdepth and not ispulse:
                    ax.axvspan(3.7,21.7,color='#4c9669',alpha=.12)
                    ax.axvline(11.2,color='#4c9669',ls=':',lw=1)
                for i,rid in enumerate(ids):
                    r=next(r for r in group if r['id']==rid and r['conversion']==conv and r['h_statistic']==stat)
                    value=r[field]
                    if value:
                        v=float(value)
                        if isdepth or v<=cutoff:
                            ax.scatter(v,i,color=color,s=45,zorder=3)
                            ax.annotate(number(v,isdepth),(v,i),xytext=(9,0),textcoords='offset points',va='center',fontsize=12,fontweight='bold',color=color)
                        else:
                            ax.annotate('',xy=(xmax*.97,i),xytext=(xmax*.76,i),arrowprops=dict(arrowstyle='->',color='#b32237',lw=1.6))
                            ax.text(.03,i,number(v)+' — вне шкалы',transform=ax.get_yaxis_transform(),va='center',fontsize=11,color='#b32237',fontweight='bold')
                        if ispulse and r['pulse_all_phases_positive']=='False':
                            ax.text(.03,i+.25,'Линейный результат непригоден: ρ + δρ ≤ 0',transform=ax.get_yaxis_transform(),va='center',fontsize=8.8,color='#b32237')
                    else:
                        status=r['status']
                        msg={'anchor_only':'Опора 60 мм', 'above_positive_range':'Нет решения: Z выше области функции',
                             'below_positive_range':'Нет решения: Z ниже области функции','endpoint_unresolved':'Предел не разрешён численно',
                             'positive_root':'Нет пригодной пульсовой кривой'}[status]
                        ax.text(.03,i,msg,transform=ax.get_yaxis_transform(),va='center',fontsize=9.7,color='#49525a')
                    ax.axhline(i+.5,color='#dae0e4',lw=.65,zorder=0)
                ax.set(xlim=(xmin,xmax),ylim=(len(ids)-.4,-.7),xlabel=label+', '+unit)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
                ax.grid(axis='x',alpha=.17)
            axes[0].set_yticks(range(len(ids)),[str(next(r['size_mm'] for r in group if r['id']==rid))+' мм · '+rid.replace('BMSTU-','').replace('SCV2-','') for rid in ids],fontsize=11)
            first=next(r['rho_first_ohm_m'] for r in group if r['conversion']==conv)
            subtitle='Среднее и медиана глубины под каждой сборкой' if isdepth else 'Задано ρ₁ = '+number(first)+' Ом·м; опора 60 мм по '+('исходной плоской модели' if conv=='point' else 'КТ / CEM')
            fig.suptitle(title+'\n'+label,fontsize=15,y=.985)
            fig.text(.5,.885,subtitle,ha='center',fontsize=11)
            note='Числа у точек — h, мм. Два столбца используют одну и ту же шкалу.' if isdepth else (
                'Размах = max δρ − min δρ. Красные значения сохранены полностью; за пределом шкалы показана стрелка.' if ispulse else
                'Линейная шкала. Полоса РФФИ: 3,7–21,7 Ом·м; пунктир: 11,2 Ом·м. Это литературные ориентиры.')
            fig.text(.5,.025,note,ha='center',fontsize=9)
            fig.subplots_adjust(left=.19,right=.975,top=.80,bottom=.13,wspace=.16)
            key=f'{series}_{subject}_{conv}_{field}'
            fig.savefig(assets/(key+'.svg'));fig.savefig(assets/(key+'.png'),dpi=300);plt.close(fig)
            figures.append(dict(key=key,title=title+' · '+label,source=conv,field=field))
    css='body{margin:0;font:16px Arial;line-height:1.45;color:#17222b;background:#edf1f4}section{max-width:1200px;margin:20px auto;padding:24px;background:white}img{display:block;width:100%}h2{font-size:20px}nav{max-width:1200px;margin:20px auto}button{padding:9px}a{color:#165f8b}@page{size:A4 landscape;margin:10mm}@media print{body{background:white}section{margin:0;padding:0;break-after:page}section.chart h2{display:none}img{max-height:187mm;object-fit:contain}nav,button{display:none}}'
    doc=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Читаемые графики ρ и Δρ</title><style>'+css+'</style><body>',
         '<nav><button onclick="window.print()">Печатать</button><p>Каждая величина вынесена на отдельный рисунок. Значения подписаны у точек. В каждом рисунке слева среднее h, справа медианное h. Все шкалы линейные.</p></nav>']
    doc.append('<nav>'+ ' · '.join('<a href="#'+i['key']+'">'+html.escape(i['title'].split(' · Глубина')[0])+'</a>' for i in figures if i['field']=='h_mm')+'</nav>')
    for item in figures:
        data=base64.b64encode((assets/(item['key']+'.svg')).read_bytes()).decode()
        doc.append('<section class="chart" id="'+item['key']+'"><h2>'+html.escape(item['title'])+'</h2><img alt="'+html.escape(item['title'])+'" src="data:image/svg+xml;base64,'+data+'"></section>')
    doc.append(intro+'</body></html>');TARGET.write_text(''.join(doc),encoding='utf-8')
    with zipfile.ZipFile(P/'Графики_PNG_SVG.zip','w',zipfile.ZIP_DEFLATED) as z:
        for item in figures:
            for ext in ['.png','.svg']:z.write(assets/(item['key']+ext),item['key']+ext)
    soup=BeautifulSoup(''.join(doc),'html.parser')
    assert len(figures)==20 and len(soup.select('img'))==20
    assert not soup.select('table,script[src],link[href]')
    assert all(x['src'].startswith('data:') for x in soup.select('img'))
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    (P/'readable_verification.json').write_text(json.dumps(dict(figures=figures,solutions_sha256=before,numerical_results_changed=False,all_axes_linear=True,all_finite_values_labelled=True,standalone=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print('20 labelled figures; 40 PNG/SVG files; original calculation unchanged')
if __name__=='__main__':main()
