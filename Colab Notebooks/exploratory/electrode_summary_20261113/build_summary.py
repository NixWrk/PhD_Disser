"""Freeze the electrode study and render tissue sensitivity shares at every size."""
import csv,json,hashlib,base64
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;E=P.parent
SOURCE=E/'electrode_model_diagnosis_20261111/sensitivity_all_placements.csv'
EXTENDED=E/'back_placements_20261111/extended_sensitivity.csv'
SIZES=list(range(60,141,10))+[160,180,200]
TISSUES=['soft_background','fat','lung','bone','heart']
NAMES=['Мягкие ткани¹','Жир','Лёгкие','Кость','Сердечная область']
COLORS=['#4682a9','#e7b447','#499e69','#969aa1','#c56969']
PLACEMENTS=[('bmstu_lateral','Боковая · МГТУ'),('scorpion_lateral','Боковая · Scorpion'),('back_right','Спина · справа'),('back_left','Спина · слева'),('ttrkg','ТТРКГ²')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    with SOURCE.open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
    assert len(rr)==350
    with EXTENDED.open(encoding='utf-8-sig') as f:rr+=list(csv.DictReader(f))
    assert len(rr)==410
    figures=[];verified=[]
    plt.rcParams.update({'font.size':10,'svg.fonttype':'path'})
    for size in SIZES:
        fig,(ax,tableax)=plt.subplots(2,1,figsize=(12,9),gridspec_kw={'height_ratios':[3,2]})
        labels=[];vals=[];signed=[];missing=[]
        for person,pname in [('nik','Ник'),('georg','Георгий')]:
          for placement,label in (PLACEMENTS if size<=140 else PLACEMENTS[2:4]):
            labels.append(pname+' · '+label)
            rows=[r for r in rr if r['subject']==person and r['placement']==placement and int(r['size_mm'])==size]
            if not rows:vals.append([np.nan]*5);signed.append([np.nan]*5);missing.append(len(labels)-1);continue
            assert len(rows)==5
            J=np.array([float(next(r for r in rows if r['tissue']==t)['J_logrho_ohm']) for t in TISSUES])
            share=abs(J)/abs(J).sum()*100
            recorded=[float(next(r for r in rows if r['tissue']==t)['absolute_J_share_pct']) for t in TISSUES]
            assert np.allclose(share,recorded,atol=1e-9)
            assert all(np.isclose(float(r['J_logrho_ohm']),float(r['rho_ohm_m'])*float(r['dZ_drho_per_m']),rtol=1e-10) for r in rows)
            vals.append(share);signed.append(J);verified.append((person,placement,size))
        vv=np.array(vals);left=np.zeros(len(labels));y=np.arange(len(labels))
        for j,(name,color) in enumerate(zip(NAMES,COLORS)):
            v=np.nan_to_num(vv[:,j]);ax.barh(y,v,left=left,color=color,label=name,edgecolor='white',linewidth=.4)
            for i,n in enumerate(v):
                if n>=6:ax.text(left[i]+n/2,i,f'{n:.1f}%'.replace('.',','),ha='center',va='center',fontsize=9)
            left+=v
        for i in missing:ax.text(2,i,'Нет сохранённого расчёта для этого размера',va='center',fontsize=9,color='#666')
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Доля модуля чувствительности к одинаковому относительному изменению ρ, %');ax.grid(axis='x',alpha=.15)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=5,fontsize=9)
        tableax.axis('off')
        cells=[[f'{v:.3f}'.replace('.',',') if np.isfinite(v) else '—' for v in row] for row in vv]
        table=tableax.table(cellText=cells,rowLabels=labels,colLabels=NAMES,loc='center',cellLoc='right',colColours=COLORS)
        table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.45)
        fig.suptitle(f'Размер {size} мм · чувствительность ко всем пяти тканевым областям',fontsize=15,y=.99)
        note='¹ Мягкие ткани без отдельно выделенной жировой ткани.'
        if size<=140:note+=' ² Размер сопутствующей боковой сборки; ТТРКГ не масштабируется.'
        fig.text(.5,.018,note+'\nДоли чувствительности не являются долями измеренного Z или пульсового сигнала. Все ρ фиксированы в общей базе.',ha='center',fontsize=9)
        fig.tight_layout(rect=[.13,.07,1,.94]);svg=P/f'sensitivity_{size:03}.svg';fig.savefig(svg);fig.savefig(svg.with_suffix('.png'),dpi=220);plt.close(fig);figures.append(svg)
    # Keep the signed and dimensional source with the reader-facing artifact.
    with (P/'sensitivity_source.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    body=(P/'ИТОГИ_И_ВЫВОДЫ.md').read_text(encoding='utf-8')
    import html
    paragraphs=[]
    for block in body.split('\n\n'):
        if block.startswith('# '):paragraphs.append('<h1>'+html.escape(block[2:])+'</h1>')
        elif block.startswith('## '):paragraphs.append('<h2>'+html.escape(block[3:])+'</h2>')
        elif block.startswith('- '):paragraphs.append('<ul>'+''.join('<li>'+html.escape(line[2:])+'</li>' for line in block.splitlines())+'</ul>')
        else:paragraphs.append('<p>'+html.escape(block)+'</p>')
    parts=['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Итоги исследования электродных сборок</title><style>body{font:17px/1.5 Arial;max-width:1250px;margin:auto;padding:25px}h2{margin-top:32px}img{width:100%}section{margin-top:35px}@page{size:A4 landscape;margin:12mm}@media print{section{break-before:page}button{display:none}h2{break-after:avoid}}</style><button onclick="window.print()">Печатать</button>'+''.join(paragraphs)]
    for svg in figures:parts.append('<section><h2>Размер '+str(int(svg.stem.split('_')[1]))+' мм</h2><img src="data:image/svg+xml;base64,'+base64.b64encode(svg.read_bytes()).decode()+'"></section>')
    parts.append('<style>@media print{body{padding:0}section{break-inside:avoid;margin:0}section h2{margin:0 0 3mm}section img{max-height:170mm;object-fit:contain}}</style></html>');(P/'Итоги_и_влияние_тканей_все_размеры.html').write_text(''.join(parts),encoding='utf-8')
    verification=dict(source_sha256=sha(SOURCE),extended_source_sha256=sha(EXTENDED),code_sha256=sha(Path(__file__)),source_rows=len(rr),verified_combinations=len(verified),figures=len(figures),sizes_mm=SIZES,missing_are_not_interpolated=True)
    (P/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(verification,ensure_ascii=False))
if __name__=='__main__':main()
