"""Print figures from frozen results; no forward or inverse model is executed."""
import csv
import json
import sys
import textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, SymLogNorm
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent
sys.path.insert(0,str(SOURCE))
from common import ROOT,WORK,BACK,BACK_SUBDIR,read,sha

FIG=HERE/'figures';FIG.mkdir(parents=True,exist_ok=True)
PEOPLE={'nik':'Ник','georg':'Георгий'}
SERIES={'bmstu':'МГТУ / реокардиомонитор','scorpion':'Scorpion'}
TISSUES=['soft_background','lung','bone','heart','fat']
TITLES=['Мягкие ткани','Лёгкие','Кость','Сердце','Жир']
COLORS=['#195e83','#bc581b','#398361','#875d94','#555555']
MARKERS=['o','s','^','D','x']
STYLES=['-','--','-.',':',(0,(5,2,1,2))]
PLACEMENTS=['bmstu_lateral','scorpion_lateral','back_right','back_left','ttrkg']
PLACEMENT_LABELS=['Бок · МГТУ','Бок · Scorpion','Спина справа','Спина слева','ТТРКГ*']
MATERIAL_COLORS=['#b4cbd7','#397356','#d0c9b7','#9f6d76','#e0bb74']
FILES=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
    'axes.labelsize':10,'legend.fontsize':8.5,'xtick.labelsize':9,'ytick.labelsize':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
    'savefig.facecolor':'white','figure.facecolor':'white','svg.fonttype':'path',
    'pdf.fonttype':42,'axes.unicode_minus':True})


def rows(name,folder=SOURCE):
    path=folder/name;FILES.append(path)
    return list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))


def data(path):
    FILES.append(path);return read(path)


def num(x):
    return float(x) if x not in ['',None] else np.nan


def fmt(x,d=3):
    return f'{x:.{d}g}'.replace('.',',').replace('-', '−')


def axes_style(ax):
    ax.grid(alpha=.25,lw=.5);ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v,4)))


def save(fig,name):
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight',pad_inches=.08)
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def workflow():
    fig,ax=plt.subplots(figsize=(7.1,4.6));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    boxes=[(.03,.68,.42,.24,'Измерения','Z₀ и пульсовое ΔZ\nНик и Георгий; две серии'),
           (.55,.68,.42,.24,'Индивидуальная КТ / FEM','Геометрия и пять тканей\nСигналы и чувствительности'),
           (.03,.33,.42,.24,'Гипотезы\nобратного расчёта','Плоские слои; объединение жира;\nподстановка показаний 60 мм'),
           (.55,.33,.42,.24,'Проверка на известных\nρ и Δρ','Задать свойства → получить Z\n→ восстановить свойства'),
           (.17,.02,.66,.23,'Критерий','Сохранить тканевые ρ и пульсовые Δρ;\nоценить смешение вкладов и ограничения')]
    for x,y,w,h,title,body in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.01,rounding_size=.01',facecolor='#f7f8fa',edgecolor='#526574',lw=.9))
        ax.text(x+w/2,y+h-.03,title,ha='center',va='top',fontsize=10,weight='bold',linespacing=1.15)
        ax.text(x+w/2,y+h-(.13 if '\n' in title else .10),body,ha='center',va='top',fontsize=9,linespacing=1.3)
    for a,b in [((.24,.68),(.24,.58)),((.76,.68),(.76,.58)),((.45,.45),(.54,.45)),((.24,.32),(.40,.26)),((.76,.32),(.60,.26))]:
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#526574',lw=1.1))
    save(fig,'01_study_logic')


def apparent():
    rr=rows('apparent_values.csv')
    for series in SERIES:
        for subject in PEOPLE:
            group=[r for r in rr if r['series']==series and r['subject']==subject]
            fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True)
            for n,variant in enumerate(dict.fromkeys(r['variant'] for r in group)):
                selected=sorted([r for r in group if r['variant']==variant],key=lambda r:int(r['size_mm']))
                cross=selected[0]['cross']=='True';c=COLORS[n%5];marker='X' if cross else MARKERS[n%5]
                label=variant.replace('Боковая при пробе взаимности ТТРКГ','Проба взаимности ТТРКГ')
                for col,model in enumerate(['CT','flat']):
                    a=[r for r in selected if r['rho_'+model]]
                    axes[0,col].plot([int(r['size_mm']) for r in a],[num(r['rho_'+model]) for r in a],marker=marker,ms=4,color=c,ls=STYLES[n%5],lw=1.1,label=label)
                    a=[r for r in selected if r[f'delta_rho_{model}_median']]
                    if a:
                        vals=np.array([[num(r[f'delta_rho_{model}_{q}']) for q in ['q25','median','q75']] for r in a])
                        axes[1,col].errorbar([int(r['size_mm']) for r in a],vals[:,1],yerr=[vals[:,1]-vals[:,0],vals[:,2]-vals[:,1]],marker=marker,ms=4,color=c,ls=STYLES[n%5],lw=1.1,capsize=2)
            for col,title in enumerate(['Однородная КТ / CEM','Однородное полупространство']):
                axes[0,col].set_title(title,fontsize=10);axes[0,col].set_ylabel('Кажущееся ρ, Ом·м')
                axes[1,col].set_ylabel('Размах кажущегося Δρ, Ом·м');axes[1,col].set_xlabel('Размер сборки, мм')
            for ax in axes.flat:axes_style(ax);ax.set_xticks([50,60,80,100,120,140])
            handles,labels=axes[0,1].get_legend_handles_labels()
            fig.legend(handles,labels,loc='lower center',ncol=2 if len(labels)>2 else 1,fontsize=8)
            fig.tight_layout(rect=[0,.11 if len(labels)>2 else .07,1,1])
            save(fig,f'apparent_{series}_{subject}')


def lateral_flat():
    rr=[r for r in rows('summary.csv',SOURCE.parent/'flat_ct_comparison_20261111') if r['CT_median_proxy']=='True']
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.0))
    labels=[]
    for i,r in enumerate(rr):
        labels.append(('МГТУ' if r['series']=='bmstu' else 'Scorpion')+'\n'+PEOPLE[r['subject']])
        for ax,key,truth in [(axes[0],'rho_lung','truth_rho_lung'),(axes[1],'pulse_nonlinear_lung','pulse_true_lung')]:
            ax.scatter(i-.12,num(r[truth]),marker='o',facecolor='white',edgecolor='#222',s=45,label='Задано' if i==0 else None,zorder=4)
            bound=r['lung_at_search_bound']=='True'
            if key=='pulse_nonlinear_lung' and bound:ax.text(i+.10,0,'граница',rotation=90,ha='center',va='bottom',fontsize=8,color='#8d2424');continue
            ax.scatter(i+.12,num(r[key]),marker='^' if bound else 's',c='#a64527',s=45,label='Восстановлено' if i==0 else None,zorder=4)
        axes[0].text(i+.12,num(r['rho_lung'])*1.28,fmt(num(r['rho_lung'])),ha='center',fontsize=8)
    axes[0].set_yscale('log');axes[0].set_ylabel('ρ лёгких, Ом·м');axes[0].set_ylim(.065,180)
    axes[0].legend(fontsize=8)
    axes[1].set_yscale('symlog',linthresh=.03);axes[1].set_ylabel('Δρ лёгких между состояниями, Ом·м');axes[1].axhline(0,color='gray',lw=.6)
    for ax in axes:axes_style(ax);ax.set_xticks(range(len(rr)),labels,fontsize=8);ax.margins(x=.14)
    fig.tight_layout();save(fig,'lateral_flat_known_truth')


def back_placement():
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.6))
    for ax,subject in zip(axes,['nik','georg']):
        path=SOURCE.parent/'back_placements_20261111'/f'{subject}_back_view.png';FILES.append(path)
        ax.imshow(plt.imread(path));ax.axis('off');ax.set_title(PEOPLE[subject])
    fig.tight_layout();save(fig,'back_placements')


def planes():
    for subject in PEOPLE:
        info=data(WORK/f'{subject}_planes.local.json');plan=data(BACK/subject/BACK_SUBDIR[subject]/'plan.local.json')
        for side in ['right','left']:
            path=WORK/f'{subject}_{side}_plane.npz';FILES.append(path);a=np.load(path)
            p=info['placements'][side];origin=np.array(p['plane']['origin_lps_mm']);s=a['s_mm'];d=a['d_mm']
            fig,(ax,bottom)=plt.subplots(2,1,figsize=(7.1,5.35),sharex=True,gridspec_kw={'height_ratios':[3.1,1]})
            extent=[s.min(),s.max(),d.max(),d.min()];ax.imshow(a['HU'],cmap='gray',vmin=-1000,vmax=400,extent=extent,aspect='equal')
            ax.imshow(np.ma.masked_less(a['tissue'],0),cmap=ListedColormap(MATERIAL_COLORS),vmin=-.5,vmax=4.5,extent=extent,alpha=.42,aspect='equal',interpolation='nearest')
            ss,dd=np.meshgrid(s,d);ax.contour(ss,dd,a['tissue']==1,levels=[.5],colors='#16a3c3',linewidths=1)
            xyz=a['points_lps_mm'];normals=a['inward_lps'];h=a['h_plane_mm']
            for i in range(0,len(h),20):
                start=xyz[i];end=start+normals[i]*h[i]
                ax.plot([start[2]-origin[2],end[2]-origin[2]],[origin[1]-start[1],origin[1]-end[1]],color='#ac293b',lw=.9)
            contact=next(c for c in plan['contacts'] if c['side']==side and c['size_mm']==140)
            for point,label in zip(contact['centres_lps_mm'],['A','M','N','B']):
                ax.scatter(point[2]-origin[2],origin[1]-point[1],s=40,c='white',edgecolor='black',zorder=6)
                ax.annotate(label,(point[2]-origin[2],origin[1]-point[1]),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.6))
            ax.set_ylim(110,-22);ax.set_ylabel('Смещение внутрь, мм')
            bottom.plot(xyz[:,2]-origin[2],h,color='#ac293b',label='Расстояние до лёгкого')
            median=p['h_by_size']['140']['median_mm'];bottom.axhline(median,color='#333',ls='--',label=f'Медиана h = {fmt(median)} мм')
            bottom.set(xlim=(-105,105),xlabel='Продольная координата от середины сборки, мм',ylabel='Глубина, мм');axes_style(bottom)
            bottom.legend(fontsize=8,loc='upper left')
            fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(MATERIAL_COLORS,TITLES)],ncol=5,loc='lower center',fontsize=8)
            fig.tight_layout(rect=[0,.06,1,1]);fig.canvas.draw()
            upper_position=ax.get_position();lower_position=bottom.get_position()
            bottom.set_position([upper_position.x0,lower_position.y0,upper_position.width,lower_position.height])
            save(fig,f'plane_{subject}_{side}')


def sensitivity():
    rr=rows('sensitivity_all_placements.csv')
    for subject in PEOPLE:
        for metric,label,tag in [('absolute_J_share_pct','Доля |∂Z/∂lnρ|, %','share'),('dZ_drho_per_m','∂Z/∂ρ, 1/м','absolute')]:
            fig,axes=plt.subplots(3,2,figsize=(7.1,6.1),sharex=True)
            for k,tissue in enumerate(TISSUES):
                ax=axes.flat[k]
                for i,(placement,name) in enumerate(zip(PLACEMENTS,PLACEMENT_LABELS)):
                    selected=sorted([r for r in rr if r['subject']==subject and r['tissue']==tissue and r['placement']==placement],key=lambda r:int(r['size_mm']))
                    ax.plot([int(r['size_mm']) for r in selected],[num(r[metric]) for r in selected],color=COLORS[i],ls=STYLES[i],marker=MARKERS[i],ms=3,lw=1.2,label=name)
                ax.set_title(TITLES[k]);ax.set_ylabel(label,fontsize=9);ax.set_xticks([60,80,100,120,140]);axes_style(ax);ax.axhline(0,color='gray',lw=.6)
                if k>=3:ax.set_xlabel('Размер сборки, мм')
            legendax=axes.flat[5];legendax.axis('off');handles,names=axes.flat[0].get_legend_handles_labels()
            legendax.legend(handles,names,loc='upper left',fontsize=9,frameon=False)
            legendax.text(.02,.14,'* Для ТТРКГ по оси X указан\nразмер сопутствующей боковой\nсборки; ТТРКГ не масштабируется.',fontsize=8.3,transform=legendax.transAxes,va='top')
            fig.tight_layout();save(fig,f'sensitivity_{tag}_{subject}')
    fig,ax=plt.subplots(figsize=(7.1,4.5));left=np.zeros(8);labels=[]
    cases=[(s,p) for s in PEOPLE for p in PLACEMENTS[:4]]
    for s,p in cases:labels.append(PEOPLE[s]+' · '+PLACEMENT_LABELS[PLACEMENTS.index(p)])
    for k,tissue in enumerate(TISSUES):
        vals=[num(next(r for r in rr if r['subject']==s and r['placement']==p and r['size_mm']=='60' and r['tissue']==tissue)['absolute_J_share_pct']) for s,p in cases]
        ax.barh(np.arange(8),vals,left=left,color=MATERIAL_COLORS[k],edgecolor='#444',lw=.4,hatch=['','//','..','xx','\\\\'][k],label=TITLES[k]);left+=vals
    axes_style(ax);ax.set_yticks(range(8),labels);ax.invert_yaxis();ax.set(xlim=(0,100),xlabel='Доля |∂Z/∂lnρ|, % при размере 60 мм')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5,fontsize=8);fig.tight_layout();save(fig,'sensitivity_60mm')


def controlled_CT():
    rr=rows('electrode_and_tissue_controls.csv');rr=[r for r in rr if r['h_rule']=='plane_common_h']
    base=[r for r in rr if r['condition']=='cem']
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.2))
    for i,r in enumerate(base):
        axes[0].scatter(i,num(r['rho_lung']),s=50,marker='^' if r['boundary_lung']=='True' else 'o',facecolor='white',edgecolor='#a64527',lw=1.4)
        axes[0].text(i,num(r['rho_lung'])*1.15,fmt(num(r['rho_lung'])),ha='center',fontsize=9)
        if r['boundary_lung']=='True':axes[1].text(i,-.012,'граница',ha='center',rotation=90,color='#8d2424',fontsize=8)
        else:
            v=num(r['delta_rho_lung']);axes[1].scatter(i,v,c='#a64527',s=40)
            axes[1].annotate(fmt(v,3),(i,v),xytext=(0,9 if v < -1 else -15),textcoords='offset points',ha='center',fontsize=8.5)
    for ax,truth in zip(axes,[num(base[0]['true_rho_lung']),num(base[0]['true_delta_lung'])]):
        ax.axhline(truth,color='black',ls='--',lw=1,label='Заданное значение');ax.legend(fontsize=8);axes_style(ax)
        ax.set_xticks(range(4),['Ник\nсправа','Ник\nслева','Георгий\nсправа','Георгий\nслева'],fontsize=8);ax.margins(x=.15)
    axes[0].set_yscale('log');axes[0].set_ylabel('Восстановленное ρ лёгких, Ом·м');axes[0].set_ylim(1.4,160)
    axes[1].set_yscale('symlog',linthresh=.015);axes[1].set_ylabel('Восстановленное Δρ лёгких, Ом·м');axes[1].set_ylim(-5,.005)
    fig.tight_layout();save(fig,'back_flat_recovery')
    conditions=['cem','uniform','fat_contrast_removed','nonlung_homogeneous']
    labels=['CEM','Ток\nравномерный','Жир =\nмягкие\nткани','Все ткани\nвне лёгких\nодинаковы']
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.6),sharex=True)
    for i,subject in enumerate(PEOPLE):
        for j,side in enumerate(['right','left']):
            a=[next(r for r in rr if r['subject']==subject and r['side']==side and r['condition']==c) for c in conditions]
            for k,key in enumerate(['rho_lung','delta_rho_lung']):
                vals=[num(r[key]) if not(k==1 and r['boundary_lung']=='True') else np.nan for r in a]
                axes[i,k].plot(range(4),vals,color=COLORS[j],ls=STYLES[j],marker=MARKERS[j],ms=4,label='Справа' if side=='right' else 'Слева')
            for x,r in enumerate(a):
                if r['boundary_lung']=='True':axes[i,0].scatter(x,num(r['rho_lung']),marker='^',s=65,facecolor='white',edgecolor=COLORS[j],zorder=4)
        for k,key in enumerate(['true_rho_lung','true_delta_lung']):
            ax=axes[i,k];ax.axhline(num(a[0][key]),color='black',ls=':',label='Задано');axes_style(ax);ax.set_xticks(range(4),labels,fontsize=7.5)
            ax.set_ylabel(PEOPLE[subject]+'\n'+('ρ лёгких, Ом·м' if k==0 else 'Δρ лёгких, Ом·м'))
    axes[0,0].legend(fontsize=8);fig.tight_layout();save(fig,'CT_factors')


def layer_and_transfer():
    rr=rows('layer_factor_controls.csv');order=[('constant','0'),('variable_h','0'),('constant','1'),('variable_h','1'),('variable_h_fat','1')]
    labels=['1','2','3','4','5']
    fig,axes=plt.subplots(2,2,figsize=(7.1,6.1),sharex=True)
    for i,(subject,side) in enumerate([(s,p) for s in PEOPLE for p in ['right','left']]):
        a=[next(r for r in rr if r['subject']==subject and r['side']==side and (r['structure'],r['fat_contrast'])==condition) for condition in order]
        for ax,key in zip(axes.flat,['rho_upper','rho_lung','delta_rho_upper','delta_rho_lung']):
            vals=[num(r[key]) if not(key=='delta_rho_lung' and r['boundary_lung']=='True') else np.nan for r in a]
            ax.plot(range(5),vals,color=COLORS[i],ls=STYLES[i],marker=MARKERS[i],ms=3,label=PEOPLE[subject]+(' справа' if side=='right' else ' слева'))
    for ax,key,label in zip(axes.flat,['true_rho_soft','true_rho_lung','true_delta_soft','true_delta_lung'],['ρ первого слоя, Ом·м','ρ лёгких, Ом·м','Δρ первого слоя, Ом·м','Δρ лёгких, Ом·м']):
        ax.axhline(num(rr[0][key]),color='black',ls=':',label='Задано');ax.set_ylabel(label);axes_style(ax);ax.set_xticks(range(5),labels,fontsize=9)
    for ax in axes[1]:ax.set_xlabel('Условие опыта')
    axes[0,1].text(.98,.15,'0,1 Ом·м — нижняя граница',transform=axes[0,1].transAxes,ha='right',fontsize=8)
    axes[1,1].text(.98,.5,'При границе ρ\nΔρ не определено',transform=axes[1,1].transAxes,ha='right',fontsize=8.5)
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,ncol=3,loc='lower center',bbox_to_anchor=(.5,.14),fontsize=8)
    fig.text(.08,.13,'1 — постоянное h, без контраста жира; 2 — переменное h, без контраста жира;\n3 — постоянное h, жир отдельно; 4 — переменное h, жир отдельно;\n5 — переменные h и толщина жира, жир отдельно.',fontsize=8.2,va='top',linespacing=1.5)
    fig.tight_layout(rect=[0,.24,1,1]);save(fig,'layer_factors')
    b=[r for r in rows('model_transfer_coefficients.csv') if r['model']=='individual_CT' and r['condition']=='cem' and r['h_rule']=='plane_common_h' and r['recovered_parameter']=='lung']
    matrix=np.array([[num(next(r for r in b if r['subject']==s and r['side']==side and r['true_tissue']==t)['d_recovered_rho_d_true_rho']) for t in TISSUES] for s in PEOPLE for side in ['right','left']])
    fig,ax=plt.subplots(figsize=(7.1,3.4));im=ax.imshow(matrix,cmap='PuOr_r',norm=SymLogNorm(.1,vmin=-80,vmax=80),aspect='auto')
    for y in range(4):
        for x in range(5):ax.text(x,y,fmt(matrix[y,x],3),ha='center',va='center',fontsize=10,color='white' if abs(matrix[y,x])>15 else 'black')
    ax.set_xticks(range(5),TITLES,fontsize=9);ax.set_yticks(range(4),['Ник, справа','Ник, слева','Георгий, справа*','Георгий, слева'])
    ax.set_xlabel('Ткань, истинное Δρ которой изменяется');ax.set_title('Коэффициенты переноса в восстановленное Δρ лёгких',fontsize=11)
    fig.colorbar(im,ax=ax,shrink=.8,label='Коэффициент, безразмерный');fig.tight_layout();save(fig,'tissue_transfer')


METHODS=[('full_FEM_separate','FEM: жир отдельно'),('full_FEM_merged','FEM: мягкие ткани\nи жир объединены'),('full_flat','Плоская двухслойная'),
 ('sequential_flat_rho60_CT','60 мм → плоская'),('sequential_FEM_fat_fixed_rho60_CT','60 мм → FEM;\nжир задан'),('sequential_FEM_fat_merged_rho60_CT','60 мм → FEM;\nмягкие ткани и жир объединены')]


def inverse():
    rr=rows('inverse_method_comparison.csv')
    for series in SERIES:
        for subject in PEOPLE:
            a=[next(r for r in rr if r['series']==series and r['subject']==subject and r['method']==name) for name,_ in METHODS]
            fig,axes=plt.subplots(1,2,figsize=(7.1,5.0),sharey=True)
            for i,r in enumerate(a):
                bound=[int(v) for v in r['at_boundary_parameters'].split(';') if v];bad=r['pulse_within_bounds']!='True' or bool(bound)
                for k,(key,pulsekey) in enumerate([('rho_first_ohm_m','delta_first_peak_to_peak_ohm_m'),('rho_lung_ohm_m','delta_lung_peak_to_peak_ohm_m')]):
                    y=i+(-.13 if k==0 else .13);color=COLORS[k];v=num(r[key])
                    axes[0].scatter(v,y,marker='<' if k in bound and v<1 else ('>' if k in bound else MARKERS[k]),s=40,facecolor=color,edgecolor='#8d2424' if k in bound else color,lw=1.1)
                    axes[1].scatter(num(r[pulsekey]),y,marker=MARKERS[k],s=40,facecolor='white' if bad else color,edgecolor='#8d2424' if bad else color,lw=1.1)
            for ax in axes:ax.set_xscale('log');ax.grid(axis='x',alpha=.25);ax.set_ylim(5.6,-.6)
            axes[0].set_yticks(range(6),[label for _,label in METHODS],fontsize=8.5);axes[0].set(xlim=(.075,140),xlabel='Базовое ρ, Ом·м',xticks=[.1,1,10,100],xticklabels=['0,1','1','10','100'])
            axes[1].set_xlabel('Пульсовой размах Δρ, Ом·м')
            fig.legend(handles=[plt.Line2D([],[],marker='o',color=COLORS[0],ls='',label='Первый параметр'),plt.Line2D([],[],marker='s',color=COLORS[1],ls='',label='Лёгкие')],loc='lower center',ncol=2)
            fig.tight_layout(rect=[0,.07,1,1]);save(fig,f'inverse_{series}_{subject}')
    historical=rows('real_FEM_profiles.csv',SOURCE.parent/'rho_overestimation_20261111')
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.5))
    for ax,(series,subject) in zip(axes.flat,[(x,s) for x in SERIES for s in PEOPLE]):
        for i,(model,label) in enumerate([('merged','Мягкие ткани и жир объединены'),('separate','Жир отдельно')]):
            a=sorted([r for r in historical if r['series']==series and r['subject']==subject and r['model']==model],key=lambda r:num(r['fixed_lung']))
            ax.plot([num(r['fixed_lung']) for r in a],[num(r['rmse_ohm']) for r in a],color=COLORS[i],ls=STYLES[i],lw=1.4,label=label)
        ax.set_xscale('log');ax.set_title(('МГТУ' if series=='bmstu' else 'Scorpion')+' · '+PEOPLE[subject]);ax.set(xlabel='Заданное при подборе ρ лёгких, Ом·м',ylabel='RMSE Z, Ом');axes_style(ax)
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,ncol=1,loc='lower center',fontsize=8.5);fig.tight_layout(rect=[0,.10,1,1]);save(fig,'residual_profiles')


def pulse_panels():
    obs=data(WORK/'observed.local.json')['records'];catalog=[]
    quality={r['record_id']:r for r in rows('sampling_and_quality.csv',SOURCE/'sampling_check_nik')}
    for series in SERIES:
        for subject in PEOPLE:
            selected=sorted([r for r in obs if r['series']==series and r['subject']==subject and not r['cross']],key=lambda r:(r['size_mm'],r['variant']))
            for part,start in enumerate(range(0,len(selected),6),1):
                page=selected[start:start+6];fig,axes=plt.subplots(3,2,figsize=(7.1,6.1),squeeze=False)
                for ax,r in zip(axes.flat,page):
                    wave=np.asarray(r['waves'])*1000;t=r['phase_rr'];q=np.quantile(wave,[.25,.5,.75],axis=0)
                    ax.plot(t,wave.T,color='#9eafba',alpha=.35,lw=.5);ax.fill_between(t,q[0],q[2],color='#6e9cb7',alpha=.3);ax.plot(t,q[1],color='#195e83',lw=1.3)
                    variant=r['variant'].replace('Боковая при пробе взаимности ТТРКГ','Проба взаимности ТТРКГ')
                    title=textwrap.fill(f"{r['size_mm']} мм · {variant} · n = {r['n_cycles']}",width=34)
                    if r['id'] in quality and quality[r['id']]['phase_status']=='low_repeatability_not_validated_pulse':
                        title+='\nСлабая повторяемость бокового сигнала'
                    elif r['id']=='SCV2-N-003':title+='\nОпора: ЭКГ-2; канал 1 отключён'
                    elif r['qrs_F1'] is not None and r['qrs_F1']<.65:title+='\nНизкое согласие ЭКГ'
                    ax.set_title(title,fontsize=8.5);ax.set(xlabel='Фаза RR',ylabel='ΔZ, мОм');axes_style(ax)
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v,3)))
                for ax in list(axes.flat)[len(page):]:ax.set_visible(False)
                fig.tight_layout(h_pad=1.4);name=f'pulses_{series}_{subject}_{part}';save(fig,name)
                catalog.append(dict(name=name,series=series,subject=subject,ids=[r['id'] for r in page],sizes=[r['size_mm'] for r in page]))
    cross=[r for r in obs if r['cross']]
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.3))
    for i,r in enumerate(cross):
        ax=axes.flat[i]
        if r['n_cycles']:
            wave=np.asarray(r['waves'])*1000;t=r['phase_rr'];q=np.quantile(wave,[.25,.5,.75],axis=0)
            ax.plot(t,wave.T,color='#9eafba',alpha=.4,lw=.6);ax.fill_between(t,q[0],q[2],color='#6e9cb7',alpha=.3);ax.plot(t,q[1],color='#195e83',lw=1.3);ax.set_xlabel('Фаза RR')
        else:ax.plot(r['time_s'],np.asarray(r['raw_window_pulse_ohm'])*1000,color='#195e83',lw=.7);ax.set_xlabel('Время записи, с')
        ax.set_ylabel('ΔZ, мОм');ax.set_title(f"{r['size_mm']} мм · {r['variant'].split(' · ')[1]}\n"+('9 циклов; 400 Гц' if r['n_cycles'] else 'Без опорной ЭКГ; 1000 Гц'),fontsize=9);axes_style(ax)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v,3)))
    fig.tight_layout();save(fig,'cross_pulses')
    return catalog


def numerical():
    rr=rows('layer_numerical_controls.csv');meshes=list(dict.fromkeys(r['mesh'] for r in rr))
    fig,axes=plt.subplots(1,3,figsize=(7.1,3.7));labels=['1','2','3']
    for ax,key,title in zip(axes,['matched_constant_max_relative_Z_error','matched_constant_relative_rho_error','matched_constant_relative_pulse_error'],['Ошибка Z','Ошибка ρ лёгких','Ошибка Δρ лёгких']):
        for j,(subject,side) in enumerate([(s,d) for s in PEOPLE for d in ['right','left']]):
            a=[next(r for r in rr if r['mesh']==m and r['subject']==subject and r['side']==side) for m in meshes]
            ax.plot(range(3),[100*abs(num(r[key])) for r in a],color=COLORS[j],ls=STYLES[j],marker=MARKERS[j],ms=3,label=PEOPLE[subject]+(' справа' if side=='right' else ' слева'))
        ax.set_title(title);ax.set_ylabel('Модуль ошибки, %');ax.set_xticks(range(3),labels,fontsize=9);ax.set_xlabel('Условие расчёта');axes_style(ax)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=2,loc='lower center',bbox_to_anchor=(.5,.06),fontsize=8)
    fig.text(.5,.025,'1 — исходная сетка; 2 — увеличенная область; 3 — более мелкая сетка.',ha='center',fontsize=8.2)
    fig.tight_layout(rect=[0,.24,1,1]);save(fig,'numerical_controls')


def main():
    workflow();apparent();lateral_flat();back_placement();planes();sensitivity();controlled_CT();layer_and_transfer();inverse();catalog=pulse_panels();numerical()
    unique=sorted(set(FILES));manifest=dict(sources=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in unique],
        producer_sha256=sha(__file__),pulse_pages=catalog,forward_or_inverse_recomputed=False)
    (HERE/'figure_sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('print figures',len(list(FIG.glob('*.svg'))),flush=True)


if __name__=='__main__':main()
