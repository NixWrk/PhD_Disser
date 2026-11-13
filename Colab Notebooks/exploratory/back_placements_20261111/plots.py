"""Reader figures from completed, independently stored calculation results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from prepare import HERE,WORK,read


def run():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    data={(s,side):read(WORK/f'{s}_{side}.local.json') for s in ['nik','georg'] for side in ['right','left']}
    names={'nik':'Ник','georg':'Георгий','right':'справа','left':'слева'}
    labels=['Мягкие ткани','Лёгкие','Кость','Сердце','Жир']
    colors=['#257d67','#167cc1','#a48220','#c83f50','#8956b8']
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for ax,((s,side),r) in zip(axes.flat,data.items()):
        j=np.asarray(r['scenarios']['base']['J_logrho_ohm']);shares=100*np.abs(j)/np.abs(j).sum(1,keepdims=True)
        for k in range(5):ax.plot(r['sizes_mm'],shares[:,k],'-o',ms=3,label=labels[k],color=colors[k])
        ax.set_title(names[s]+', '+names[side]);ax.set_yscale('log');ax.grid(alpha=.2)
        ax.set_ylim(.002,100);ax.set_ylabel('Доля |∂Z/∂ln ρ|, %');ax.set_xlabel('Размер сборки, мм')
    handles,lab=axes[0,0].get_legend_handles_labels();fig.legend(handles,lab,loc='lower center',ncol=5)
    fig.suptitle('Чувствительность на спине при одинаковом относительном изменении ρ\nДоли производных не равны долям физиологического пульсового сигнала',fontsize=12)
    fig.tight_layout(rect=[0,.06,1,.90]);fig.savefig(HERE/'sensitivities.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for col,s in enumerate(['nik','georg']):
        for side,color in [('right','#d33e42'),('left','#078f9c')]:
            r=data[s,side];rows=sorted(r['rows'],key=lambda v:v['h_mm']);h=[v['h_mm'] for v in rows]
            axes[0,col].plot(h,[v['base']['rho'][1] for v in rows],'-o',ms=3,color=color,label=names[side])
            axes[1,col].plot(h,[v['nonlinear_pulse_delta_q'][1] for v in rows],'-o',ms=3,color=color)
            for ax in axes[:,col]:ax.axvline(r['geometrical_proxy']['median_mm'],color=color,ls=':',alpha=.8)
        axes[0,col].axhline(rows[0]['truth_rho'][1],color='black',ls='--',label='Заданное значение')
        axes[1,col].axhline(rows[0]['true_pulse_delta_rho'][1],color='black',ls='--')
        axes[0,col].set_title(names[s]);axes[0,col].set_ylabel('Восстановленное ρ лёгких, Ом·м')
        axes[0,col].set_ylim(0,10 if s=='nik' else 105);axes[0,col].legend(fontsize=8)
        axes[1,col].set_ylabel('Восстановленное Δρ лёгких, Ом·м')
        axes[1,col].set_yscale('symlog',linthresh=.1)
        for ax in axes[:,col]:ax.grid(alpha=.2);ax.set_xlabel('Толщина плоского слоя h, мм')
    fig.suptitle('Замена КТ/FEM плоской двуслойной моделью\nПунктир по вертикали — медианная глубина по КТ; Δρ — независимый подбор двух фаз',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(HERE/'flat_recovery.png',dpi=180);plt.close(fig)


if __name__=='__main__':run()
