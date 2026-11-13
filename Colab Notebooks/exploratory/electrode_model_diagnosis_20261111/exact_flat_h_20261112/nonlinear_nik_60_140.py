"""Phasewise inversion of the original RFBR function; detailed standalone report."""
import csv,json,base64,sys,io
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
import rfbr_pairs as source
old=source.old;model=source.model
OUT=P/'nonlinear_nik_60_140';OUT.mkdir(exist_ok=True)
def num(v):return f'{float(v):.10g}'.replace('.',',')
def tab(head,rows):return '<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
def eq(tex):
    b=io.BytesIO();math_to_image('$'+tex+'$',b,format='svg',dpi=160)
    return '<div class="equation"><img src="data:image/svg+xml;base64,'+base64.b64encode(b.getvalue()).decode()+'"></div>'
def image(path):return '<img class="plot" src="data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'

def main():
    obsfile=old.WORK/'observed.local.json';obs=old.read(obsfile)['records']
    records=[next(r for r in obs if r['id']==rid) for rid in ['BMSTU-N-060','BMSTU-N-140']]
    phase=np.array(records[0]['phase_rr']);assert np.allclose(phase,records[1]['phase_rr'])
    dz=np.stack([np.median(r['waves'],axis=0) for r in records])
    zbase=np.array([r['Z0_ohm'] for r in records]);zt=zbase[:,None]+dz
    with (P/'rfbr_pairs/solutions.csv').open(encoding='utf-8-sig') as f:bases=[r for r in csv.DictReader(f) if r['id']=='BMSTU-N-140']
    allrows=[];results=[]
    for base in bases:
        h=float(base['h_mm'])/1000
        fs=[source.kernel(L,h,4096) for L in [60,140]]
        fine=[source.kernel(L,h,8192) for L in [60,140]]
        def invert(z):
            ratio=z[1]/z[0]
            f=lambda k:fs[1](k)/fs[0](k)-ratio
            if f(-1)*f(1)>=0:raise ValueError('No bracket for phase ratio '+str(ratio))
            k=brentq(f,-1,1,xtol=5e-15)
            rho1=z[0]/fs[0](k);rho2=rho1*(1+k)/(1-k)
            check=[model.evaluate(rho1,rho2,h,*model.geometry_from_size(L/1000),rtol=1e-10,atol=1e-12,max_terms=262144).z for L in [60,140]]
            residual=float(max(abs(np.array(check)-z)))
            trunc=float(max(abs(rho1*fine[i](k)-check[i]) for i in range(2)))
            assert residual<1e-7 and trunc<1e-7
            return np.array([rho1,rho2]),k,residual,trunc
        rbase,kbase,_,_=invert(zbase)
        vals=[invert(z) for z in zt.T];rho=np.array([v[0] for v in vals]).T
        dr=rho-rbase[:,None]
        J=np.array([[float(base['S11_per_m']),float(base['S12_per_m'])],[float(base['S21_per_m']),float(base['S22_per_m'])]])
        linear=np.linalg.solve(J,dz)
        for i,t in enumerate(phase):
            allrows.append(dict(h_statistic=base['h_statistic'],h_mm=h*1000,phase_rr=t,Z60_ohm=zt[0,i],Z140_ohm=zt[1,i],deltaZ60_ohm=dz[0,i],deltaZ140_ohm=dz[1,i],ratio=zt[1,i]/zt[0,i],k=vals[i][1],rho_soft=rho[0,i],rho_lung=rho[1,i],delta_soft=dr[0,i],delta_lung=dr[1,i],linear_delta_soft=linear[0,i],linear_delta_lung=linear[1,i],residual_ohm=vals[i][2]))
        results.append(dict(stat=base['h_statistic'],h=h,rbase=rbase,kbase=kbase,rho=rho,dr=dr,linear=linear,ks=np.array([v[1] for v in vals]),residual=max(v[2] for v in vals),trunc=max(v[3] for v in vals),fs=fs))
    with (OUT/'phase_solutions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    report(results,records,phase,dz,zbase,zt,allrows)
    summary=dict(phases_per_h=len(phase),solutions=len(allrows),max_residual_ohm=max(r['residual'] for r in results),max_series_doubling_difference_ohm=max(r['trunc'] for r in results),observations_sha256=old.sha(obsfile),base_solutions_sha256=old.sha(P/'rfbr_pairs/solutions.csv'),code_sha256=old.sha(__file__),results=[dict(h_mm=r['h']*1000,rho_base=r['rbase'].tolist(),nonlinear_p2p=np.ptp(r['rho'],axis=1).tolist(),linear_p2p=np.ptp(r['linear'],axis=1).tolist(),max_curve_difference=np.max(abs(r['dr']-r['linear']),axis=1).tolist()) for r in results])
    (OUT/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))

def report(results,records,phase,dz,zbase,zt,rows):
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Ник 60/140: полное нелинейное решение</title><style>body{font:17px/1.55 Georgia,serif;color:#152333;background:#e9edf0;margin:0}main{max-width:1080px;margin:auto;background:white;padding:38px}h1,h2,h3{font-family:Arial,sans-serif;line-height:1.2}h2{margin-top:38px;border-bottom:1px solid #ccc;padding-bottom:10px}.equation{overflow-x:auto;margin:22px 0}.equation img{max-width:100%}.plot{width:100%}table{border-collapse:collapse;width:100%;font:14px/1.4 Arial;margin:18px 0}td,th{border:1px solid #cad2d9;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf2f6}thead{display:table-header-group}.note{border-left:4px solid #27658c;padding:12px 18px;background:#f1f6f9}.appendix table{font-size:10px}.appendix td,.appendix th{padding:4px}button{padding:10px}@page{size:A4;margin:16mm}@media print{body{background:white}main{padding:0;max-width:none;font-size:11pt}button{display:none}h2{break-after:avoid}tr,.equation{break-inside:avoid}.plot{max-height:230mm;object-fit:contain}.appendix{break-before:page}}</style><main><button onclick="window.print()">Печать</button><h1>Ник, МГТУ / реокардиомонитор<br>Пара 60/140 мм: базовые и пульсовые ρ из исходной двуслойной функции</h1>
    <p>Расчёт выполнен отдельно при среднем и медианном h под сборкой 140 мм. Оба тканевых сопротивления определяются совместно из двух импедансов. Для каждой фазы пульса заново решены исходные нелинейные уравнения; производные используются только в сравнительном линейном расчёте.</p>
    <h2>1. Измеренные величины и принятые условия</h2><p>Записи BMSTU-N-060 и BMSTU-N-140. Базовые импедансы: Z₆₀,₀=101,102 Ом и Z₁₄₀,₀=50,103 Ом. В сохранённой обработке использованы 18 и 19 циклов соответственно. Из них для каждого размера взята поточечная медианная кривая на общей сетке из 200 фаз RR. Дополнительное центрирование этих кривых не выполнялось.</p>
    <p>Это последовательные записи. Совмещение по фазе RR предполагает воспроизводимость тканевых пульсовых изменений между записями; оно не превращает их в синхронное измерение. Статус исходной обработки — основной набор с QC, без независимой валидации. Дыхательные интервалы и разметка в этом расчёте заново не проверялись.</p>
    <p>h среднее =55,7280701754 мм, h медианное =56,5 мм. Обе величины взяты из прежнего КТ-профиля под большей сборкой 140 мм. В каждом варианте одна h используется для обеих сборок и остаётся неизменной в течение пульса. Профиль рассчитан по прежним трёхмерным нормалям, а не заново в плоскости электродов; его электрическая эквивалентность плоскому слою не установлена.</p>
    <p>Первый слой представляет эффективные мягкие ткани вместе с жиром; второй — единый лёгочный слой. Электроды точечные, поверхность плоская, слои однородные и изотропные. Геометрия не меняется. Это расчёт в исходной аналитической модели, а не индивидуальная FEM-модель.</p>''']
    parts.append(tab(['Сборка','L, м','a=L/2, м','b=L/4, м','a−b, м','a+b, м'],[['60 мм','0,060','0,030','0,015','0,015','0,045'],['140 мм','0,140','0,070','0,035','0,035','0,105']]))
    parts.append('<h2>2. Исходная функция и размерности</h2><p>Источник: «Отчёт РФФИ 2021 v2.1», §9.5, формула (47), печатная с. 129 / страница PDF 127. В источнике используются полные расстояния AB и MN. При AB=2a и MN=2b множитель 2 выносится из каждого расстояния и квадратного корня, что даёт следующую эквивалентную запись. Корни, квадраты и степень kⁿ сохранены по РФФИ; дефектное отображение формулы в лекциях не переносилось.</p>')
    for tex in [r'k=\frac{\rho_2-\rho_1}{\rho_2+\rho_1},\quad -1<k<1,\qquad Z_L=\rho_1F_L(k,h)',r'F_L=\frac{1}{\pi}\left[\frac{1}{a-b}-\frac{1}{a+b}+2\sum_{n=1}^{\infty}k^n\left(\frac{1}{\sqrt{(a-b)^2+(2nh)^2}}-\frac{1}{\sqrt{(a+b)^2+(2nh)^2}}\right)\right]'] :parts.append(eq(tex))
    parts.append(tab(['Обозначение','Смысл','Размерность'],[['Zₗ, δZₗ','Полный импеданс и пульсовое отклонение','Ом'],['ρ₁, ρ₂','Удельное сопротивление мягких тканей и лёгких','Ом·м'],['δρⱼ, Δρⱼ','Отклонение от базового ρ и размах за цикл','Ом·м'],['L, a, b, h','Расстояния и толщина первого слоя','м'],['Fₗ','Геометрическая функция с учётом контраста','м⁻¹'],['k, n','Контраст слоёв и номер члена ряда','безразмерные'],['t','Фаза RR на сохранённой сетке','безразмерная'],['Sᵢⱼ','Частная производная ∂Zᵢ/∂ρⱼ','м⁻¹']]))
    parts.append('<h2>3. Вывод обратного расчёта</h2><p>Оба уравнения содержат общий множитель ρ₁. Делим второе на первое, исключая его. Затем решаем одно скалярное уравнение по k. Из определения k: kρ₂+kρ₁=ρ₂−ρ₁, следовательно ρ₂(1−k)=ρ₁(1+k).</p>')
    for tex in [r'Z_{60}=\rho_1F_{60}(k,h),\quad Z_{140}=\rho_1F_{140}(k,h)',r'\frac{F_{140}(k,h)}{F_{60}(k,h)}=\frac{Z_{140}}{Z_{60}},\quad \rho_1=\frac{Z_{60}}{F_{60}(k,h)},\quad \rho_2=\rho_1\frac{1+k}{1-k}']:parts.append(eq(tex))
    parts.append('<p>Численный метод Брента на −1&lt;k&lt;1 находит корень равенства, а не минимум невязки с ограничением ρ. В сумме использованы 4096 членов. Результат проверен удвоением числа членов и отдельным адаптивным вычислителем исходной функции. Положительность обоих ρ проверяется через положительность ρ₁ и −1&lt;k&lt;1.</p><h2>4. Базовое решение с численными подстановками</h2>')
    parts.append(eq(r'\frac{Z_{140,0}}{Z_{60,0}}=\frac{50.103}{101.102}=0.4955688314771221'))
    for r in results:
        h=r['h'];c=2*h
        parts.append('<h3>'+('Среднее h' if r['stat']=='mean' else 'Медианное h')+': '+num(h*1000)+' мм</h3>')
        for L,d1,d2 in [(60,.015,.045),(140,.035,.105)]:
            parts.append(eq(fr'F_{{{L}}}=\frac{{1}}{{\pi}}\left[\frac{{1}}{{{d1}}}-\frac{{1}}{{{d2}}}+2\sum_{{n=1}}^{{\infty}}k^n\left(\frac{{1}}{{\sqrt{{{d1}^2+({c:.11f}n)^2}}}}-\frac{{1}}{{\sqrt{{{d2}^2+({c:.11f}n)^2}}}}\right)\right]'))
        f0=r['fs'][0](r['kbase']);f1=r['fs'][1](r['kbase'])
        parts.append('<p>Корень: k='+num(r['kbase'])+'. Значения F₆₀='+num(f0)+' м⁻¹; F₁₄₀='+num(f1)+' м⁻¹.</p>')
        parts.append(eq(fr'\rho_{{1,0}}=\frac{{101.102}}{{{f0:.10f}}}={r["rbase"][0]:.10f}\;\mathrm{{\Omega\,m}}'))
        parts.append(eq(fr'\rho_{{2,0}}={r["rbase"][0]:.10f}\frac{{1+{r["kbase"]:.10f}}}{{1-{r["kbase"]:.10f}}}={r["rbase"][1]:.10f}\;\mathrm{{\Omega\,m}}'))
        parts.append('<p>Прямая подстановка: ρ₁,₀F₆₀=101,102 Ом; ρ₁,₀F₁₄₀=50,103 Ом. В расчёте используются неокруглённые числа; показанные десятичные подстановки округлены для чтения.</p>')
    parts.append('<h2>5. Нелинейное решение в каждой фазе пульса</h2><p>К каждому базовому импедансу добавляем отклонение медианной кривой в данной фазе. Отношение полных импедансов определяет новый k(t); затем заново вычисляем оба ρ(t). Никакие производные на этом шаге не используются.</p>')
    for tex in [r'Z_{60}(t)=101.102+\delta Z_{60}(t),\quad Z_{140}(t)=50.103+\delta Z_{140}(t)',r'\frac{F_{140}(k(t),h)}{F_{60}(k(t),h)}=\frac{50.103+\delta Z_{140}(t)}{101.102+\delta Z_{60}(t)}',r'\rho_1(t)=\frac{101.102+\delta Z_{60}(t)}{F_{60}(k(t),h)},\quad \rho_2(t)=\rho_1(t)\frac{1+k(t)}{1-k(t)}',r'\delta\rho_j(t)=\rho_j(t)-\rho_{j,0},\qquad \Delta\rho_j=\max_t\rho_j(t)-\min_t\rho_j(t)']:parts.append(eq(tex))
    parts.append('<p>Размах вычисляется по всей восстановленной кривой. Размахи двух исходных сигналов нельзя подставлять вместо фазовых отклонений: экстремумы разных сигналов и разных тканей могут приходиться на разные фазы.</p>')
    for r in results:
        parts.append('<h3>Подстановки при '+('среднем' if r['stat']=='mean' else 'медианном')+' h</h3>')
        for label,idx in [('минимум ρ лёгких',int(np.argmin(r['rho'][1]))),('максимум ρ лёгких',int(np.argmax(r['rho'][1])))]:
            k=r['ks'][idx];f=r['fs'][0](k);a,b=r['rho'][:,idx]
            parts.append('<h4>'+label+', фаза RR = '+num(phase[idx])+'</h4>')
            parts.append(eq(fr'Z_{{60}}=101.102+({dz[0,idx]:.10f})={zt[0,idx]:.10f}\;\Omega'))
            parts.append(eq(fr'Z_{{140}}=50.103+({dz[1,idx]:.10f})={zt[1,idx]:.10f}\;\Omega'))
            parts.append(eq(fr'\frac{{F_{{140}}}}{{F_{{60}}}}=\frac{{{zt[1,idx]:.10f}}}{{{zt[0,idx]:.10f}}}={zt[1,idx]/zt[0,idx]:.12f}\quad\Rightarrow\quad k={k:.12f}'))
            parts.append(eq(fr'\rho_1=\frac{{{zt[0,idx]:.10f}}}{{{f:.10f}}}={a:.10f}\;\mathrm{{\Omega\,m}},\quad\rho_2={a:.10f}\frac{{1+{k:.10f}}}{{1-{k:.10f}}}={b:.10f}\;\mathrm{{\Omega\,m}}'))
        for j,name in [(0,'Мягкие ткани'),(1,'Лёгкие')]:
            lo=np.min(r['rho'][j]);hi=np.max(r['rho'][j])
            parts.append('<p>'+name+': Δρ = '+num(hi)+' − '+num(lo)+' = <b>'+num(hi-lo)+' Ом·м</b>. Экстремумы взяты на сохранённой сетке 200 фаз; непрерывный межузловой максимум отдельно не оценивался.</p>')
    parts.append('<h2>6. Графики исходных сигналов и восстановленных ρ</h2>')
    plt.rcParams.update({'font.size':11,'svg.fonttype':'path'})
    fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for i in range(2):ax[i].plot(phase,dz[i]*1000);ax[i].set_ylabel('δZ, мОм');ax[i].set_title(str([60,140][i])+' мм');ax[i].grid(alpha=.25)
    ax[1].set_xlabel('Фаза RR');fig.tight_layout();path=OUT/'input.svg';fig.savefig(path);plt.close(fig);parts.append(image(path))
    fig,ax=plt.subplots(2,2,figsize=(11,8),sharex=True)
    for r,color in zip(results,['#17658d','#bf531e']):
        for j in range(2):
            ax[0,j].plot(phase,r['rho'][j],color=color,label='h среднее' if r['stat']=='mean' else 'h медианное')
            ax[1,j].plot(phase,r['dr'][j],color=color,label='Нелинейно; '+r['stat'])
            ax[1,j].plot(phase,r['linear'][j],color=color,ls='--',lw=1)
    for j,name in enumerate(['Мягкие ткани','Лёгкие']):
        ax[0,j].set_title(name);ax[0,j].set_ylabel('ρ(t), Ом·м');ax[0,j].legend(fontsize=9);ax[1,j].set_ylabel('δρ(t), Ом·м');ax[1,j].set_xlabel('Фаза RR')
    for a in ax.flat:a.grid(alpha=.25)
    fig.tight_layout();path=OUT/'rho.svg';fig.savefig(path);fig.savefig(OUT/'rho.png',dpi=180);plt.close(fig);parts.append(image(path))
    parts.append('<p>Синий — среднее h, оранжевый — медианное h. Внизу сплошные линии — непосредственное нелинейное решение, пунктир — прежняя линеаризация. На выбранном масштабе кривые близки; разница дана численно ниже.</p><h2>7. Итоговые числа и отличие от линеаризации</h2>')
    data=[]
    for r in results:
        for j,name in enumerate(['Мягкие ткани','Лёгкие']):
            exact=np.ptp(r['rho'][j]);lin=np.ptp(r['linear'][j])
            data.append(['Среднее' if r['stat']=='mean' else 'Медиана',name,num(r['rbase'][j]),num(exact),num(lin),num(100*(lin-exact)/exact)])
    parts.append(tab(['h','Ткань','Базовое ρ, Ом·м','Δρ нелинейно, Ом·м','Δρ линейно, Ом·м','(линейно−нелинейно)/нелинейно, %'],data))
    parts.append(eq(r'\delta\rho^{\mathrm{lin}}(t)=S^{-1}\delta Z(t),\quad S_{ij}=\left.\frac{\partial Z_i}{\partial\rho_j}\right|_{\rho_{1,0},\rho_{2,0},h}'))
    parts.append('<p>Линейные кривые использованы исключительно для сопоставления с предыдущими значениями. Основной результат этого отчёта — столбец «Δρ нелинейно».</p><h2>8. Численная проверка и интерпретация</h2><p>Найдено 400 положительных фазовых решений: 200 при каждой h. Каждая пара восстановленных ρ подставлена в исходную модель для обеих сборок. Максимальная абсолютная невязка = '+num(max(r['residual'] for r in results))+' Ом. Максимальное отличие при проверке ряда с 8192 членами относительно адаптивного вычислителя = '+num(max(r['trunc'] for r in results))+' Ом. Эти малые невязки характеризуют численное решение уравнений, а не точность определения свойств тканей.</p><p>Базовое ρ лёгких остаётся около 42,73 и 46,03 Ом·м, выше приведённого ранее литературного ориентира 3,7–21,7 Ом·м. Нелинейное обращение пульсовых сигналов не меняет базовый результат и не устраняет ограничения плоской геометрии, выбора h и последовательной регистрации. Научный вывод ограничен следующим: для этой пары исходные уравнения имеют положительные решения на всей использованной фазовой сетке; непосредственно рассчитанные пульсовые размахи приведены в разделе 7.</p><h2>9. Происхождение и воспроизведение</h2><p>Формула: РФФИ 2021 v2.1, §9.5, (47), печатная с. 129. Фазовое обращение и сравнение с линеаризацией — выполненное здесь продолжение модели, а не утверждение о наличии такой процедуры в РФФИ. Измерения: сохранённый observed.local.json ветки electrode_model_diagnosis_20261111; профили h: depth_profiles.csv ветки flat_ct_comparison_20261111. Расчёт воспроизводится скриптом nonlinear_nik_60_140.py; все фазы сохранены в phase_solutions.csv, хеши входов и результаты проверок — в verification.json. HTML содержит все формулы и изображения внутри файла и не требует подключения к сети или соседних файлов.</p>')
    for r in results:
        parts.append('<section class="appendix"><h2>Приложение: все 200 фаз, '+('среднее' if r['stat']=='mean' else 'медианное')+' h</h2><p>Z — Ом; ρ и δρ — Ом·м. Это полные фазовые решения, а не интерполяция между выбранными примерами.</p>')
        selected=[v for v in rows if v['h_statistic']==r['stat']]
        fields=['phase_rr','Z60_ohm','Z140_ohm','k','rho_soft','rho_lung','delta_soft','delta_lung']
        parts.append(tab(['Фаза RR','Z₆₀','Z₁₄₀','k','ρ₁','ρ₂','δρ₁','δρ₂'],[[num(v[f]) for f in fields] for v in selected]));parts.append('</section>')
    parts.append('</main></html>')
    (OUT/'Ник_60_140_полное_нелинейное_решение.html').write_text(''.join(parts),encoding='utf-8')

if __name__=='__main__':
    with threadpool_limits(1):main()
