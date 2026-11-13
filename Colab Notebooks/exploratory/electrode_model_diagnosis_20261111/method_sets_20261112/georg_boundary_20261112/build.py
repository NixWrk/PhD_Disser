"""Explicit Georg calculation ledger and two-layer forward-response diagnosis."""
import sys, csv, json, base64, html, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from bs4 import BeautifulSoup
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sequential_by_size import setup
from compute import LOCAL, read, sha, csvwrite
SERIES={'bmstu':'МГТУ / реокардиомонитор','scorpion':'Scorpion'}
METHODS={'sequential_flat_rho60_CT':'Плоская; 60 мм по КТ',
 'sequential_flat_rho60_flat':'Плоская; 60 мм по полупространству',
 'sequential_FEM_fat_fixed_rho60_CT':'FEM; жир задан',
 'sequential_FEM_fat_merged_rho60_CT':'FEM; жир объединён'}
def f(v):return '—' if v is None else f'{float(v):.5g}'.replace('.',',')
def e(v):return html.escape(str(v))
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+e(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
def img(path):return '<img class="plot" src="data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'

def main():
    source=LOCAL/'sequential_by_size'/'checked.local.json'
    cases=[r for r in read(source)['results'] if r['subject']=='georg'];assert len(cases)==48
    pages=[];ledger=[];probes=[];sources={str(source):sha(source)}
    def page(title,body):pages.append('<section><h2>'+e(title)+'</h2>'+body+'</section>')
    page('Георгий: почему расчёт достигает границ',
      '<p>Разобраны именно отдельные пары «60 мм + L» из последнего графика: 32 варианта МГТУ / реокардиомонитора и 16 Scorpion. '
      'Совместный подбор по всем размерам сюда не включён. Все таблицы открыты; каждая строка — один конкретный расчёт.</p>'
      '<p><b>В двуслойной модели почти всегда не хватает расчётного импеданса.</b> При принятом ρ первого слоя и h = 72,5 мм '
      'увеличение ρ лёгких повышает Z, но даже при 100 Ом·м Z остаётся ниже измеренного. Поэтому подбор достигает верхней границы. '
      'Исключение — МГТУ, 60 + 70 мм, если ρ₆₀ получено по полупространству: внутреннее решение ρ лёгких ≈ 2,43 Ом·м.</p>'
      '<p>В FEM с заданным жиром ситуация противоположная: расчётный Z слишком велик даже при ρ лёгких = 0,1 Ом·м. '
      'При объединении жира с мягкими тканями FEM почти всегда достигает верхней границы. '
      'Это разные несовместимости измерений с выбранными фиксированными параметрами; граничные числа не являются измеренными свойствами лёгких.</p>'
      '<p>Все ρ указаны в <b>Ом·м</b>; Z и невязки — в <b>Ом</b>; h и размеры сборок — в <b>мм</b>. '
      '«Нет отдельного параметра» в плоской модели означает отсутствие самостоятельной области жира, кости или сердца, а не нулевое сопротивление.</p>')
    page('Что задано и что подбирается',
      '<p><b>Задано по гипотезе:</b> ρ мягких тканей = кажущееся ρ₆₀. В плоской модели это сопротивление всего эффективного верхнего слоя. '
      'В раздельной FEM — мягких тканей без отдельно выделенной жировой ткани. При объединении это общий эффективный параметр мягких тканей и жира.</p>'
      '<p><b>Задано отдельно:</b> геометрия FEM и контактная модель; в плоской модели h = 72,5 мм и дисковые электроды диаметром 5 мм. '
      'h — прежняя геометрическая медиана глубин по трёхмерным нормалям, общая для размеров; её электрическая эквивалентность не доказана. '
      'Кость, сердце и, в раздельном варианте, жир сохраняют значения исходного плана.</p>'
      '<p><b>Подбирается только ρ лёгких:</b> минимизируется [F<sub>L</sub>(ρ₆₀, ρ<sub>л</sub>) − Z<sub>0,L</sub>]² '
      'при 0,1 ≤ ρ<sub>л</sub> ≤ 100 Ом·м. Для каждого L используется только одна большая сборка и общая запись 60 мм. '
      'Невязка r = F − Z: положительная означает завышение расчётного импеданса, отрицательная — занижение.</p>'
      '<p><b>Двуслойная формула:</b> F<sub>L</sub> = ρ₁/(2π) · [G₀,L + 2Σ<sub>n=1…8192</sub> kⁿG<sub>n,L</sub>(h)], '
      'k = (ρ₂ − ρ₁)/(ρ₂ + ρ₁). Здесь ρ₁ = ρ₆₀ и ρ₂ = ρ лёгких [Ом·м], k безразмерен, '
      'G = g<sub>AM</sub> − g<sub>AN</sub> − g<sub>BM</sub> + g<sub>BN</sub> [м⁻¹]. '
      'g<sub>PQ,n</sub> — усреднённое по площадям двух дисков значение 1/√(|x−y|²+(2nh)²); x, y и h в этой формуле выражены в метрах. '
      'A, B — токовые контакты, M, N — измерительные. Отдельные тканевые сопротивления в G не входят.</p>'
      '<p>При росте ρ₂ коэффициент k приближается к единице: отклик не растёт пропорционально ρ₂. '
      'На приведённых ниже кривых показан фактически рассчитанный отклик во всём техническом интервале. '
      'Достижение границы 100 само по себе не доказывает отсутствие корня за пределами этого интервала.</p>')
    for series,title in SERIES.items():
        planfile,p,op,model,r60,h=setup(series,'georg');sources[str(planfile)]=sha(planfile)
        rr=[r for r in cases if r['series']==series];sizes=sorted({r['size_mm'] for r in rr})
        page(title+' · опорные значения',table(
          ['Источник 60 мм','Запись','Измеренный Z₆₀, Ом','Принятое ρ первого параметра, Ом·м','h плоской модели, мм'],
          [['Однородная КТ / CEM',r60['id'],f(r60['Z0_ohm']),f(r60['rho_CT']),f(h)],
           ['Однородное полупространство',r60['id'],f(r60['Z0_ohm']),f(r60['rho_flat']),f(h)]])+
          '<p>Первый параметр фиксирован на всём втором шаге. Он не подбирается вместе с лёгкими. '
          'В таблицах ниже значения повторены для каждого расчёта, чтобы исключить неоднозначность.</p>')
        for kind in ['flat','FEM']:
            tab=[]
            for r in rr:
                if kind not in r['method']:continue
                rho=r['rho_all'];isflat=kind=='flat'
                fat=None if isflat else rho[4];bone=None if isflat else rho[2];heart=None if isflat else rho[3]
                status='верхняя граница' if rho[1]>=99.999 else 'нижняя граница' if rho[1]<=.100001 else 'внутреннее решение'
                row=dict(series=series,method=r['method'],size_mm=r['size_mm'],record60=r['rho60_source_id'],recordL=r['source_record_id'],
                  rho_first_ohm_m=rho[0],rho_lung_fitted_ohm_m=rho[1],rho_fat_ohm_m=fat,rho_bone_ohm_m=bone,rho_heart_ohm_m=heart,
                  h_mm=h if isflat else None,Z_observed_ohm=r['measured_Z_ohm'],Z_calculated_ohm=r['predicted_Z_ohm'],
                  residual_ohm=r['residual_ohm'],status=status,delta_lung_p2p_ohm_m=r['delta_lung_p2p_ohm_m'])
                ledger.append(row)
                tab.append([r['size_mm'],METHODS[r['method']],f(rho[0]),f(rho[1]),f(fat),f(bone),f(heart),
                            f(r['measured_Z_ohm']),f(r['predicted_Z_ohm']),f(r['residual_ohm']),status])
            page(title+' · '+('двуслойная модель' if kind=='flat' else 'FEM')+' · все используемые ρ',
              '<p>ρ первого параметра, жира, кости и сердца — фиксированные значения. <b>Только столбец ρ лёгких подбирается.</b> '
              'Прочерк — отдельного параметра в модели нет. Все столбцы ρ имеют единицу Ом·м. '
              'Объединение означает одинаковые значения в столбцах первого параметра и жира.</p>'+table(
              ['L, мм','Вариант','ρ первого: задано','ρ лёгких: подбор','ρ жира: задано','ρ кости: задано','ρ сердца: задано',
               'Z измерено, Ом','Z расчёт, Ом','r, Ом','Результат'],tab))
        grid=np.geomspace(.1,100,151);fig,axes=plt.subplots((len(sizes)+1)//2,2,figsize=(11.7,2.35*((len(sizes)+1)//2)),squeeze=False)
        for ax,L in zip(axes.flat,sizes):
            i=p['sizes_mm'].index(L);y=p['measured_Z_ohm'][i]
            for conversion,color in [('CT','#b5571e'),('flat','#805a91')]:
                soft=r60['rho_'+conversion]
                vals=np.array([model.evaluate([soft,v])[0][i] for v in grid])
                assert np.all(np.diff(vals)>0)
                ax.plot(grid,vals,color=color,label='ρ₆₀ по '+('КТ' if conversion=='CT' else 'полупространству'))
                method='sequential_flat_rho60_'+conversion
                result=next(r for r in rr if r['method']==method and r['size_mm']==L)
                z,j=model.evaluate([soft,result['rho_lung_ohm_m']])
                np.testing.assert_allclose(z[i],result['predicted_Z_ohm'],rtol=1e-10,atol=1e-9)
                ax.scatter(result['rho_lung_ohm_m'],z[i],color=color,marker='x',s=35)
                values=[model.evaluate([soft,v])[0][i] for v in [.1,3.7,11.2,21.7,100]]
                probes.append(dict(series=series,size_mm=L,conversion=conversion,rho1_ohm_m=soft,h_mm=h,Z_observed_ohm=y,
                    **{f'Z_at_rho2_{str(v).replace(".","_")}_ohm':float(zv) for v,zv in zip([.1,3.7,11.2,21.7,100],values)},
                    fitted_rho2_ohm_m=result['rho_lung_ohm_m'],residual_at100_ohm=float(values[-1]-y)))
            ax.axhline(y,color='black',ls='--',label='Измерено');ax.axvspan(3.7,21.7,color='#68a684',alpha=.12)
            ax.axvline(11.2,color='#36845a',ls=':',lw=.8)
            ax.set(xscale='log',title=f'60 + {L} мм',xlabel='ρ лёгких, Ом·м',ylabel='Z, Ом');ax.grid(alpha=.2)
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3)
        fig.suptitle('Георгий · '+title+'\nДостигает ли двуслойная модель измеренного Z?',fontsize=13)
        fig.tight_layout(rect=[0,.055,1,.93]);key='flat_response_'+series
        fig.savefig(HERE/(key+'.svg'));fig.savefig(HERE/(key+'.png'),dpi=300);plt.close(fig)
        page(title+' · прямые кривые двуслойной модели',img(HERE/(key+'.svg'))+
          '<p>По горизонтали меняется только ρ лёгких; первый параметр и h фиксированы. Пунктирная горизонталь — измерение. '
          'Если она выше обеих кривых, увеличение ρ лёгких до 100 не позволяет воспроизвести измерение. '
          'Крестики — сохранённые результаты подбора. Полоса 3,7–21,7 Ом·м охватывает приведённые автором литературные значения РФФИ 2021 при разных условиях; '
          'вертикальный пунктир 11,2 Ом·м — ориентир для вдоха. Это не установленный индивидуальный диапазон нормы.</p>')
        pr=[r for r in probes if r['series']==series]
        page(title+' · проверка Z при конкретных ρ лёгких',table(
          ['L, мм','Источник ρ₆₀','ρ₁, Ом·м','Z измерено','Z при ρ₂=0,1','при 3,7','при 11,2','при 21,7','при 100','r при 100'],
          [[r['size_mm'],'КТ' if r['conversion']=='CT' else 'Полупространство',f(r['rho1_ohm_m']),f(r['Z_observed_ohm'])]+
           [f(r[k]) for k in ['Z_at_rho2_0_1_ohm','Z_at_rho2_3_7_ohm','Z_at_rho2_11_2_ohm','Z_at_rho2_21_7_ohm','Z_at_rho2_100_ohm','residual_at100_ohm']] for r in pr])+
          '<p>Все Z и r в этой таблице выражены в Ом. Это прямой расчёт с неизменными ρ₁ и h, а не новый подбор первого слоя.</p>')
        page(title+' · записи для каждого расчёта',table(['L, мм','Метод','Запись 60 мм','Запись L','Размах локального Δρ лёгких, Ом·м'],
            [[r['size_mm'],METHODS[r['method']],r['rho60_source_id'],r['source_record_id'],f(r['delta_lung_p2p_ohm_m'])] for r in rr])+
            '<p>Пульсовые размахи сохранены из прежнего расчёта и приведены для прослеживаемости. При граничном базовом решении они формальные. '
            'Плохая повторяемость опорного сигнала Scorpion 60 мм дополнительно ограничивает их интерпретацию; прямой FEM-проверки крайних пульсовых фаз здесь нет.</p>')
    page('Что установлено и что остаётся неразделённым',
      '<p>Причина направления подбора установлена численно: двуслойной модели не хватает Z, раздельная FEM с заданным жиром даёт избыток Z. '
      'Один свободный лёгочный параметр не устраняет эти расхождения при сохранённых остальных входах.</p>'
      '<p>Это проверка конкретной гипотезы 60 мм и конкретных фиксированных моделей. Она не определяет отдельно ошибку гипотезы 60 мм, '
      'ошибку эффективной толщины h, влияние неоднородности верхнего слоя и различие электродных моделей. '
      'Ни малое 0,1, ни большое 100 Ом·м не следует интерпретировать как индивидуальное измерение сопротивления лёгких.</p>'
      '<p>48 исходных базовых результатов перенесены из сохранённого расчёта; FEM заново не запускалась. '
      'Дополнительно выполнены прямые двуслойные вычисления для 24 сочетаний размера и способа получения ρ₆₀. '
      'В каждой кривой 151 точка; значения в найденных решениях сверены с исходными результатами. Дыхательные окна и исходные сигналы не изменены.</p>')
    css='body{font:15px Arial,sans-serif;line-height:1.45;background:#eef1f3;color:#17222b;margin:0}section{background:white;margin:20px auto;padding:28px;max-width:1280px}h1,h2{line-height:1.2}table{border-collapse:collapse;width:100%;font-size:12px;margin:18px 0}th,td{border:1px solid #aab7c0;padding:6px;text-align:left}th{background:#edf2f5}tr:nth-child(even){background:#f7f9fa}.plot{width:100%}nav{max-width:1280px;margin:20px auto}button{padding:10px}@page{size:A4 landscape;margin:10mm}@media print{body{background:white;font-size:10pt}section{margin:0;padding:0;max-width:none;break-after:page}table{font-size:8pt}th,td{padding:4px}thead{display:table-header-group}tr{break-inside:avoid}.plot{max-height:155mm;object-fit:contain}nav{display:none}}'
    doc='<!doctype html><html lang="ru"><meta charset="utf-8"><title>Георгий — конкретные расчёты и значения ρ</title><style>'+css+'</style><body><nav><button onclick="window.print()">Печатать открытые таблицы и графики</button></nav>'+''.join(pages)+'</body></html>'
    target=HERE/'Георгий_расчёты_и_все_значения_ро.html';target.write_text(doc,encoding='utf-8')
    csvwrite(HERE/'rho_each_calculation.csv',ledger);csvwrite(HERE/'flat_forward_probes.csv',probes)
    soup=BeautifulSoup(doc,'html.parser');assert len(soup.select('table'))==10 and not soup.select('details')
    assert all(x['src'].startswith('data:') for x in soup.select('img'))
    assert not soup.select('script[src],link[href],iframe')
    assert len(ledger)==48 and len(probes)==24
    manifest=dict(calculations=48,forward_curves=24,points_per_curve=151,all_tables_visible=True,standalone=True,
                  sources=sources,browser_print_verified=False,full_FEM_recomputed=False,
                  files=[dict(name=p.name,sha256=sha(p)) for p in HERE.iterdir() if p.is_file() and p.name!='verification.json'])
    (HERE/'verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(target);print('48 calculation rows; 24 direct curves; 10 visible tables; source-result equality passed')

if __name__=='__main__':
    with threadpool_limits(1):main()
