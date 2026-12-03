"""Descriptive CLEAR error tables. No extra hypothesis tests or detector reruns."""
from pathlib import Path
import csv, json, html
import numpy as np
ROOT=Path(__file__).resolve().parent
BATCH=ROOT/'main_batch_runs/2026-12-03_01-55-22'
OUT=BATCH/'analysis'

def build_error_tables():
    metrics=json.loads((BATCH/'metrics.json').read_text())
    freeze=json.loads((ROOT/'main_freeze.json').read_text())
    groups=freeze['density_group']; counts=[];rates=[]
    labels={'low':'Низкая','medium':'Средняя','high':'Высокая'}
    result=['<h2>Как читать таблицы ошибок</h2><p>FN — пропущенный GT-объект на кадре, FP — лишний выданный бокс, IDSW — переключение идентификатора по CLEAR при IoU=0,5. Оцениваются все размеченные кадры, включая прогнозы без запуска детектора; неизвестные XML-кадры исключены. GT здесь означает размеченные боксы, а не уникальные автомобили. Пять временных повторов не умножают ошибки: качество учитывается один раз на видео/k.</p><p>Абсолютные ошибки суммируются по 20 видео группы. Нормированные ошибки вычисляются для каждого видео как FN/GT и FP/GT ×100, IDSW/GT ×1000, затем усредняются с одинаковым весом видео. FP/GT не является долей ошибок среди предсказаний и может превышать 100. Δ = значение при k минус значение при k=1; единицы сохраняются. Это описательные оценки без дополнительных проверок значимости. Снижение IDSW на фоне роста FN не означает улучшения: меньше объектов остаётся в выдаче и может сменить ID.</p>']
    def tbl(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table>'
    bykey={(r['sequence'],int(r['tracker'].split('_k')[1])):r for r in metrics}
    for group in labels:
        seqs=[s for s,g in groups.items() if g==group];assert len(seqs)==20
        base=[bykey[s,1] for s in seqs];gt_total=sum(r['GT_dets'] for r in base)
        base_tot={key:sum(r[key] for r in base) for key in ['CLR_FN','CLR_FP','IDSW']}
        base_rates={key:float(np.mean([factor*r[key]/r['GT_dets'] for r in base])) for key,factor in [('CLR_FN',100),('CLR_FP',100),('IDSW',1000)]}
        cgroup=[];rgroup=[]
        for k in range(1,11):
            selected=[bykey[s,k] for s in seqs]
            assert all(r['CLR_TP']+r['CLR_FN']==r['GT_dets'] for r in selected)
            assert sum(r['GT_dets'] for r in selected)==gt_total
            total={key:sum(r[key] for r in selected) for key in base_tot}
            c=dict(group=group,k=k,n_videos=20,GT_dets=gt_total,FN=total['CLR_FN'],FP=total['CLR_FP'],IDSW=total['IDSW'],delta_FN=total['CLR_FN']-base_tot['CLR_FN'],delta_FP=total['CLR_FP']-base_tot['CLR_FP'],delta_IDSW=total['IDSW']-base_tot['IDSW'])
            counts.append(c);cgroup.append(c)
            values={key:float(np.mean([factor*r[key]/r['GT_dets'] for r in selected])) for key,factor in [('CLR_FN',100),('CLR_FP',100),('IDSW',1000)]}
            rate=dict(group=group,k=k,n_videos=20,mean_FN_per_100_GT=values['CLR_FN'],mean_FP_per_100_GT=values['CLR_FP'],mean_IDSW_per_1000_GT=values['IDSW'],delta_FN_per_100_GT=values['CLR_FN']-base_rates['CLR_FN'],delta_FP_per_100_GT=values['CLR_FP']-base_rates['CLR_FP'],delta_IDSW_per_1000_GT=values['IDSW']-base_rates['IDSW'])
            rates.append(rate);rgroup.append(rate)
        title=f'Ошибки: {labels[group].lower()} плотность'
        result.append('<h2>'+title+'</h2><p>20 видео; '+str(gt_total)+' GT-боксов на оценочных кадрах. Суммарные ошибки по группе и изменение относительно k=1:</p>')
        result.append(tbl(['k','FN','FP','IDSW','ΔFN','ΔFP','ΔIDSW'],[[r['k'],r['FN'],r['FP'],r['IDSW'],f"{r['delta_FN']:+d}",f"{r['delta_FP']:+d}",f"{r['delta_IDSW']:+d}"] for r in cgroup]))
        result.append('<p>Нормированные ошибки — средние по видео. FN и FP на 100 GT-боксов; IDSW на 1000 GT-боксов. Δ — разность с k=1 в тех же единицах.</p>')
        result.append(tbl(['k','FN /100 GT','FP /100 GT','IDSW /1000 GT','ΔFN /100 GT','ΔFP /100 GT','ΔIDSW /1000 GT'],[[r['k'],f"{r['mean_FN_per_100_GT']:.2f}",f"{r['mean_FP_per_100_GT']:.2f}",f"{r['mean_IDSW_per_1000_GT']:.2f}",f"{r['delta_FN_per_100_GT']:+.2f}",f"{r['delta_FP_per_100_GT']:+.2f}",f"{r['delta_IDSW_per_1000_GT']:+.2f}"] for r in rgroup]))
        result.append('<p>FN, FP и IDSW следует оценивать совместно: уменьшение FP или IDSW может сопровождать потерю объектов.</p>')
    for name,rows in [('error_counts_by_density.csv',counts),('error_rates_by_density.csv',rates)]:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'error_tables.json').write_text(json.dumps({'counts':counts,'rates':rates,'definition':'Absolute errors summed across20 videos; normalized rates averaged per video; one quality result per condition. Delta=k minus1. Counts refer to GT detections/boxes, not unique vehicle IDs.'},ensure_ascii=False,indent=2)+'\n')
    assert len(counts)==len(rates)==30
    return ''.join(result)
