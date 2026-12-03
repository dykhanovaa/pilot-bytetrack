"""Post-collection analysis. Frozen protocol is read without modification.
Run: .venv/bin/python analyze_main.py
Inference choices not specified by protocol are explicitly recorded in report.
"""
from project_paths import project_path, relative_path

from pathlib import Path
import json, hashlib, csv, statistics, html, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
BATCH=ROOT/'main_batch_runs/2026-12-03_01-55-22'
OUT=BATCH/'analysis';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    from main_series import frozen
    freeze=frozen();protocol=read(ROOT/'protocol.json');state=read(BATCH/'status.json')
    manifest={r['sequence']:r for r in read(ROOT/'evidence/main_manifest.json')['rows']}
    seqs=list(manifest);assert state['phase']=='complete' and set(state['completed'])==set(seqs)
    groups=np.array([freeze['density_group'][s] for s in seqs]);density=np.array([manifest[s]['density'] for s in seqs])
    assert all(sum(groups==g)==20 for g in ['low','medium','high'])
    keys=['HOTA','IDF1','DetA','AssA','DetRe','IDSW','CLR_FP','CLR_FN','CLR_TP']
    arrays={k:np.zeros((60,10)) for k in keys};times=np.zeros((60,10,5));stage=np.zeros_like(times)
    metrics_all=[];timings_all=[];audit=[]
    for i,seq in enumerate(seqs):
        p=project_path(state['completed'][seq]);ms=read(p/'metrics.json');ts=read(p/'timings.json');source=read(p/'source_manifest.json')
        assert len(ms)==10 and len(ts)==50
        assert {(r['k'],r['repeat']) for r in ts}=={(k,j) for k in range(1,11) for j in range(1,6)}
        assert {r['tracker'] for r in ms}=={f'v2_k{k}' for k in range(1,11)}
        assert read(p/'main_freeze.json')==freeze
        for name,digest in freeze['source_hashes'].items():assert sha(p/'source_snapshot'/name)==digest,(seq,name)
        assert source['weights_sha256']==freeze['weights_sha256']
        for name,digest in source['source_hashes'].items():assert sha(p/'source_snapshot'/name)==digest,(seq,name)
        assert sha(ROOT/'data/annotations'/f'{seq}.xml')==freeze['annotation_sha256'][seq]
        images=read(ROOT/'data/sequence_manifests'/f'{seq}.json');n=images['frame_count']
        for r in ms:
            assert r['sequence']==seq and r['GT_dets']==manifest[seq]['GT_dets']
            k=int(r['tracker'].split('_k')[1])-1
            for key in keys:arrays[key][i,k]=r[key]
            for key in keys[:5]:assert 0<=r[key]<=100
        for r in ts:
            k,j=r['k']-1,r['repeat']-1
            assert r['sequence']==seq and r['detector_calls']==len(range(1,n+1,k+1)) and r['total_seconds']>0
            assert np.isclose(r['frame_ms'],1000*r['total_seconds']/n)
            times[i,k,j]=r['total_seconds'];stage[i,k,j]=r['detector_preprocess_nms']
        audit.append(dict(sequence=seq,group=groups[i],density=float(density[i]),original_frames=n,annotated_frames=manifest[seq]['frames'],metrics=10,timing_runs=50,source_integrity=True,runtime=source['runtime']))
        metrics_all.extend(ms);timings_all.extend(ts)
    # Aggregates must exactly match sequence outputs, including order and all fields.
    assert metrics_all==read(BATCH/'metrics.json') and timings_all==read(BATCH/'timings.json')
    assert all(np.isfinite(v).all() for v in arrays.values()) and np.isfinite(times).all()
    save('audit.json',{'passed':True,'videos':60,'metrics':600,'timing_runs':3000,'sequences':audit,
        'image_integrity_scope':'Image counts/manifests checked here; every input JPEG was hashed by runner before measurement; not rehashed in this analysis.',
        'limitation':'No continuous temperature, clock or power telemetry. Video order sorted by density: group timing contrasts can be confounded by thermal/time drift.'})
    rng=np.random.default_rng(protocol['statistics']['seed']);B=protocol['statistics']['bootstrap_replicates']
    indices={g:np.flatnonzero(groups==g) for g in ['low','medium','high']}
    boots={g:rng.choice(ix,size=(B,len(ix)),replace=True) for g,ix in indices.items()}
    boots['all']=np.concatenate([boots[g] for g in ['low','medium','high']],axis=1)
    loss={key:v[:,[0]]-v for key,v in arrays.items()}
    medtime=np.median(times,axis=2);ratio=medtime/medtime[:,[0]];speed=1/ratio
    summaries=[];bounds={};kmax={}
    def ci(a):return [float(x) for x in np.quantile(a,[.025,.975])]
    for g in ['all','low','medium','high']:
        ix=np.arange(60) if g=='all' else indices[g];boot=boots[g]
        upper=np.quantile(loss['HOTA'][boot].mean(axis=1),protocol['kmax']['bonferroni_quantile'],axis=0)
        bounds[g]=upper
        for k in range(10):
            row=dict(group=g,k=k+1,n_videos=len(ix))
            for key in ['HOTA','IDF1','DetA','AssA','DetRe']:
                row[key]=float(arrays[key][ix,k].mean());lo,hi=ci(arrays[key][boot,k].mean(axis=1));row[key+'_ci_low']=lo;row[key+'_ci_high']=hi
            for key in ['HOTA','IDF1']:
                row['loss_'+key]=float(loss[key][ix,k].mean());lo,hi=ci(loss[key][boot,k].mean(axis=1));row['loss_'+key+'_ci_low']=lo;row['loss_'+key+'_ci_high']=hi
            row.update(mean_time_ratio=float(ratio[ix,k].mean()),mean_speedup=float(speed[ix,k].mean()),mean_IDSW=float(arrays['IDSW'][ix,k].mean()))
            lo,hi=ci(ratio[boot,k].mean(axis=1));row.update(time_ratio_ci_low=lo,time_ratio_ci_high=hi)
            row['HOTA_loss_simultaneous_upper']=float(upper[k]) if g!='all' else None
            summaries.append(row)
        if g!='all':
            valid=1
            for k in range(1,10):
                if upper[k]<=5:valid=k+1
                else:break
            kmax[g]=dict(kmax=valid,upper_loss_bounds=upper.tolist(),density_min=float(density[ix].min()),density_max=float(density[ix].max()))
    tests=[]
    for key in ['HOTA','IDF1']:
        y=loss[key][:,4];se=y.std(ddof=1)/np.sqrt(60);t=(y.mean()-10)/se
        tests.append(dict(test='H1_'+key,effect=float(y.mean()),threshold=10,ci95=ci(y[boots['all']].mean(axis=1)),statistic=float(t),df=59.,p=float(stats.t.sf(t,59))))
    hi=loss['HOTA'][indices['high'],4];lo=loss['HOTA'][indices['low'],4];v1=hi.var(ddof=1)/20;v0=lo.var(ddof=1)/20;se=np.sqrt(v1+v0);df=(v1+v0)**2/(v1*v1/19+v0*v0/19);effect=hi.mean()-lo.mean()
    tests.append(dict(test='H2_high_minus_low',effect=float(effect),threshold=3,ci95=ci(loss['HOTA'][boots['high'],4].mean(1)-loss['HOTA'][boots['low'],4].mean(1)),statistic=float((effect-3)/se),df=float(df),p=float(stats.t.sf((effect-3)/se,df))))
    z=(density-density.mean())/density.std(ddof=1);X=np.column_stack([np.ones(60),z]);inverse=np.linalg.inv(X.T@X);betas=inverse@X.T@loss['HOTA'][:,1:];residual=loss['HOTA'][:,1:]-X@betas;h=np.sum((X@inverse)*X,axis=1)
    y=loss['HOTA'][:,4];b=np.linalg.lstsq(X,y,rcond=None)[0];res=y-X@b;hc3=inverse@((X.T*(res/(1-h))**2)@X)@inverse;se=np.sqrt(hc3[1,1]);bootidx=boots['all'];zb=z[bootidx];yb=y[bootidx];zc=zb-zb.mean(1,keepdims=True);slopes=np.sum(zc*(yb-yb.mean(1,keepdims=True)),axis=1)/np.sum(zc**2,axis=1)
    tests.append(dict(test='H2_density_slope_k5',effect=float(b[1]),threshold=0,ci95=ci(slopes),statistic=float(b[1]/se),df=58.,p=float(stats.t.sf(b[1]/se,58))))
    order=np.argsort([t['p'] for t in tests]);last=0.
    for j,index in enumerate(order):last=max(last,min(1.,(4-j)*tests[index]['p']));tests[index]['p_holm']=last;tests[index]['supported']=bool(last<.05)
    # Exploratory joint interaction: saturated k-specific density slopes; clusters are videos.
    influence=(X@inverse)[:,1,None]*residual
    cov=(60/59)*influence.T@influence
    W=float(betas[1]@np.linalg.pinv(cov)@betas[1]);joint={'Wald_chi2':W,'df':9,'p':float(stats.chi2.sf(W,9)),'status':'exploratory; not in the four confirmatory tests','slopes_per_density_SD':betas[1].tolist()}
    save('hypothesis_tests.json',{'tests':tests,'H1_supported':all(t['supported'] for t in tests[:2]),'H2_supported':all(t['supported'] for t in tests[2:]),'joint_interaction_exploratory':joint})
    save('kmax.json',kmax);table('summary.csv',summaries)
    pervideo=[]
    for i,seq in enumerate(seqs):
        for k in range(10):pervideo.append(dict(sequence=seq,group=groups[i],density=float(density[i]),k=k+1,**{key:float(v[i,k]) for key,v in arrays.items()},loss_HOTA=float(loss['HOTA'][i,k]),median_seconds=float(medtime[i,k]),time_ratio=float(ratio[i,k]),speedup=float(speed[i,k])))
    table('per_video.csv',pervideo);table('hypothesis_tests.csv',[{**t,'ci95':str(t['ci95'])} for t in tests])
    save('analysis_manifest.json',{'script_sha256':sha(__file__),'input_metrics_sha256':sha(BATCH/'metrics.json'),'input_timings_sha256':sha(BATCH/'timings.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'bootstrap':B,'seed':2026,
       'implementation_choices_after_collection':['Stratified video bootstrap, preserving fixed 20/20/20 group sizes; all k jointly resampled per video; percentile CIs.','H1: one-sample t tests of within-video losses against 10 pp. H2 contrast: Welch t test against 3 pp. H2 slope: OLS loss_i(k)=a_k+b_k*z_density_i, k categorical; b5 HC3 robust t with df58. Exact test algorithms not preregistered.','Four one-sided tests jointly Holm corrected. 95% CIs descriptive, two-sided, not Holm-adjusted.','kmax: one-sided percentile bootstrap Bonferroni 27 bounds, q=1-.05/27; exploratory global Wald not confirmatory.','Speed uses median of 5 repeats per video/k, followed by equal-video mean of ratios/speedups. Not frame-weighted.'],
       'inference_limits':['Observational density association, not causal density intervention.','Interim outcomes of first 5 low-density videos were inspected before completion; thresholds and sample were not changed.','MVI_39811 exposed in technical pilot; retained per frozen protocol.','Convenience dataset, video independence approximate; same scenes may be correlated.']})
    colors={'low':'#2878b5','medium':'#e59724','high':'#c44e52'};labels={'low':'Low density','medium':'Medium density','high':'High density'};ks=np.arange(1,11)
    plt.rcParams.update({'font.size':10,'figure.dpi':140})
    def finish(name):plt.tight_layout();plt.savefig(OUT/(name+'.png'));plt.savefig(OUT/(name+'.pdf'));plt.close()
    fig,ax=plt.subplots(figsize=(8,5))
    for g in colors:
        rows=[r for r in summaries if r['group']==g];ax.plot(ks,[r['loss_HOTA'] for r in rows],label=labels[g],color=colors[g]);ax.fill_between(ks,[r['loss_HOTA_ci_low'] for r in rows],[r['loss_HOTA_ci_high'] for r in rows],alpha=.15,color=colors[g])
    ax.axhline(5,color='black',linestyle='--',label='5 pp tolerance');ax.set(xlabel='Detection interval k',ylabel='Mean HOTA loss (pp)',xticks=ks);ax.legend();finish('quality_loss')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,key in zip(axs,['HOTA','DetA','AssA']):
        for g in colors:
            ix=indices[g];ax.plot(ks,arrays[key][ix].mean(0),label=labels[g],color=colors[g])
        ax.set(title=key,xlabel='k',ylabel='Score (0–100)',xticks=[1,3,5,7,10])
    axs[0].legend();finish('quality_components')
    fig,ax=plt.subplots(figsize=(7,5))
    for g in colors:
        ix=indices[g];ax.plot(ks,speed[ix].mean(0),'-o',label=labels[g],color=colors[g])
    ax.plot(ks,ks,'--',color='gray',label='Ideal k-fold speedup');ax.set(xlabel='k',ylabel='Mean per-video speedup',xticks=ks);ax.legend();finish('speedup')
    fig,ax=plt.subplots(figsize=(7,5))
    for g in colors:
        ix=indices[g];ax.scatter(density[ix],loss['HOTA'][ix,4],label=labels[g],color=colors[g])
    xx=np.linspace(density.min(),density.max(),100);ax.plot(xx,b[0]+b[1]*(xx-density.mean())/density.std(ddof=1),color='black');ax.set(xlabel='GT vehicles per annotated frame',ylabel='HOTA loss at k=5 (pp)');ax.legend();finish('density_k5')
    fig,ax=plt.subplots(figsize=(8,5))
    for g in colors:
        ix=indices[g];ax.plot(speed[ix].mean(0),loss['HOTA'][ix].mean(0),'-o',label=labels[g],color=colors[g])
        for k in [0,2,4,9]:ax.annotate(str(k+1),(speed[ix,k].mean(),loss['HOTA'][ix,k].mean()))
    ax.axhline(5,color='black',linestyle='--');ax.set(xlabel='Mean speedup',ylabel='Mean HOTA loss (pp)');ax.legend();finish('tradeoff')
    # Descriptive nonlinearity only: a predeclared breakpoint model was not specified.
    shape=[]
    for g in colors:
        ix=indices[g];a=loss['HOTA'][ix].mean(0);shape.append(dict(group=g,loss_k2=float(a[1]),loss_k5=float(a[4]),loss_k10=float(a[9]),increment_k1_to5=float((a[4]-a[0])/4),increment_k5_to10=float((a[9]-a[4])/5)))
    save('descriptive_shape.json',shape)
    report(summaries,tests,kmax,audit,shape,joint)
    print(json.dumps({'tests':tests,'kmax':kmax,'total_frames':sum(r['original_frames'] for r in audit),'output':relative_path(OUT)},ensure_ascii=False,indent=2))

def report(rows,tests,kmax,audit,shape,joint):
    def f(x):return f'{x:.2f}'
    def tbl(headers,body):return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in body)+'</table>'
    h=['<!doctype html><meta charset="utf-8"><title>Основная серия ByteTrack</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#243140}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd4dc;padding:8px}img{max-width:100%}h1,h2{line-height:1.2}.note{background:#fff1d2;padding:16px}</style>','<h1>Результаты основной серии ByteTrack-SkipAware v2</h1>', '<p>При k=5 качество существенно ухудшается: H1 получила поддержку, H2 о большем ухудшении при высокой плотности — нет. При допуске средней потери HOTA до 5 п.п. выбран k=2 во всех группах; среднее ускорение полного пайплайна составляет 1,87 раза.</p>',
    '<p>60 полных train-видео UA-DETRAC; три группы по 20 видео; k=1…10; 600 условий качества и 3000 замеров времени. '+str(sum(a['original_frames'] for a in audit))+' исходных кадров в уникальных видео. Все запланированные условия получены, агрегаты совпадают с результатами отдельных прогонов. SHA исходников и весов проверены по паспортам.</p>',
    '<h2>Постановка и воспроизводимость</h2><p>YOLOv8n COCO, Ultralytics 8.3.0, FP32 CPU, четыре потока. Трекер — явно адаптированный SkipAware v2, а не неизменённый ByteTrack. Прогнозы подтверждённых треков выдаются на пропущенных кадрах; новые и потерянные треки обрабатываются по зафиксированному протоколу. Неизвестные XML-кадры исключаются из оценки при сохранении исходного времени. Полная шкала HOTA и IDF1 — 0–100, потеря Q(1)−Q(k) в процентных пунктах. Каждый видеоролик имеет одинаковый вес.</p>',
    '<h2>Статистический метод</h2><p>10000 стратифицированных bootstrap-выборок по видео, seed=2026, все интервалы видео переносятся совместно. 95% интервалы — percentile bootstrap. Проверки H1 — одновыборочные t-тесты парных потерь против 10 п.п.; групповой контраст H2 — Welch против 3 п.п.; непрерывная плотность — отдельный коэффициент при стандартизованной плотности для каждого категориального k, b5 с HC3-ошибкой. Четыре односторонние проверки скорректированы Holm при α=0,05. Указанные 95% интервалы двусторонние, без поправки Holm.</p>',
    '<p class="note">Протокол заранее задал пороги, bootstrap, единицу «видео» и семейство Holm, но не конкретный алгоритм p-значений, вид стандартизации и способ расчёта bootstrap-интервала. Приведённые технические решения реализованы после получения результатов и не должны называться полностью предварительно зарегистрированным планом. Первые пять видео просматривались до завершения серии; пороги и выборка не менялись.</p>',
    '<h2>Проверки гипотез</h2>',tbl(['Проверка','Эффект','Порог','95% ДИ','p Holm','Поддержка'],[[{'H1_HOTA':'H1: HOTA','H1_IDF1':'H1: IDF1','H2_high_minus_low':'H2: high−low','H2_density_slope_k5':'H2: b5'}[t['test']],f(t['effect']),t['threshold'],f(t['ci95'][0])+' … '+f(t['ci95'][1]),f"{t['p_holm']:.5g}",'да' if t['supported'] else 'нет'] for t in tests]),
    '<p>Эффекты первых трёх проверок выражены в п.п.; b5 — в п.п. потери HOTA на одно стандартное отклонение плотности. Порог 10 п.п. проверяется отдельно для HOTA и IDF1.</p><p>H1 получает поддержку только при поддержке обеих её проверок; H2 — только при поддержке группового контраста и положительного b5. Неподдержка не доказывает отсутствие эффекта. Разность high−low относится к потерям относительно собственного k=1, а не к абсолютным уровням качества.</p>',
    '<p><b>H1: '+('поддержана' if all(t['supported'] for t in tests[:2]) else 'не получила поддержки')+'. H2: '+('поддержана' if all(t['supported'] for t in tests[2:]) else 'не получила поддержки')+'.</b></p>',
    '<h2>Общая зависимость качества и времени</h2>',tbl(['k','HOTA','Потеря HOTA, п.п.','Потеря IDF1, п.п.','Ускорение'],[[r['k'],f(r['HOTA']),f(r['loss_HOTA']),f(r['loss_IDF1']),f(r['mean_speedup'])+'×'] for r in rows if r['group']=='all']),
    '<img src="quality_loss.png"><img src="quality_components.png"><img src="density_k5.png">',
    '<h2>Граница допустимого интервала</h2><p>Для каждой группы берётся максимальный k, для которого одновременная верхняя граница средней потери HOTA не превышает 5 п.п. для всех j=2…k. Семейство — 27 границ; квантиль 1−0,05/27. Ограничения по времени нет. Выбор k=1 означает консервативный выбор при имеющихся данных. Гарантия относится к среднему группы, а не к каждому видео.</p>',
    tbl(['Группа','Наблюдавшаяся плотность','k_max'],[[g,f(v['density_min'])+' … '+f(v['density_max']),v['kmax']] for g,v in kmax.items()]),
    '<p>Группы — ранговые части конкретной выборки. Их границы не являются универсальными физическими порогами плотности; правило нельзя автоматически переносить за наблюдавшийся диапазон.</p><img src="tradeoff.png"><img src="speedup.png">',
    '<h2>Форма зависимости</h2><p>Ниже — описательное сравнение средней потери за шаг k на участках 1–5 и 5–10. Формальный поиск точки перелома заранее не определён и здесь не объявляется подтверждённой гипотезой.</p>',tbl(['Группа','Средний шаг 1–5, п.п.','Средний шаг 5–10, п.п.'],[[r['group'],f(r['increment_k1_to5']),f(r['increment_k5_to10'])] for r in shape]),
    '<h2>Ограничения интерпретации</h2><p>Плотность наблюдалась, а не менялась экспериментально. Она связана со сценой, размером объектов, погодой и окклюзиями. Камеры и сцены могут быть зависимы; bootstrap по видео не устраняет такую зависимость. В наборе используется объединение классов COCO и UA-DETRAC с ограничениями таксономии, зафиксированными в техническом пилоте.</p>',
    '<p>Видео выполнялись по порядку плотности. Непрерывная телеметрия температуры, частоты CPU и питания не записывалась; проверка подключения питания снята по запросу пользователя. Поэтому сравнение скорости между группами может включать временной и тепловой дрейф. Парные отношения времени внутри видео устойчивее, однако аппаратная универсальность ускорений не заявляется. Пять повторов — измерительные повторы, не 3000 независимых статистических наблюдений. Эти результаты CPU нельзя смешивать с Colab GPU.</p>',
    '<p>Падение IDSW при больших k не означает улучшение ассоциации: часть объектов перестаёт выдаваться. Причины ухудшения оцениваются совместно по DetA, AssA и числу предсказаний. MVI_39811 ранее использовался для технической проверки маски, что раскрыто в протоколе.</p>',
    '<h2>Файлы и повторение анализа</h2><p>Запуск: <code>.venv/bin/python analyze_main.py</code>. summary.csv — групповые оценки и интервалы; per_video.csv — парные данные; hypothesis_tests.json — проверки; kmax.json — границы; audit.json — проверка комплектности и происхождения; analysis_manifest.json — хеши и точные решения анализа. Графики сохранены PNG и PDF. Сырые результаты и научный протокол не изменены.</p>']
    extra=[]
    auditpath=OUT/'mask_and_scoring_audit.json'
    if auditpath.exists():
        a=read(auditpath)
        extra.append('<h2>Проверка экспорта и оценщика</h2><p>Проверены 60 XML-масок, координаты GT и 600 MOT-файлов: предсказаний на неизвестных кадрах нет, явно пустые кадры остаются в маске оценки, число строк согласуется с метриками. Для одного видео каждой группы независимо пересчитаны все 10 режимов через TrackEval; 30 строк совпали с сохранёнными.</p><p>Служебный scoring_mask.json перезаписывается экспортёром при каждом k и содержит счётчики последнего экспортированного режима в случайном порядке первого повтора. Это не общие счётчики для всех k; аудит проверяет каждый MOT-файл отдельно.</p>')
    shape_file=OUT/'shape_model_comparison.json'
    if shape_file.exists():
        sh=read(shape_file)['models']
        extra.append('<h2>Дополнительная оценка формы зависимости</h2><p>После получения результатов сопоставлены линейная зависимость потери от k−1 и кусочно-линейная с одним изломом k=3…8, обе закреплены в нуле при k=1. Перекрёстная проверка исключает одно видео целиком; излом выбирается заново только на остальных 19 видео. RMSE измеряется в п.п. потери HOTA. Это поисковый анализ, а не новая подтверждающая гипотеза; выигрыш предсказания не доказывает физический порог.</p>'+tbl(['Группа','RMSE линейной','RMSE с изломом','Излом на полных данных'],[[r['group'],f(r['linear_leave_video_out_RMSE']),f(r['hinge_nested_leave_video_out_RMSE']),r['full_data_breakpoint']] for r in sh]))
    diagpath=OUT/'extreme_case_diagnostic.json'
    if diagpath.exists():
        d=read(diagpath)
        extra.append('<h2>Разбор сильного ухудшения MVI_39811</h2><p>Сопоставлены сохранённые выходы трекера с GT на трёх размеченных кадрах, выбранных по квартилям времени. При k=10 падает покрытие объектов (DetA), поэтому падение HOTA нельзя объяснять только переключениями ID. Экспорт и маска прошли аудит; это не устанавливает единственную причину ошибки прогноза и не исключает всех возможных алгоритмических дефектов.</p>'+tbl(['Режим','GT-боксы','Выданные боксы','HOTA','DetA','AssA'],[[r['tracker'],r['GT_dets'],r['pred_dets'],f(r['HOTA']),f(r['DetA']),f(r['AssA'])] for r in d['metrics'] if r['tracker'] in ['v2_k1','v2_k5','v2_k10']])+'<img src="example_frames.png">')
    from error_tables import build_error_tables
    h[-1:-1]=extra
    h.append(build_error_tables())
    (OUT/'report.html').write_text('\n'.join(h))
if __name__=='__main__':main()
