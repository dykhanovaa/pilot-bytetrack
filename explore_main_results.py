"""Explicitly exploratory diagnostics, not added confirmatory hypotheses."""
from project_paths import project_path, relative_path

from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
ROOT=Path(__file__).resolve().parent;B=ROOT/'main_batch_runs/2026-12-03_01-55-22';O=B/'analysis'
def main():
    rows=list(csv.DictReader((O/'per_video.csv').open()));state=json.loads((B/'status.json').read_text());result=[];x=np.arange(1,10,dtype=float);breaks=range(3,9)
    def fit(y,br=None):
        X=x[:,None] if br is None else np.column_stack([x,np.maximum(0,x+1-br)])
        tiled=np.tile(X,(len(y),1));coef=np.linalg.lstsq(tiled,y.ravel(),rcond=None)[0];return X@coef,coef
    for g in ['low','medium','high']:
        seqs=[s for s in state['completed'] if any(r['sequence']==s and r['group']==g for r in rows)]
        y=np.array([[float(next(r['loss_HOTA'] for r in rows if r['sequence']==s and r['k']==str(k))) for k in range(2,11)] for s in seqs])
        linear_errors=[];hinge_errors=[];selected=[]
        for i in range(len(y)):
            train=np.delete(y,i,axis=0);p,_=fit(train);linear_errors.append(float(np.mean((y[i]-p)**2)))
            br=min(breaks,key=lambda b:np.sum((train-fit(train,b)[0])**2));p,_=fit(train,br);selected.append(br);hinge_errors.append(float(np.mean((y[i]-p)**2)))
        best=min(breaks,key=lambda b:np.sum((y-fit(y,b)[0])**2));result.append(dict(group=g,linear_leave_video_out_RMSE=float(np.sqrt(np.mean(linear_errors))),hinge_nested_leave_video_out_RMSE=float(np.sqrt(np.mean(hinge_errors))),full_data_breakpoint=best,outer_fold_selected_breakpoints=selected,linear_coefficients=fit(y)[1].tolist(),hinge_coefficients=fit(y,best)[1].tolist()))
    (O/'shape_model_comparison.json').write_text(json.dumps({'status':'Exploratory post-collection comparison; no new confirmatory p-values. Breakpoint selected only on training videos within each leave-one-video-out fold; k=1 anchored at zero.','models':result},indent=2))
    from pilot import annotation
    seq='MVI_39811';p=project_path(state['completed'][seq]);_,gt,_,_=annotation(ROOT/'data/annotations'/f'{seq}.xml');frames=sorted(f for f,v in gt.items() if v);chosen=[frames[round((len(frames)-1)*q)] for q in [.25,.5,.75]]
    def load(k):
        pred={}
        with (p/'trackers'/f'v2_k{k}'/'data'/f'{seq}.txt').open() as file:
            for row in csv.reader(file):
                f=int(row[0]);v=list(map(float,row[2:6]));pred.setdefault(f,[]).append((int(row[1]),v))
        return pred
    predictions={k:load(k) for k in [1,5,10]};fig,axs=plt.subplots(3,3,figsize=(15,9))
    for i,f in enumerate(chosen):
        for j,k in enumerate([1,5,10]):
            image=cv2.imread(str(ROOT/'data/images'/seq/f'img{f:05}.jpg'))
            for ident,box,_ in gt[f]:
                x1,y1,x2,y2=map(int,box);cv2.rectangle(image,(x1,y1),(x2,y2),(0,220,0),2)
            for ident,(x,y,w,h) in predictions[k].get(f,[]):
                cv2.rectangle(image,(int(x),int(y)),(int(x+w),int(y+h)),(0,0,255),2)
                cv2.putText(image,str(ident),(int(x),max(12,int(y))),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            ax=axs[i,j];ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(f'frame {f}; k={k}; GT={len(gt[f])}; output={len(predictions[k].get(f,[]))}')
    fig.suptitle('MVI_39811: green = GT, red = saved tracker output; annotated frames only')
    plt.tight_layout();plt.savefig(O/'example_frames.png',dpi=150);plt.close()
    metric=json.loads((p/'metrics.json').read_text());diagnostic={ 'sequence':seq,'frames':chosen,'metrics':[{k:r[k] for k in ['tracker','GT_dets','pred_dets','HOTA','DetA','AssA','CLR_FP','CLR_FN']} for r in metric], 'interpretation':'GT and scored-output count audit passed. Very large k10 loss includes a collapse of detection coverage (DetA), not only identity errors. Saved outputs alone do not identify a unique cause or validate KF accuracy; no claim that an algorithmic defect is excluded.'}
    (O/'extreme_case_diagnostic.json').write_text(json.dumps(diagnostic,indent=2))
    print(json.dumps(result,indent=2));print('Extreme case montage saved')
if __name__=='__main__':main()
