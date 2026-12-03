"""One FULL train-video mask check, plus an explicitly empty-frame control."""
from pathlib import Path
import json,csv,copy
import cv2,numpy as np,torch
from ultralytics import YOLO
from pilot import ROOT,annotation,boxes,clip,valid,write_mot
from skip_aware import SkipAware
from scoring import export_scored,evaluate_counts
from provenance import capture

SEQ='MVI_39811';OUT=ROOT/'evidence/revision_review/full_train_mask'

def controls():
    box=np.array([20,20,60,60.]);gt={1:[(1,box,'car')],3:[(1,box,'car')]}
    pred={1:[[20,20,60,60,1,.9]],2:[[200,20,240,60,2,.9]],3:[[20,20,60,60,1,.9]]}
    reports=[]
    for name,reference in [('unannotated',gt),('explicit_empty',{1:gt[1],2:[],3:gt[3]})]:
        base=OUT/'controls'/name
        mask=export_scored(base/'gt',base/'trackers'/'test','control',reference,pred,3)
        result=evaluate_counts(base/'gt',base/'trackers',{'control':3},['test'])[0]
        reports.append(dict(case=name,mask=mask,result=result))
    assert reports[0]['result']['CLR_FP']==0
    assert reports[1]['result']['CLR_FP']==1
    assert reports[0]['mask']['excluded_predictions']==1
    assert reports[1]['mask']['excluded_predictions']==0
    (OUT/'empty_vs_unknown_control.json').write_text(json.dumps(reports,indent=2)+'\n')
    print('PASS same prediction: unannotated frame FP=0; explicitly empty frame FP=1',flush=True)
    return reports

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    source=json.loads((ROOT/'data/sequence_manifests'/(SEQ+'.json')).read_text());length=source['frame_count']
    regions,gt,counts,attrs=annotation(ROOT/'data/annotations'/(SEQ+'.xml'))
    assert length==1070 and len(gt)==500
    unknown=sorted(set(range(1,length+1))-set(gt));assert unknown
    model=YOLO(str(ROOT/'yolov8n.pt'));tr=SkipAware();pred={};trace=[]
    for frame in range(1,length+1):
        path=ROOT/'data/images'/SEQ/f'img{frame:05}.jpg'
        image=cv2.imread(str(path));assert image is not None and image.shape[:2]==(540,960)
        observed=(frame-1)%5==0;rows=[]
        if observed:
            result=model.predict(image,imgsz=640,rect=False,conf=.1,iou=.7,max_det=300,
                agnostic_nms=True,classes=[2,5,7],augment=False,device='cpu',half=False,verbose=False)[0]
            for row in result.boxes.cpu().numpy().data:
                b=clip(row[:4])
                if valid(b,regions):rows.append([*b,float(row[4]),0])
        result=tr.step(boxes(rows) if observed else None,observed=observed)
        assert tr.frame_id==frame
        pred[frame]=[]
        for row in result:
            row=row.copy();row[:4]=clip(row[:4])
            if valid(row[:4],regions):pred[frame].append(row.tolist())
        trace.append(dict(original_frame=frame,tracker_frame=tr.frame_id,
            annotated=frame in gt,detector_ran=observed,output_count=len(pred[frame])))
        if frame%100==0:print('TRACKED',frame,'/',length,flush=True)
    write_mot(OUT/'raw_tracker.txt',pred)
    with (OUT/'timeline.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=trace[0]);w.writeheader();w.writerows(trace)
    (OUT/'predictions_all_original_frames.json').write_text(json.dumps(pred)+'\n')
    # The full actual predictor output is kept; masking is only for evaluation.
    sentinel_frame=unknown[0]
    injected=copy.deepcopy(pred);injected[sentinel_frame].append([20,20,60,60,1000000,.9,0,0])
    gtroot=OUT/'evaluation'/'gt';trroot=OUT/'evaluation'/'trackers';masks={}
    for name,output in [('actual',pred),('injected_unknown',injected)]:
        masks[name]=export_scored(gtroot,trroot/name,SEQ,gt,output,length)
    scored=evaluate_counts(gtroot,trroot,{SEQ:length},['actual','injected_unknown'])
    baseline={k:v for k,v in scored[0].items() if k!='tracker'}
    additional={k:v for k,v in scored[1].items() if k!='tracker'}
    assert baseline==additional,'Unknown-frame prediction affected a scored metric'
    # Negative control: incorrectly treating every missing XML frame as empty GT.
    false_empty_gt={f:gt.get(f,[]) for f in range(1,length+1)}
    wrongroot=OUT/'wrong_mask_control';wrong_masks={}
    for name,output in [('actual',pred),('injected_unknown',injected)]:
        wrong_masks[name]=export_scored(wrongroot/'gt',wrongroot/'trackers'/name,SEQ,false_empty_gt,output,length)
    wrong=evaluate_counts(wrongroot/'gt',wrongroot/'trackers',{SEQ:length},['actual','injected_unknown'])
    assert wrong[1]['CLR_FP']==wrong[0]['CLR_FP']+1
    controls_result=controls()
    summary=dict(sequence=SEQ,source_manifest=str((ROOT/'data/sequence_manifests'/(SEQ+'.json')).relative_to(ROOT)),
        k=5,original_frames=length,annotated_frames=len(gt),unannotated_frames=len(unknown),
        first_unannotated_frame=sentinel_frame,tracker_clock_preserved=True,
        natural_predictions_on_unknown=sum(len(pred[f]) for f in unknown),
        injected_sentinel_frame=sentinel_frame,injection_is_artificial_control=True,
        masked_metrics=scored,unmasked_wrong_control_metrics=wrong,mask=masks['actual'],
        empty_control_FP=[r['result']['CLR_FP'] for r in controls_result])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    capture(OUT,{'purpose':'full train-video annotation-mask technical gate, not hypothesis testing',
                 'sequence':SEQ,'tracker_version':SkipAware.VERSION})
    vis=OUT/'frames';vis.mkdir(exist_ok=True)
    for frame in [206,207,260,261]:
        image=cv2.imread(str(ROOT/'data/images'/SEQ/f'img{frame:05}.jpg'))
        for ident,b,typ in gt.get(frame,[]):
            x,y,u,v=map(int,b);cv2.rectangle(image,(x,y),(u,v),(0,200,0),2)
        for row in pred[frame]:
            x,y,u,v=map(int,row[:4]);cv2.rectangle(image,(x,y),(u,v),(0,0,255),2)
        label=f'{SEQ} frame={frame} tracker={trace[frame-1]["tracker_frame"]} '+('ANNOTATED' if frame in gt else 'UNKNOWN GT - NOT SCORED')
        cv2.putText(image,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,100,0),2)
        cv2.imwrite(str(vis/f'frame_{frame}.jpg'),image)
    print('PASS FULL VIDEO',length,'original frames;',len(gt),'annotated;',len(unknown),'not scored',flush=True)
    print('PASS masked injection leaves all metrics unchanged; wrong mask adds exactly one FP',flush=True)
if __name__=='__main__':main()
