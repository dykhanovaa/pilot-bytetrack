"""Validate frame mask, GT export and representative TrackEval recomputation."""
from project_paths import project_path, relative_path

from pathlib import Path
import json, hashlib, csv
import numpy as np
from collections import Counter
from pilot import ROOT,annotation
from scoring import evaluate_counts
B=ROOT/'main_batch_runs/2026-12-03_01-55-22';O=B/'analysis'
def read(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f:
        return [list(map(float,r)) for r in csv.reader(f) if r]
def main():
    s=read(B/'status.json');records=[];examples=[]
    for seq,path in s['completed'].items():
        p=project_path(path);regions,gt,_,_=annotation(ROOT/'data/annotations'/f'{seq}.xml');mask=read(p/'gt'/seq/'scoring_mask.json');annot=set(gt)
        assert mask['annotated_frames']==sorted(gt)
        assert mask['annotated_empty_frames']==sorted(f for f,v in gt.items() if not v)
        assert set(mask['unannotated_frames'])==set(range(1,mask['original_frame_count']+1))-annot
        gtrows=rows(p/'gt'/seq/'gt/gt.txt');assert len(gtrows)==sum(map(len,gt.values()))
        # Verify saved original xywh GT boxes, IDs and frame numbers.
        expected={(f,ident):box for f,rs in gt.items() for ident,box,_ in rs}
        for row in gtrows:
            frame,ident=map(int,row[:2]);box=expected[(frame,ident)];assert np.allclose(row[2:6],[box[0],box[1],box[2]-box[0],box[3]-box[1]],atol=1.1e-5,rtol=0)
        assert len({(int(row[0]),int(row[1])) for row in gtrows})==len(expected)
        counts={}
        for k in range(1,11):
            pred=rows(p/'trackers'/f'v2_k{k}'/'data'/f'{seq}.txt');assert all(int(row[0]) in annot for row in pred)
            assert all(np.isfinite(row).all() and row[4]>0 and row[5]>0 for row in pred)
            assert len({(int(row[0]),int(row[1])) for row in pred})==len(pred)
            metric=next(r for r in read(p/'metrics.json') if r['tracker']==f'v2_k{k}');assert len(pred)==metric['pred_dets']
            counts[k]=len(pred)
            if k==read(p/(seq+'_order.json'))[0][-1]:assert mask['retained_predictions']==len(pred)
        records.append(dict(sequence=seq,GT_dets=len(gtrows),annotated_frames=len(annot),unknown_frames=len(mask['unannotated_frames']),annotated_empty_frames=len(mask['annotated_empty_frames']),prediction_counts=counts))
    # Independent TrackEval rerun for all k in one representative video per group.
    freeze=read(ROOT/'main_freeze.json')
    for group in ['low','medium','high']:
        seq=next(q for q in s['completed'] if freeze['density_group'][q]==group);p=project_path(s['completed'][seq]);n=read(p/'gt'/seq/'scoring_mask.json')['original_frame_count']
        calculated=evaluate_counts(p/'gt',p/'trackers',{seq:n},[f'v2_k{k}' for k in range(1,11)])
        saved=read(p/'metrics.json')
        for a,b in zip(calculated,saved):
            assert a.keys()==b.keys()
            for k in a:
                if isinstance(a[k],(float,int)):assert np.isclose(a[k],b[k],rtol=0,atol=1e-10),(seq,k,a[k],b[k])
                else:assert a[k]==b[k]
        examples.append(dict(sequence=seq,group=group,conditions=10,exact_metrics_match=True))
    (O/'mask_and_scoring_audit.json').write_text(json.dumps({'passed':True,'sequences':records,'TrackEval_recalculation':examples,'warning':'scoring_mask.json is overwritten for every k by frozen exporter; excluded_predictions and retained_predictions describe only the last k in first-repeat randomized order (checked against saved schedule). Frame sets apply to all k. Individual MOT files were checked separately for all600 conditions.'},indent=2))
    print('PASS 60 frame masks, 600 MOT outputs, GT coordinates and 30 recalculated TrackEval conditions')
if __name__=='__main__':main()
