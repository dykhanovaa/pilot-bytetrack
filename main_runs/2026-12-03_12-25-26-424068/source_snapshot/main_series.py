"""Frozen v2 main-series runner. Prepare downloads separately from timing.

.venv/bin/python main_series.py prepare --sequence MVI_39811
.venv/bin/python main_series.py run --sequence MVI_39811
Omit --sequence to use all 60 pinned train sequences.
"""
from pathlib import Path
import argparse,datetime,json,hashlib,time,csv,subprocess,random
import numpy as np,cv2,torch
from ultralytics import YOLO
from pilot import ROOT,annotation,boxes,clip,valid
from skip_aware import SkipAware
from scoring import export_scored,evaluate_counts
from download_sequence import download
from provenance import capture

FREEZE=ROOT/'main_freeze.json'

def frozen():
    info=json.loads(FREEZE.read_text())
    for name,expected in info['source_hashes'].items():
        data=(ROOT/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:raise RuntimeError('Frozen source changed: '+name)
        committed=subprocess.check_output(['git','-C',str(ROOT),'show',info['source_commit']+':'+name])
        if hashlib.sha256(committed).hexdigest()!=expected:raise RuntimeError('Commit/file mismatch: '+name)
    if hashlib.sha256((ROOT/'evidence/main_manifest.json').read_bytes()).hexdigest()!=info['manifest_sha256']:
        raise RuntimeError('Frozen main data manifest changed')
    if hashlib.sha256((ROOT/'yolov8n.pt').read_bytes()).hexdigest()!=info['weights_sha256']:
        raise RuntimeError('Weights changed')
    return info

def selected(names):
    manifest=json.loads((ROOT/'evidence/main_manifest.json').read_text());seqs=[r['sequence'] for r in manifest['rows']]
    if len(seqs)!=60:raise RuntimeError('Expected 60 sequences')
    if names and not set(names)<=set(seqs):raise ValueError('Sequence outside frozen train set')
    return [s for s in seqs if not names or s in names]

def verify_images(seq):
    p=ROOT/'data/sequence_manifests'/(seq+'.json')
    info=json.loads(p.read_text())
    for row in info['files']:
        path=ROOT/row['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise RuntimeError('Image changed: '+str(path))
    return info['frame_count']

def process(model,seq,length,k,regions):
    tracker=SkipAware();pred={};stage={'read_decode':0.,'detector_preprocess_nms':0.,'tracker_and_output':0.}
    begin=time.perf_counter()
    for frame in range(1,length+1):
        start=time.perf_counter()
        image=cv2.imread(str(ROOT/'data/images'/seq/f'img{frame:05}.jpg'))
        if image is None or image.shape[:2]!=(540,960):raise RuntimeError('Invalid image')
        stage['read_decode']+=time.perf_counter()-start
        observed=(frame-1)%k==0;rows=[]
        if observed:
            start=time.perf_counter()
            result=model.predict(image,imgsz=640,rect=False,conf=.1,iou=.7,max_det=300,
                agnostic_nms=True,classes=[2,5,7],augment=False,device='cpu',half=False,verbose=False)[0]
            for row in result.boxes.cpu().numpy().data:
                b=clip(row[:4])
                if valid(b,regions):rows.append([*b,float(row[4]),0])
            stage['detector_preprocess_nms']+=time.perf_counter()-start
        start=time.perf_counter()
        result=tracker.step(boxes(rows) if observed else None,observed=observed)
        if tracker.frame_id!=frame:raise RuntimeError('Clock changed')
        outputs=[]
        for row in result:
            row=row.copy();row[:4]=clip(row[:4])
            if valid(row[:4],regions):outputs.append(row.tolist())
        pred[frame]=outputs
        stage['tracker_and_output']+=time.perf_counter()-start
    elapsed=time.perf_counter()-begin
    return pred,dict(total_seconds=elapsed,frame_ms=1000*elapsed/length,effective_fps=length/elapsed,
                     detector_calls=len(range(1,length+1,k)),**stage)

def run(names):
    torch.set_num_threads(4)
    info=frozen();seqs=selected(names)
    # Preparation MUST be completed first: no background downloads during timing.
    lengths={seq:verify_images(seq) for seq in seqs}
    out=ROOT/'main_runs'/datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f');out.mkdir(parents=True)
    capture(out,{'purpose':'main series v2','frozen_source_commit':info['source_commit'],
        'selected_sequences':seqs,'complete_design':len(seqs)==60,'intervals':list(range(1,11)),'timing_repeats':5})
    (out/'main_freeze.json').write_bytes(FREEZE.read_bytes())
    torch.set_num_threads(4);model=YOLO(str(ROOT/'yolov8n.pt'))
    kwargs=dict(imgsz=640,rect=False,conf=.1,iou=.7,max_det=300,agnostic_nms=True,
                classes=[2,5,7],augment=False,device='cpu',half=False,verbose=False)
    for _ in range(100):model.predict(np.zeros((540,960,3),np.uint8),**kwargs)
    warm=SkipAware()
    for _ in range(100):warm.step(boxes(),observed=True)
    all_metrics=[];timings=[]
    for seq in seqs:
        regions,gt,_,_=annotation(ROOT/'data/annotations'/(seq+'.xml'))
        if hashlib.sha256((ROOT/'data/annotations'/(seq+'.xml')).read_bytes()).hexdigest()!=info['annotation_sha256'][seq]:
            raise RuntimeError('Annotation changed: '+seq)
        length=lengths[seq]
        # Same seeded schedule across resumptions, one random k order per repeat.
        rng=random.Random(2026+int(seq[4:]));first={};orders=[]
        for repeat in range(1,6):
            order=list(range(1,11));rng.shuffle(order);orders.append(order)
            for k in order:
                pred,timing=process(model,seq,length,k,regions)
                timings.append(dict(sequence=seq,k=k,repeat=repeat,**timing))
                # File writes and scoring are outside measured process().
                if repeat==1:
                    first[k]=pred
                    export_scored(out/'gt',out/'trackers'/f'v2_k{k}',seq,gt,pred,length)
                elif pred!=first[k]:raise RuntimeError(f'Non-repeatable predictions: {seq}, k={k}, repeat={repeat}')
                (out/'timings.json').write_text(json.dumps(timings,indent=2)+'\n')
                print(seq,'repeat',repeat,'k',k,'seconds',round(timing['total_seconds'],3),flush=True)
        rows=evaluate_counts(out/'gt',out/'trackers',{seq:length},[f'v2_k{k}' for k in range(1,11)])
        all_metrics.extend(rows)
        (out/'metrics.json').write_text(json.dumps(all_metrics,indent=2)+'\n')
        with (out/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=all_metrics[0]);writer.writeheader();writer.writerows(all_metrics)
        (out/(seq+'_order.json')).write_text(json.dumps(orders)+'\n')
    print('COMPLETE',len(seqs),'sequences;',len(all_metrics),'quality conditions;',len(timings),'timing runs;',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--sequence',action='append');args=parser.parse_args()
    if args.action=='prepare':
        for seq in selected(args.sequence):download(seq)
    else:run(args.sequence)
