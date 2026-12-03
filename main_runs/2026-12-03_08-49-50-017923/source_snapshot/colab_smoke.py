"""GPU transfer pilot only. Does not mix Mac timings into cloud results."""
from pathlib import Path
import json, hashlib, subprocess, time, os
import numpy as np
import torch
from ultralytics import YOLO
import main_series as original
from pilot import annotation
from scoring import export_scored, evaluate_counts

original.frozen()
assert torch.cuda.is_available(), 'Select a GPU runtime in Colab'
torch.set_num_threads(4)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
seq='MVI_39811'
length=original.verify_images(seq)
regions,gt,_,_=annotation(original.ROOT/'data/annotations'/f'{seq}.xml')
out=Path(os.environ['COLAB_OUTPUT'])/time.strftime('%Y-%m-%d_%H-%M-%S')
out.mkdir(parents=True)
# Explicit derived process; original scientific files remain unchanged.
import inspect
source=inspect.getsource(original.process)
assert source.count("device='cpu'")==1
source=source.replace("device='cpu'","device='cuda:0'").replace('time.perf_counter()', 'gpu_clock()')
def gpu_clock():
    torch.cuda.synchronize()
    return time.perf_counter()
namespace=dict(vars(original),gpu_clock=gpu_clock)
exec(compile(source,'<colab_gpu_process>','exec'),namespace)
(out/'gpu_process.py').write_text(source)
model=YOLO(str(original.ROOT/'yolov8n.pt'))
kwargs=dict(imgsz=640,rect=False,conf=.1,iou=.7,max_det=300,agnostic_nms=True,classes=[2,5,7],augment=False,device='cuda:0',half=False,verbose=False)
for _ in range(100):model.predict(np.zeros((540,960,3),np.uint8),**kwargs)
from skip_aware import SkipAware
from pilot import boxes
warm=SkipAware()
for _ in range(100):warm.step(boxes(),observed=True)
timings=[]
for k in range(1,11):
    pred,timing=namespace['process'](model,seq,length,k,regions)
    export_scored(out/'gt',out/'trackers'/f'gpu_k{k}',seq,gt,pred,length)
    timings.append(dict(sequence=seq,k=k,**timing))
    (out/'timings.json').write_text(json.dumps(timings,indent=2))
    print('GPU',seq,'k=',k,'seconds=',round(timing['total_seconds'],2),flush=True)
metrics=evaluate_counts(out/'gt',out/'trackers',{seq:length},[f'gpu_k{k}' for k in range(1,11)])
(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
from provenance import capture
capture(out,{'purpose':'Colab GPU transfer pilot, not main series','gpu':torch.cuda.get_device_name(0),
 'cuda':torch.version.cuda,'gpu_process_sha256':hashlib.sha256(source.encode()).hexdigest(),
 'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True),
 'timing_note':'CUDA synchronized clock; cloud timings separate from Mac; one repeat only'})
print('DONE:',out,flush=True)
