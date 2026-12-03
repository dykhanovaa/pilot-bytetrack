"""Replay saved v1 detections with exact archived v1 and current v2 trackers."""
from pathlib import Path
import importlib.util,json,hashlib
from pilot import ROOT,boxes,stock,clip,valid,annotation,write_mot,evaluate
from skip_aware import SkipAware
from provenance import capture

BASE=ROOT/'runs/2026-11-23_11-39-47-213800'
OUT=ROOT/'evidence/revision_review/cached_replay'

def main():
    saved=json.loads((BASE/'passport.json').read_text());archive=ROOT/'reproducibility/legacy_v1'
    for name,expected in saved['source_hashes'].items():
        assert hashlib.sha256((archive/name).read_bytes()).hexdigest()==expected,(name,expected)
    spec=importlib.util.spec_from_file_location('legacy_for_replay',archive/'skip_aware.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    summary={};original=json.loads((BASE/'metrics_full_frames.json').read_text())
    for version,factory in [('v1',old.SkipAware),('v2',SkipAware)]:
        gtroot=OUT/version/'gt';trroot=OUT/version/'trackers';lengths={}
        names=[f'{mode}_k{k}' for mode in ['stock','adapted','observed_only'] for k in range(1,11)]
        for seq in ['MVI_39031','MVI_39051','MVI_39211']:
            regions,frames,_,_=annotation(ROOT/'data/annotations'/(seq+'.xml'))
            lengths[seq]=120;write_mot(gtroot/seq/'gt/gt.txt',{f:frames[f] for f in range(1,121)},True)
            cache=json.loads((BASE/f'detections_{seq}.json').read_text())
            for mode in ['stock','adapted','observed_only']:
                for k in range(1,11):
                    tr=stock() if mode=='stock' else factory();pred={}
                    for f in range(1,121):
                        observed=(f-1)%k==0
                        inp=boxes([r[:5]+[0] for r in cache[str(f)]] if observed else [])
                        result=tr.update(inp) if mode=='stock' else tr.step(inp if observed else None,observed=observed)
                        pred[f]=[]
                        if mode=='observed_only' and not observed:continue
                        for r in result:
                            row=r.copy();row[:4]=clip(row[:4])
                            if valid(row[:4],regions):pred[f].append(row.tolist())
                    write_mot(trroot/f'{mode}_k{k}'/'data'/(seq+'.txt'),pred)
        result=evaluate(gtroot,trroot,lengths,names)
        mismatches=[]
        for row,expected in zip(result,original):
            if row!=expected:mismatches.append({'new':row,'saved':expected})
        assert len(result)==len(original)==90
        assert not mismatches,(version,mismatches[:1])
        # Stronger: compare serialized MOT outputs for every mode, k and sequence.
        for name in names:
            for seq in lengths:
                assert (trroot/name/'data'/(seq+'.txt')).read_bytes()==(BASE/'mot/trackers'/name/'data'/(seq+'.txt')).read_bytes(),(version,name,seq)
        summary[version]={'metric_rows':90,'exact_metric_match':True,'exact_mot_file_match':True}
        print('PASS',version,'90 metrics and 90 MOT files match saved v1 outputs',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    summary['k1_scope']='Output equality on these three clips and ordinary synthetic scenarios. Deliberate difference from upstream at overdue reactivation (>25 original frames); internal removal bookkeeping need not match.'
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    capture(OUT,{'purpose':'cached regression and exact legacy-source verification','saved_run':str(BASE.relative_to(ROOT))})
if __name__=='__main__':main()
