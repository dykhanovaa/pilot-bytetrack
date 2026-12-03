"""Boundary regression tests, no neural detector or downloaded images required."""
from pathlib import Path
import argparse,importlib.util,json
from skip_aware import SkipAware, boxes, state, stock
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('legacy_skip',ROOT/'reproducibility/legacy_v1/skip_aware.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)

def sequence(factory,k,gap):
    assert gap%k==0,'Return must be on the fixed detector schedule'
    tr=factory();rows=[];returned=1+gap
    for f in range(1,returned+k+1):
        observed=(f-1)%k==0
        det=boxes([[20,20,60,60,.9,0]] if f==1 or f>=returned else [])
        if hasattr(tr,'step'):out=tr.step(det if observed else None,observed=observed)
        else:out=tr.update(det)
        assert tr.frame_id==f
        rows.append(dict(frame=f,observed=observed,input=det.data.tolist() if observed else None,
            output=out.tolist(),tracks=state(tr)))
    return rows

def run(out):
    out.mkdir(parents=True,exist_ok=True);summary=[]
    for k,gap in [(1,25),(1,26),(2,24),(2,26),(5,25),(5,30)]:
        logs={name:sequence(factory,k,gap) for name,factory in [('upstream',stock),('v1',legacy.SkipAware),('v2',SkipAware)]}
        ret=gap+1
        for name,log in logs.items():(out/f'boundary_{name}_k{k}_gap{gap}.json').write_text(json.dumps(log,indent=2)+'\n')
        new=logs['v2'];at_return=new[ret-1];ids=[int(r[4]) for r in at_return['output']]
        if gap<=25:
            assert ids==[1],(k,gap,ids)
        else:
            assert 1 not in ids,(k,gap,ids)
            assert all(t['id']!=1 for t in at_return['tracks'] if t['state']!='removed')
            later_ids=[int(r[4]) for r in new[-1]['output']]
            assert later_ids and 1 not in later_ids,(k,gap,later_ids)
        summary.append(dict(k=k,last_observed=1,return_frame=ret,age=gap,
            upstream_return_ids=[int(r[4]) for r in logs['upstream'][ret-1]['output']],
            v1_return_ids=[int(r[4]) for r in logs['v1'][ret-1]['output']],
            v2_return_ids=ids,v2_after_confirmation_ids=[int(r[4]) for r in new[-1]['output']],
            passed=True))
    # Upstream k1 preserves the overdue ID; v2 deliberately rejects that match.
    assert summary[1]['upstream_return_ids']==[1] and summary[1]['v2_return_ids']==[]
    # The precise k2 error reported in review is reproduced in v1, removed in v2.
    assert summary[3]['v1_return_ids']==[1] and summary[3]['v2_return_ids']==[]
    (out/'boundary_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PASS 6 boundary cases; exact 25/26 rule; intentional k1 boundary difference')
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'evidence/revision_review/boundaries');a=p.parse_args();run(a.out)
