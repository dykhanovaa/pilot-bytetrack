"""Create a main-series freeze only from committed scientific source files."""
from pathlib import Path
import json,hashlib,subprocess
ROOT=Path(__file__).resolve().parent
FILES=['skip_aware.py','scoring.py','pilot.py','main_series.py','provenance.py','download_sequence.py',
       'protocol.json','requirements.lock','trackeval_numpy.patch','vendor/TrackEval/UPSTREAM.json']

def freeze():
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    hashes={}
    for name in FILES:
        current=(ROOT/name).read_bytes()
        committed=subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+name])
        if current!=committed:raise RuntimeError('Commit the scientific change first: '+name)
        hashes[name]=hashlib.sha256(current).hexdigest()
    manifest=json.loads((ROOT/'evidence/main_manifest.json').read_text())
    assert len(manifest['rows'])==60
    info={'source_commit':commit,'source_hashes':hashes,
        'weights_sha256':hashlib.sha256((ROOT/'yolov8n.pt').read_bytes()).hexdigest(),
        'annotation_sha256':{r['sequence']:r['annotation_sha256'] for r in manifest['rows']},
        'density_group':{r['sequence']:r['density_group'] for r in manifest['rows']},
        'manifest_sha256':hashlib.sha256((ROOT/'evidence/main_manifest.json').read_bytes()).hexdigest(),
        'thresholds':'H1 10/10 pp, H2 3 pp, HOTA tolerance 5 pp; unchanged',
        'technical_train_exposure':'MVI_39811 full video used solely for mask validation before freeze; not used for parameter or hypothesis-threshold selection.'}
    (ROOT/'main_freeze.json').write_text(json.dumps(info,indent=2)+'\n')
    print('FROZEN MAIN SOURCE',commit)
if __name__=='__main__':freeze()
