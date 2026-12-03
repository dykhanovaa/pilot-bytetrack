"""Save exact source bytes for every new run, alongside Git provenance."""
from pathlib import Path
import hashlib,json,subprocess,datetime,platform,sys,importlib.metadata
ROOT=Path(__file__).resolve().parent

def capture(out, extra=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    files=list(ROOT.glob('*.py'))+[ROOT/p for p in ['protocol.json','requirements.lock','trackeval_numpy.patch','vendor/TrackEval/UPSTREAM.json']]
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    hashes={}
    for p in sorted(files):
        relative=p.relative_to(ROOT);target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
        content=p.read_bytes();target.write_bytes(content);hashes[str(relative)]=hashlib.sha256(content).hexdigest()
    def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
    data={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'git_commit':git('rev-parse','HEAD'),'source_hashes':hashes,
          'git_status':git('status','--porcelain','--untracked-files=no'),
          'weights_sha256':hashlib.sha256((ROOT/'yolov8n.pt').read_bytes()).hexdigest()}
    data['runtime']={'python':sys.version,'platform':platform.platform(),
        'packages':{name:importlib.metadata.version(name) for name in ['torch','torchvision','ultralytics','numpy','scipy','opencv-python','lapx']}}
    if platform.system()=='Darwin':
        data['runtime']['cpu']=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
        data['runtime']['memory_bytes']=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True))
    if extra:data.update(extra)
    (out/'source_manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    return data
