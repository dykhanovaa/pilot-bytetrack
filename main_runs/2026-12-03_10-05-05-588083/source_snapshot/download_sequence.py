"""Download one complete, pinned UA-DETRAC image sequence, including unlabeled frames."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json
from fetch_data import get,REPO,BASE,ROOT
REVISION='47b78997538030f06a3013d2a119bdfda025982f'

def download(seq):
    if not seq.startswith('MVI_') or not seq[4:].isdigit():raise ValueError(seq)
    path=f'{BASE}/DETRAC-Images/DETRAC-Images/{seq}'
    url=f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{path}'
    listing=[]
    while url:
        response=get(url);listing.extend(response.json());url=response.links.get('next',{}).get('url')
    images=sorted((x for x in listing if x['type']=='file' and x['path'].endswith('.jpg')),key=lambda x:x['path'])
    if not images:raise RuntimeError('No sequence images: '+seq)
    numbers=[int(Path(x['path']).stem.replace('img','')) for x in images]
    if numbers!=list(range(1,max(numbers)+1)):raise RuntimeError('Non-contiguous image timeline: '+seq)
    def fetch(row):
        dst=ROOT/'data/images'/seq/Path(row['path']).name;dst.parent.mkdir(parents=True,exist_ok=True)
        link=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{row["path"]}'
        if not dst.exists() or dst.stat().st_size!=row['size']:
            data=get(link).content
            if len(data)!=row['size']:raise RuntimeError('Size mismatch '+str(dst))
            dst.write_bytes(data)
        return {'frame':int(dst.stem.replace('img','')),'file':str(dst.relative_to(ROOT)),
                'bytes':dst.stat().st_size,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'url':link}
    rows=[]
    with ThreadPoolExecutor(max_workers=10) as ex:
        for n,row in enumerate(ex.map(fetch,images),1):
            rows.append(row)
            if n%100==0:print(seq,n,'/',len(images),flush=True)
    dest=ROOT/'data/sequence_manifests';dest.mkdir(exist_ok=True)
    manifest={'sequence':seq,'revision':REVISION,'frame_count':len(rows),'files':rows}
    (dest/(seq+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    print('COMPLETE',seq,len(rows),flush=True)
    return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sequence');a=p.parse_args();download(a.sequence)
