"""Remove machine-specific prefixes from saved logs and non-scientific snapshots.
Original digests are recorded; numerical results and frozen scientific files stay intact.
"""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parent
EXCLUDED={'.git','.venv','venv','env','__pycache__','vendor','node_modules'}
TEXT={'.py','.log','.json','.md','.txt','.csv','.html','.ipynb','.yaml','.yml','.toml','.sh'}
def digest(data):return hashlib.sha256(data).hexdigest()
def main():
    frozen=json.loads((ROOT/'main_freeze.json').read_text())['source_hashes'];changes=[];manifests=[]
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if p==Path(__file__).resolve() or any(part in EXCLUDED for part in rel.parts) or not p.is_file() or p.suffix not in TEXT:continue
        raw=p.read_bytes()
        if b'/Users/' not in raw and b'/var/folders/' not in raw:continue
        try:text=raw.decode('utf-8')
        except UnicodeDecodeError:continue
        if p.name=='update_documents.py' and 'source_snapshot' in p.parts:
            text=re.sub(r"source='/Users/[^\n]*'", "source=ROOT/'documents'/'Исходное введение.docx'",text)
        text=re.sub(r'/Users/[^\r\n]*?/bytetrack_pilot(?=/|[\s\x27\x22\\]|$)','bytetrack_pilot',text)
        if text.encode()==raw:continue
        if rel.as_posix() in frozen:raise RuntimeError('Refusing to alter frozen scientific source: '+str(rel))
        p.write_text(text)
        changes.append({'file':rel.as_posix(),'original_sha256':digest(raw),'sanitized_sha256':digest(p.read_bytes())})
        if 'source_snapshot' in rel.parts:
            i=rel.parts.index('source_snapshot');manifest=ROOT.joinpath(*rel.parts[:i])/'source_manifest.json'
            if manifest.exists():
                d=json.loads(manifest.read_text());name=Path(*rel.parts[i+1:]).as_posix()
                if name in d.get('source_hashes',{}):
                    assert d['source_hashes'][name]==digest(raw),(manifest,name)
                    d.setdefault('path_sanitization',{'note':'Machine-specific paths removed after experiment. Original digests retained below; source_hashes describe distributed sanitized snapshots. Frozen scientific sources unchanged.','original_source_hashes':{}})['original_source_hashes'][name]=digest(raw)
                    d['source_hashes'][name]=digest(p.read_bytes());manifest.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');manifests.append(str(manifest.relative_to(ROOT)))
    output=ROOT/'evidence/path_sanitization.json'
    old=json.loads(output.read_text()) if output.exists() else {'changes':[],'updated_manifests':[]}
    old['changes'].extend(changes);old['updated_manifests']=sorted(set(old['updated_manifests']+manifests))
    old['note']='Portable path cleanup only. Metrics, images, annotations, detector weights and frozen scientific source bytes are unchanged. Git history and binary archives are not rewritten.'
    output.write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n')
    print('Sanitized text files:',len(changes),'Updated snapshot manifests:',len(manifests))
if __name__=='__main__':main()
