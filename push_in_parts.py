"""Prepare small commits without changing working files, then upload one at a time.
.venv/bin/python push_in_parts.py --prepare
.venv/bin/python push_in_parts.py
No force push. Original history is retained in a local backup branch.
"""
from pathlib import Path
import argparse, datetime, json, os, subprocess, tempfile
ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'.git/upload-parts-plan.json'
LIMIT=512*1024**2
EXCLUDED='colab/bytetrack_colab.tar.gz'  # duplicate transport package, not experimental data

def git(*args,input=None,env=None):
    return subprocess.check_output(['git',*args],cwd=ROOT,input=input,env=env)
def text(*args):return git(*args).decode().strip()
def tree(ref):
    result={}
    for record in git('ls-tree','-r','-z','-l',ref).split(b'\0'):
        if not record:continue
        meta,name=record.split(b'\t',1);mode,kind,oid,size=meta.split()
        result[name.decode()] = (mode.decode(),oid.decode(),int(size) if size!=b'-' else 0)
    return result

def prepare():
    if PLAN.exists():
        p=json.loads(PLAN.read_text());print('Already prepared:',len(p['commits']),'parts. Original commit:',p['original']);return
    if text('symbolic-ref','--short','HEAD')!='main':raise RuntimeError('Switch to main first')
    if text('status','--porcelain','--untracked-files=no'):raise RuntimeError('Commit or preserve tracked edits before preparing')
    original=text('rev-parse','main');remote=text('rev-parse','origin/main')
    # This is the preserved technical pilot before the single oversized data commit.
    base=text('rev-parse','8526253f3')
    git('merge-base','--is-ancestor',base,original)
    target=tree(original);target.pop(EXCLUDED,None)
    ignore=git('show',original+':.gitignore').decode()
    ignore+='\n# Duplicate Colab transport archive; all experimental inputs/results remain tracked\n'+EXCLUDED+'\n'
    def blob(data):return git('hash-object','-w','--stdin',input=data).decode().strip()
    target['.gitignore']=('100644',blob(ignore.encode()),len(ignore.encode()))
    script=(ROOT/'push_in_parts.py').read_bytes();target['push_in_parts.py']=('100644',blob(script),len(script))
    for path,(_,_,size) in target.items():
        if size>100*1024**2:raise RuntimeError('File exceeds normal GitHub limit: '+path)
    before=tree(base)
    changes=[]
    for path in sorted(before.keys()-target.keys()):changes.append((path,None))
    for path,value in sorted(target.items()):
        if path not in before or value[:2]!=before[path][:2]:changes.append((path,value))
    chunks=[];chunk=[];size=0
    for item in changes:
        amount=item[1][2] if item[1] else 0
        if chunk and size+amount>LIMIT:chunks.append((chunk,size));chunk=[];size=0
        chunk.append(item);size+=amount
    if chunk:chunks.append((chunk,size))
    stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S');backup='backup/main-before-chunked-upload-'+stamp
    git('branch',backup,original)
    # Merge parents preserve both scientific commit IDs and remote README history.
    parent=git('commit-tree',text('rev-parse',base+'^{tree}'),'-p',remote,'-p',base,input=b'Preserve scientific history before chunked data upload\n').decode().strip()
    commits=[{'sha':parent,'files':0,'uncompressed_MiB':0}]
    with tempfile.TemporaryDirectory(dir=ROOT/'.git',prefix='upload-index-') as tmp:
        env=os.environ.copy();env['GIT_INDEX_FILE']=str(Path(tmp)/'index');git('read-tree',base,env=env)
        for number,(items,amount) in enumerate(chunks,1):
            lines=[]
            for path,value in items:
                mode,oid=(value[0],value[1]) if value else ('0','0'*40)
                lines.append((mode+' '+oid+'\t'+path).encode()+b'\0')
            git('update-index','-z','--index-info',input=b''.join(lines),env=env)
            oid=git('write-tree',env=env).decode().strip()
            parent=git('commit-tree',oid,'-p',parent,input=f'Upload project part {number}/{len(chunks)}\n'.encode()).decode().strip()
            commits.append({'sha':parent,'files':len(items),'uncompressed_MiB':round(amount/1024**2,1)})
    assert tree(parent)==target,'Final tree differs from planned project'
    git('branch','upload-in-parts',parent)
    plan={'original':original,'remote_base':remote,'backup_branch':backup,'commits':commits,'final':parent,'excluded_duplicate':EXCLUDED,'gitignore':ignore,'final_tree_verified':True}
    PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print('Prepared',len(commits),'parts; maximum payload',max(c['uncompressed_MiB'] for c in commits),'MiB')
    print('Original main and working files unchanged. All experimental inputs/results retained.')
    for i,c in enumerate(commits,1):print(i,c['sha'][:10],c['files'],'files,',c['uncompressed_MiB'],'MiB')

def upload():
    if not PLAN.exists():prepare()
    plan=json.loads(PLAN.read_text())
    if text('symbolic-ref','--short','HEAD')!='main':raise RuntimeError('Run from main')
    if text('rev-parse','main')==plan['final']:
        print('Local main already points to the split history.');return
    if text('rev-parse','main')!=plan['original'] or text('status','--porcelain','--untracked-files=no'):
        raise RuntimeError('Local main changed after preparation. Nothing uploaded; preserve changes first.')
    allowed={plan['remote_base'],*(c['sha'] for c in plan['commits'])}
    remote=text('ls-remote','origin','refs/heads/main').split()[0]
    if remote not in allowed:raise RuntimeError('GitHub main changed outside this upload; stop to reconcile safely')
    done=0 if remote==plan['remote_base'] else next(i+1 for i,c in enumerate(plan['commits']) if c['sha']==remote)
    for i,part in enumerate(plan['commits']):
        if i<done:continue
        print(f"Uploading part {i+1}/{len(plan['commits'])}: {part['uncompressed_MiB']} MiB",flush=True)
        subprocess.run(['git','push','origin',part['sha']+':refs/heads/main'],cwd=ROOT,check=True)
        actual=text('ls-remote','origin','refs/heads/main').split()[0]
        if actual!=part['sha']:raise RuntimeError('Remote verification failed; stop and inspect before continuing')
    if text('rev-parse','main')!=plan['original'] or text('status','--porcelain','--untracked-files=no'):
        raise RuntimeError('Upload completed; local edits appeared. Local main preserved; manual reconciliation needed.')
    # Soft reset and read-tree leave every working file in place, including the archive.
    git('reset','--soft',plan['final']);git('read-tree',plan['final'])
    (ROOT/'.gitignore').write_text(plan['gitignore'])
    git('branch','--set-upstream-to=origin/main','main')
    print('DONE. All parts verified on GitHub. Local main updated; backup:',plan['backup_branch'],flush=True)
    print('Colab archive remains locally and is ignored. No force push was used.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    prepare() if args.prepare else upload()
