"""Resumable orchestration of the frozen main-series runner; no scientific changes."""
from pathlib import Path
import argparse, csv, datetime, fcntl, json, os, shutil, subprocess, sys, time
ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / '.venv/bin/python'

def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def on_ac():
    return 'AC Power' in subprocess.check_output(['pmset', '-g', 'batt'], text=True)

def execute(batch):
    from main_series import frozen, selected, verify_images
    frozen()
    seqs = selected(None)
    batch.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / 'main_batch.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = batch / 'status.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        'created': datetime.datetime.now().isoformat(), 'completed': {}, 'invalid_attempts': [],
        'design': {'videos': 60, 'intervals': list(range(1,11)), 'timing_repeats': 5}}
    def status(phase, **kw):
        state.update(phase=phase, updated=datetime.datetime.now().isoformat(), **kw)
        atomic(state_path, state)
    def child(args, log, measured=False):
        with log.open('a') as stream:
            proc = subprocess.Popen([str(PYTHON), '-u', *args], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                time.sleep(10)
                if measured and not on_ac():
                    proc.terminate()
                    try: proc.wait(timeout=20)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                    return 'power_interrupted'
            if proc.returncode:
                raise RuntimeError(f'Command failed ({proc.returncode}); see {log}')
        return 'ok'
    try:
        for seq in seqs:
            if seq in state['completed']:
                saved = Path(state['completed'][seq])
                if len(json.loads((saved/'metrics.json').read_text())) != 10 or len(json.loads((saved/'timings.json').read_text())) != 50:
                    raise RuntimeError('Incomplete saved result: '+seq)
                continue
            status('preparing_data', sequence=seq)
            if not (ROOT/'data/sequence_manifests'/f'{seq}.json').exists():
                for attempt in range(3):
                    try:
                        child(['download_sequence.py', seq], batch/f'{seq}_download.log')
                        break
                    except RuntimeError:
                        if attempt == 2: raise
                        time.sleep(30)
            verify_images(seq)
            while True:
                while not on_ac():
                    status('waiting_for_ac_power', sequence=seq)
                    time.sleep(20)
                if shutil.disk_usage(ROOT).free < 5*1024**3:
                    raise RuntimeError('Less than 5 GiB free disk space')
                frozen()
                before = set((ROOT/'main_runs').glob('*')) if (ROOT/'main_runs').exists() else set()
                status('measuring', sequence=seq)
                result = child(['main_series.py', 'run', '--sequence', seq], batch/f'{seq}_run.log', measured=True)
                created = set((ROOT/'main_runs').glob('*')) - before
                if len(created) != 1: raise RuntimeError('Expected exactly one new run directory')
                out = created.pop()
                if result == 'power_interrupted':
                    state['invalid_attempts'].append({'sequence':seq,'path':str(out),'reason':'AC power disconnected'})
                    status('waiting_for_ac_power', sequence=seq)
                    continue
                if len(json.loads((out/'metrics.json').read_text())) != 10 or len(json.loads((out/'timings.json').read_text())) != 50:
                    raise RuntimeError('Incomplete output: '+str(out))
                state['completed'][seq] = str(out)
                status('sequence_complete', sequence=seq)
                break
        metrics, timings = [], []
        for seq in seqs:
            out = Path(state['completed'][seq])
            metrics.extend(json.loads((out/'metrics.json').read_text()))
            timings.extend(json.loads((out/'timings.json').read_text()))
        assert len(metrics) == 600 and len(timings) == 3000
        for name, rows in [('metrics',metrics), ('timings',timings)]:
            atomic(batch/f'{name}.json', rows)
            with (batch/f'{name}.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        status('complete', complete_design=True)
    except BaseException as exc:
        status('stopped_with_error', error=repr(exc))
        raise

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,required=True)
    execute(parser.parse_args().batch.resolve())
