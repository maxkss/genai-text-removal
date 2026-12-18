"""Resumable sequential full study; GPU visibility must be set by the caller."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
STATUS=Path('runs/full_pipeline.json')

def write(**kwargs):
    tmp=STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(pid=os.getpid(),updated_at=time.time(),**kwargs),indent=2)); tmp.replace(STATUS)


def run_command(args,log):
    with Path(log).open('a') as f:
        result=subprocess.run([sys.executable,*args],stdout=f,stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError(f'Command failed ({result.returncode}): {args}; log={log}')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','GPU-9c874d13-58de-cee1-a4d2-1dd5e9424425'):
        raise ValueError('This study is authorized for physical GPU 0 only')
    observed=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if observed!='GPU-9c874d13-58de-cee1-a4d2-1dd5e9424425': raise RuntimeError('Physical GPU mapping changed')
    os.environ['TORCH_HOME']=str(ROOT/'.cache/torch')
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
    Path('runs').mkdir(exist_ok=True); Path('results/full').mkdir(parents=True,exist_ok=True)
    write(status='running',stage='training',completed=[])
    completed=[]; checkpoints=[]
    for seed in [42,43,44]:
        for condition in ['l1','gan']:
            name=f'full_{condition}_{seed}'; cfg_path=Path(f'configs/{name}.json')
            cfg=json.loads(cfg_path.read_text()); out=Path(cfg['out']); state=out/'status.json'
            done=state.exists() and json.loads(state.read_text())['status']=='completed'
            if done:
                previous=json.loads((out/'config.json').read_text())
                if any(previous.get(k)!=v for k,v in cfg.items()): raise ValueError(f'Stale completed config: {name}')
            else:
                write(status='running',stage='training',active=name,completed=completed)
                args=['scripts/cuda_entry.py','text_removal.train','--config',str(cfg_path)]
                if (out/'last.pt').exists(): args+=['--resume',str(out/'last.pt')]
                run_command(args,Path('runs')/(name+'.log'))
            completed.append(name); checkpoints.append(str(out/'best.pt'))
            print('Completed',name,flush=True)
    # Freeze model selection using validation-only best checkpoints before any test inference.
    frozen={path:hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in checkpoints}
    freeze=Path('results/full/frozen_selection.json')
    if freeze.exists() and json.loads(freeze.read_text())['checkpoints']!=frozen:
        raise RuntimeError('Already evaluated a different frozen selection; use a separate study')
    freeze.write_text(json.dumps(dict(checkpoints=frozen,selection='lowest validation masked MAE per seed/condition',
        test_used_for_selection=False,config_frozen=True),indent=2))
    for split in ['val','test']:
        write(status='running',stage=f'evaluation_{split}',completed=completed)
        run_command(['scripts/cuda_entry.py','text_removal.evaluate','--data','data/full','--checkpoints',*checkpoints,
                     '--out',f'results/full/{split}','--split',split,'--lpips'],f'runs/full_evaluation_{split}.log')
    run_command(['scripts/report_full.py'],'runs/full_report.log')
    run_command(['scripts/failure_diagnostics.py'],'runs/failure_diagnostics.log')
    write(status='completed',stage='finished',completed=completed)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        write(status='failed',error=str(exc)); raise
