"""Opt-in sanitized telemetry to a dedicated PRIVATE GitHub issue; no raw logs."""
import argparse, json, re, subprocess, time
from pathlib import Path
from monitor import collect, safe_export

TITLE='NERAL live telemetry (sanitized)'
def gh(args, body=None):
    cmd=['gh','api',*args]
    if body is not None: cmd+=['--input','-']
    p=subprocess.run(cmd,input=json.dumps(body) if body is not None else None,
                     capture_output=True,text=True,timeout=20,check=True)
    return json.loads(p.stdout)

def publish(repo,issue,snapshot):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',repo) or type(issue) is not int or issue<1:
        raise ValueError('owner/repo and positive issue number required')
    prefix='repos/'+repo
    metadata=gh([prefix])
    if metadata.get('private') is not True or metadata.get('visibility')!='private':
        raise PermissionError('Refusing non-private or unknown repository')
    endpoint=prefix+'/issues/'+str(issue)
    current=gh([endpoint])
    if current.get('title')!=TITLE or current.get('state')!='open' or 'pull_request' in current:
        raise PermissionError('Dedicated open telemetry issue required')
    body='Sanitized NERAL telemetry. Not a proof that training is running.\n\n'+json.dumps(snapshot,ensure_ascii=False,indent=2,allow_nan=False)
    return gh(['-X','PATCH',endpoint],{'body':body})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--repo',required=True)
    p.add_argument('--issue',type=int,required=True)
    p.add_argument('--interval',type=int,default=60)
    p.add_argument('--once',action='store_true')
    p.add_argument('--no-gpu',action='store_true')
    p.add_argument('--consent-share-metrics',action='store_true',required=True)
    a=p.parse_args()
    if a.interval<60 or not a.run_dir.is_dir(): p.error('interval >=60 and existing run directory required')
    while True:
        try:
            snapshot=safe_export(collect(a.run_dir,gpu=not a.no_gpu))
            # Keep issue body bounded; most recent numeric data only.
            snapshot['history']=snapshot['history'][-25:]
            publish(a.repo,a.issue,snapshot)
            print('Sanitized snapshot published',flush=True)
        except (PermissionError,ValueError):
            print('Relay stopped: target or data validation failed',flush=True);return 2
        except (OSError,subprocess.SubprocessError):
            print('Relay failed: check gh auth/network; no training changes',flush=True)
            if a.once:return 2
        if a.once:return 0
        time.sleep(a.interval)
if __name__=='__main__':raise SystemExit(main())
