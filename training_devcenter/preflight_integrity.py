"""Read-only integrity gate for explicitly pinned checkpoint/data/environment artifacts."""
import argparse, hashlib, json, re
from importlib import metadata
from pathlib import Path

def audit(root, spec):
    root=Path(root).resolve()
    files=spec.get('files') if isinstance(spec,dict) else None
    packages=spec.get('packages',{}) if isinstance(spec,dict) else None
    if not isinstance(files,dict) or not files or not isinstance(packages,dict):
        return {'passed':False,'checks':[],'reason':'nonempty files mapping and packages mapping required'}
    checks=[]
    for name,want in files.items():
        result={'kind':'file','name':name,'passed':False}
        try:
            if not isinstance(name,str) or not name or Path(name).is_absolute() or '..' in Path(name).parts or not isinstance(want,str) or not re.fullmatch('[a-fA-F0-9]{64}',want):
                raise ValueError('invalid manifest entry')
            path=(root/name).resolve()
            path.relative_to(root)
            if not path.is_file(): raise ValueError('file missing')
            before=path.stat()
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
            after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise ValueError('file changed while hashing')
            result['actual_sha256']=digest.hexdigest()
            result['passed']=result['actual_sha256']==want.lower()
        except (OSError,ValueError,TypeError):
            result['reason']='missing, invalid, changed or outside root'
        checks.append(result)
    for name,want in packages.items():
        result={'kind':'package','name':name,'passed':False}
        try:
            if not isinstance(name,str) or not re.fullmatch('[A-Za-z0-9_.-]+',name) or not isinstance(want,str) or not want:
                raise ValueError('invalid package pin')
            result['actual_version']=metadata.version(name)
            result['passed']=result['actual_version']==want
        except (metadata.PackageNotFoundError,ValueError):
            result['reason']='missing or invalid package pin'
        checks.append(result)
    return {'passed':all(c['passed'] for c in checks),'checks':checks,'scope':'explicit pins only; not a GPU smoke or data-quality gate'}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args()
    with a.manifest.open(encoding='utf-8') as f: spec=json.load(f)
    result=audit(a.root,spec)
    print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 2
if __name__=='__main__':raise SystemExit(main())
