"""Durable per-task evaluation journal; no GPU or process control.
Single evaluator writer; external resource manager remains mandatory.
"""
import json, math, sqlite3, time
from pathlib import Path

REQUIRED={'checkpoint','dataset','tokenizer','prompt_template','generation','evaluator'}
ERRORS={'CUDA_OOM','CUDA_KERNEL','DISK_FULL','DEPENDENCY','CHECKPOINT','NONFINITE','UNKNOWN'}
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def timestamp(v):
    v=time.time() if v is None else v
    if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError('invalid timestamp')
    return v

class Journal:
    def __init__(self,path,config,ids):
        ids=list(ids)
        if not isinstance(config,dict) or not REQUIRED<=config.keys() or any(config[k] is None or config[k]=='' for k in REQUIRED):
            raise ValueError('incomplete evaluation identity')
        if not ids or any(not isinstance(i,str) or not i.strip() for i in ids) or len(set(ids))!=len(ids):
            raise ValueError('unique nonempty task IDs required')
        identity=canonical({'config':config,'ids':ids})
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path,timeout=10)
        try:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            with self.db:
                self.db.execute('CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL, state TEXT NOT NULL, heartbeat REAL, error_code TEXT)')
                self.db.execute('CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, position INTEGER NOT NULL UNIQUE, payload TEXT, correct INTEGER)')
                self.db.execute('BEGIN IMMEDIATE')
                row=self.db.execute('SELECT identity FROM meta WHERE id=1').fetchone()
                if row is None:
                    self.db.execute("INSERT INTO meta VALUES (1,?,'pending',NULL,NULL)",(identity,))
                    self.db.executemany('INSERT INTO tasks(id,position) VALUES (?,?)',[(i,n) for n,i in enumerate(ids)])
                elif row[0]!=identity:raise ValueError('evaluation identity mismatch; use new journal')
        except BaseException:
            self.db.close();raise
    def __enter__(self):return self
    def __exit__(self,*exc):self.db.close()
    def pending(self):
        return [r[0] for r in self.db.execute('SELECT id FROM tasks WHERE payload IS NULL ORDER BY position')]
    def result(self,ident):
        r=self.db.execute('SELECT payload FROM tasks WHERE id=?',(ident,)).fetchone()
        if r is None:raise ValueError('unknown task')
        return json.loads(r[0]) if r[0] is not None else None
    def record(self,ident,payload):
        if not isinstance(payload,dict) or type(payload.get('correct')) is not bool:raise ValueError('explicit correctness required')
        encoded=canonical(payload)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state=self.db.execute('SELECT state FROM meta').fetchone()[0]
            if state not in ('pending','evaluating'):raise ValueError('resume explicitly before recording')
            r=self.db.execute('SELECT payload FROM tasks WHERE id=?',(ident,)).fetchone()
            if r is None:raise ValueError('unknown task')
            if r[0] is not None:
                if r[0]!=encoded:raise ValueError('immutable result conflict')
                return False
            self.db.execute('UPDATE tasks SET payload=?,correct=? WHERE id=?',(encoded,int(payload['correct']),ident))
            return True
    def heartbeat(self,phase,*,now=None):
        if phase!='evaluating':raise ValueError('invalid phase')
        stamp=timestamp(now)
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.db.execute('SELECT state FROM meta').fetchone()[0]=='completed':raise ValueError('completed run is immutable')
            self.db.execute("UPDATE meta SET state='evaluating', heartbeat=?, error_code=NULL",(stamp,))
    def finish(self,state,*,code=None):
        if state not in ('completed','paused','failed') or (state=='failed' and code not in ERRORS) or (state!='failed' and code is not None):
            raise ValueError('invalid terminal state')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            old=self.db.execute('SELECT state FROM meta').fetchone()[0]
            if old=='completed':raise ValueError('completed run is immutable')
            if state=='completed' and self.pending():raise ValueError('unfinished tasks')
            self.db.execute('UPDATE meta SET state=?, heartbeat=?, error_code=?',(state,time.time(),code))
    def summary(self):return _summary(self.db,time.time(),120)

def _summary(db,now,stale_after):
    row=db.execute('SELECT state,heartbeat,error_code FROM meta WHERE id=1').fetchone()
    if row is None:return None
    state,hb,error=row
    total,completed,correct=db.execute('SELECT COUNT(*),COUNT(payload),COALESCE(SUM(correct),0) FROM tasks').fetchone()
    age=max(0,now-hb) if hb is not None else None
    if state=='evaluating':
        state='heartbeat_recent' if age is not None and age<=stale_after else 'heartbeat_stale'
    return {'state':state,'heartbeat_age_seconds':age,'total':total,'completed':completed,'correct':correct,
            'error_code':error if error in ERRORS else None}

def inspect_run(path,*,now=None,stale_after=120):
    """Read only: missing/corrupt journal is unknown; recent heartbeat not proof of process liveness."""
    stamp=timestamp(now)
    if type(stale_after) not in (int,float) or not math.isfinite(stale_after) or stale_after<=0:raise ValueError('invalid stale interval')
    path=Path(path)
    if not path.is_file():return None
    try:
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=1)
        try:
            db.execute('BEGIN')
            return _summary(db,stamp,stale_after)
        finally:db.close()
    except (sqlite3.Error,OSError,ValueError,TypeError):return None
