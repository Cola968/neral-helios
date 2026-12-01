"""CPU-only, dependency-free cache and answer classifier. No model execution."""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


class Store:
    """Immutable content-addressed artifacts, persisted in a local SQLite DB."""
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute('PRAGMA busy_timeout=30000')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS artifacts (namespace TEXT, key TEXT, inputs TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(namespace,key))')
            self.db.execute('CREATE TABLE IF NOT EXISTS timings (stage TEXT NOT NULL, seconds REAL NOT NULL, cache_hit INTEGER NOT NULL)')

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
    def close(self): self.db.close()

    def get(self, namespace, inputs):
        row = self.db.execute('SELECT payload FROM artifacts WHERE namespace=? AND key=?', (namespace,fingerprint(inputs))).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, namespace, inputs, payload):
        if payload is None: raise ValueError('null payload reserved for cache miss')
        key, value = fingerprint(inputs), canonical(payload)
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO artifacts VALUES (?,?,?,?,?)', (namespace,key,canonical(inputs),value,time.time()))
            existing = self.db.execute('SELECT payload FROM artifacts WHERE namespace=? AND key=?', (namespace,key)).fetchone()[0]
            if existing != value: raise ValueError('Conflicting immutable artifact; change input identity explicitly')
        return key

    def missing(self, namespace, jobs):
        seen=set(); result=[]
        for job in jobs:
            key=fingerprint(job)
            if key not in seen and self.get(namespace,job) is None: result.append(job)
            seen.add(key)
        return result

    def record_timing(self, stage, seconds, cache_hit):
        if not isinstance(seconds,(int,float)) or not 0 <= seconds < float('inf'): raise ValueError('Invalid duration')
        with self.db: self.db.execute('INSERT INTO timings VALUES (?,?,?)',(stage,seconds,int(bool(cache_hit))))

    def timings(self):
        return {stage:{'count':count,'seconds':seconds,'cache_hits':hits} for stage,count,seconds,hits in self.db.execute('SELECT stage, COUNT(*), SUM(seconds), SUM(cache_hit) FROM timings GROUP BY stage')}


# Explicit terminal answer only. Never infer the last numeral from reasoning.
MARKER = re.compile(r'^\s*(?:FINAL|Antwort|Final answer|Endergebnis)\s*:\s*(.*?)\s*$', re.I)
INTEGER = re.compile(r'[+-]?\d{1,100}', re.ASCII)
BOX = re.compile(r'\\boxed\{\s*([+-]?\d{1,100})\s*\}', re.ASCII)


def parse_value(text):
    text=text.strip()
    for left,right in [('$$','$$'),('$','$'),(r'\(',r'\)')]:
        if text.startswith(left) and text.endswith(right) and len(text)>len(left)+len(right):
            text=text[len(left):-len(right)].strip(); break
    box=BOX.fullmatch(text)
    if box: text=box.group(1)
    return int(text) if INTEGER.fullmatch(text) else None


def classify_integer(text, finish_reason, gold):
    if finish_reason not in ('stop','eos'): return 'incomplete'
    if not isinstance(text,str) or not text.strip(): return 'unparseable'
    if type(gold) is not int: raise TypeError('gold must be an integer')
    lines=[x.strip() for x in text.splitlines() if x.strip()]
    markers=[MARKER.fullmatch(line) for line in lines]
    explicit=[parse_value(m.group(1)) for m in markers if m]
    if explicit:
        if any(v is None for v in explicit) or len(set(explicit))!=1 or not markers[-1]: return 'unparseable'
        value=explicit[0]
        if any(int(v)!=value for line in lines[:-1] for v in BOX.findall(line)): return 'unparseable'
    elif len(lines)==1:
        value=parse_value(lines[0])
    elif BOX.fullmatch(lines[-1]):
        value=parse_value(lines[-1])
        earlier=[int(v) for line in lines[:-1] for v in BOX.findall(line)]
        if any(v!=value for v in earlier): return 'unparseable'
    else: value=None
    if value is None: return 'unparseable'
    return 'correct' if value==gold else 'incorrect'

# Adapters should supply immutable hashes, not mutable paths or checkpoint names.
REQUIRED = {
    'verification': {'task','reference','verifier','policy','runtime'},
    'embedding': {'task','encoder','preprocessing','runtime'},
    'contamination': {'task','encoder','index','threshold','policy'},
    'answer': {'task','checkpoint','tokenizer','prompt_template','generation','sample','runtime'},
    'baseline': {'checkpoint','tokenizer','generation','tasks','evaluator','tools','prompt_template','runtime'},
    'reference_logprobs': {'checkpoint','tokenizer','pair','tokenization','runtime'},
}

def artifact_inputs(namespace, **fields):
    required=REQUIRED.get(namespace)
    if required is None: raise ValueError('Unknown artifact namespace')
    missing=required-fields.keys()
    if missing or any(fields[k] is None or fields[k]=='' for k in required if k in fields):
        raise ValueError(f'Incomplete artifact identity: {sorted(missing)}')
    # Round-trip isolates the caller's mutable dictionaries and ensures JSON compatibility.
    return json.loads(canonical({'schema':1,**fields}))
