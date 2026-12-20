import json, glob, os, hashlib
for p in sorted(glob.glob('results/*__*.jsonl')):
    pairs={}
    for l in open(p):
        r=json.loads(l)
        if r.get('split')=='test': pairs[r['idx']]=r.get('truth')
    if len(pairs)<1000: continue
    h=hashlib.md5(str(sorted(pairs.items())).encode()).hexdigest()[:12]
    print(f'{os.path.basename(p):55s} flows {len(pairs)}  id+label hash {h}')
