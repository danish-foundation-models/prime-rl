"""Summarize fresh distillation, paired retention, and actual generation accuracy."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def wilson(hits,n):
    if not n:return None
    z=1.96;p=hits/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-half,center+half]


def summarize(root):
    report={}
    for run in ['smoke','continued']:
        path=root/run;rows=[]
        for f in sorted(path.glob('rank-*.jsonl')):
            for line in f.open():
                if not line.endswith('\n'):break
                rows.append(json.loads(line))
        metrics=defaultdict(list);generation=defaultdict(list);teacher=defaultdict(list)
        for r in rows:
            if r['event']=='validation':
                assert all(math.isfinite(r[k]) for k in ['kl','nll','teacher_nll'])
                metrics[(r['phase'],r['step'],r['length'],r['kind'],r['bucket'])].append(r)
                # Calibration subsets use different sampled positions, so only
                # compare full initial/final validation teacher values.
                if r.get('panel','full')=='full' and (r['phase']=='initial' or (r['phase']=='kl' and r['step']>0)):
                    teacher[(r['group'],r['length'],r['bucket'])].append(r['teacher_nll'])
            elif r['event']=='generation':
                generation[(r['phase'],r['step'],r['model'],r['length'],'all')].append(r)
                generation[(r['phase'],r['step'],r['model'],r['length'],r['variant'])].append(r)
        validation=[]
        for key,v in sorted(metrics.items()):
            validation.append(dict(zip(['phase','step','length','kind','bucket'],key))|{'examples':len(v)}|{k:sum(r[k] for r in v)/len(v) for k in ['kl','nll','teacher_nll']})
        recall=[]
        for key,v in sorted(generation.items()):
            hits=sum(r['exact_match'] for r in v);n=len(v)
            recall.append(dict(zip(['phase','step','model','length','variant'],key))|dict(correct=hits,total=n,accuracy=hits/n,wilson95=wilson(hits,n)))
        before={(r['group'],r['length'],r['bucket']):r for r in rows if r['event']=='validation' and r['phase']=='align'}
        after={(r['group'],r['length'],r['bucket']):r for r in rows if r['event']=='validation' and r['phase']=='kl' and r['step']==0}
        common=before.keys()&after.keys()
        report[run]=dict(complete=(path/'COMPLETE').exists(),steps={p:len({r['step'] for r in rows if r['event']=='train' and r['phase']==p}) for p in ['align','kl']},teacher_max_nll_drift=max((max(v)-min(v) for v in teacher.values()),default=None),reload_cases=len(common),reload_max_delta=max((abs(before[k][m]-after[k][m]) for k in common for m in ['kl','nll']),default=None),validation=validation,generation=recall)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();text=json.dumps(summarize(a.root),indent=2)+'\n'
    if a.output:a.output.write_text(text)
    print(text)
