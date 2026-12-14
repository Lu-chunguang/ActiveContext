"""Recover ActiveContext's gate trajectory from the archived checkpoints.

Run from the repository with python diagnostics/gate.py. Only use trusted local weights.
Events are assigned for descriptive analysis AFTER we have recovered the predictions.
"""
from pathlib import Path
import sys, csv, gzip
import numpy as np
ROOT=Path(__file__).resolve().parent
B=ROOT.parent/'benchmark'
sys.path.insert(0,str(B))
import train
from data import windows
from freeze import members,check
import torch

def get_rows():
    check()
    with np.load(B/'fresh/irregular.npz') as a:
        d=dict(a.items())
    x,y,unused=windows(d)
    with torch.inference_mode():
        Ys,Gs,_=zip(*(m(torch.as_tensor(x,dtype=torch.float32)) for m in members("AC")))
    yh=np.mean([u.numpy() for u in Ys],axis=0)
    gate=np.mean([u.numpy() for u in Gs],axis=0)
    with gzip.open(B/'results/irregular_pred.csv.gz','rt') as f:
        pre=list(csv.DictReader(f))
    np.testing.assert_allclose(yh,[float(r['AC']) for r in pre],rtol=2e-6,atol=2e-6)
    absolute=np.abs(yh-y)
    passive=np.abs(np.array([float(r['PassiveGRU']) for r in pre])-y)
    entries=[]
    for label in ('loss','return'):
        for lag in range(-4,9):
            ix=[]
            for i,(a,cuts) in enumerate(zip(d['arm'],d['cuts'])):
                for j,k in enumerate(map(int,cuts.split(','))):
                    lost=(a=='disconnect')==(j%2==0)
                    if (label=='loss')==lost:
                        ix.append(96*i+k+lag-16)
            assert len(ix)==48 and len(set(ix))==len(ix)
            entries.append([label,lag,len(ix),gate[ix].mean(),absolute[ix].mean(),passive[ix].mean()])
    return entries
if __name__=='__main__':
    rows=get_rows()
    path=ROOT/'event_means.csv'
    if '--write' in sys.argv:
        with path.open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['event','offset','n','gate','mae_ac','mae_passive'])
            writer.writerows(rows)
    ref=list(csv.reader(path.open()))[1:]
    assert len(ref)==len(rows)
    for saved,observed in zip(ref,rows):
        assert saved[0]==observed[0]
        np.testing.assert_allclose(np.array(saved[1:],float),observed[1:],atol=1e-5,rtol=0)
    print('Verified',len(rows),'event averages and all 3,072 irregular predictions.')
