"""Inverse search over 3D clock backgrounds and passive wave readouts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.linalg import eigvalsh
from scipy.ndimage import laplace
from scipy.special import sici
from pathlib import Path
import csv,json
out=Path('inverse');out.mkdir(exist_ok=True)
edges=np.arange(0,3.01,.15)
s=edges[:-1,None]+.15*(np.arange(100)+.5)/100
S=np.sinc(s)
gue=(1-S*S).mean(1)
goe=(1-S*S-(np.cos(np.pi*s)-S)/s*(.5-sici(np.pi*s)[0]/np.pi)).mean(1)
def field(n,seed,T,A):
    y=np.random.default_rng(seed).normal(0,A,(n,n,n))
    old=y.copy()
    for _ in range(120):
        acc=(laplace(y,mode='wrap')-y*(1+y)*(2+y))/(1+T*y*y)
        old,y=y,y+.999*(y-old)+.01*acc
    v=(y-old)/.1
    N=(1+T*y*y)**-.5
    # Oriented area between neighboring clock states in phase space
    J=np.array([y*np.roll(v,-1,i)-v*np.roll(y,-1,i) for i in range(3)])
    return N,J,y
def spectrum(state,g,mode='flow'):
    N,J,y=state
    ids=np.arange(y.size).reshape(y.shape)
    B=np.diag(8*N.ravel()**2).astype(complex if g else float)
    for i in range(3):
        j=np.roll(ids,-1,i)
        a=J[i] if mode=='flow' else np.roll(y,-1,i)-y
        hop=-N*np.roll(N,-1,i)
        if g: hop=hop*np.exp(1j*g*a)
        B[ids,j]=hop;B[j,ids]=hop.conj()
    e=np.sqrt(eigvalsh(B,check_finite=False))
    return e[len(e)//5:4*len(e)//5]
def stats(e):
    gap=np.diff(e)
    r=np.minimum(gap[1:],gap[:-1])/np.maximum(gap[1:],gap[:-1])
    i=np.arange(len(e))
    from scipy.special import ndtr
    x=ndtr((e[:,None]-e[None,:])/(12*np.median(gap))).sum(1)[20:-20]
    assert np.all(np.diff(x)>0)
    # count rightward neighbors per anchor away from right edge
    a=x[x<=x[-1]-edges[-1]]
    count=np.diff(np.searchsorted(x,a[:,None]+edges)).sum(0)
    count[0]-=len(a)
    return np.r_[r.mean(),count/len(a)/.15]
def score(d):
    avg=np.mean(d,0)
    return [avg[0],*(np.sqrt(np.mean((avg[1:]-target)**2)) for target in [gue,goe])]
def search():
    rows=[]
    for T in [.1,1,5]:
        for A in [.1,.25,.45]:
            states=[field(7,seed,T,A) for seed in range(6)]
            for g in [0,.3,1,3,10]:
                vals=[stats(spectrum(st,g)) for st in states]
                rows.append([T,A,g,*score(vals)])
    rows.sort(key=lambda x:x[4])
    with open(out/'train.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['T','amplitude','coupling','r','gue_error','goe_error']);w.writerows(rows)
    best={'flow':rows[0][:3],'scalar':next(r[:3] for r in rows if r[2]==0)}
    (out/'frozen.json').write_text(json.dumps(best,indent=2))
    print(best,rows[:3])
if __name__=='__main__': search()
