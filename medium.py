"""Small 3D PhiWorld pilot. No arithmetic in the evolution or probe."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.ndimage import laplace
from scipy.sparse import diags,kronsum
from scipy.linalg import eigvalsh
import csv

def probe(n,tension,damp,seed):
    dt=.1
    x=np.random.default_rng(seed).normal(0,.1,(n,n,n))
    old=x.copy()
    for _ in range(400):
        acc=laplace(x,mode="wrap")/(1+tension*x*x+1e-6)+x*(1-.2*x*x)
        old,x=x,x+(1-damp*dt)*(x-old)+dt**2*acc
    c=(1+tension*x.ravel()**2+1e-6)**-.5
    D=diags([-1,-1,2,-1,-1],[1-n,-1,0,1,n],shape=(n,n),dtype=float)
    L=kronsum(kronsum(D,D),D).toarray()
    return np.sqrt(eigvalsh(c[:,None]*L*c[None,:])[80:480])

def ratios(e):
    s=np.diff(e)
    return np.minimum(s[1:],s[:-1])/np.maximum(s[1:],s[:-1])

if __name__=="__main__":
    z=ratios(np.load("zeros.npy")[:400])
    print("zeros",z.mean())
    with open("medium.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["N","tension","damping","seed","mean_ratio","ratio_correlation","shift_rank_of_398"])
        for n in (10,12):
            for t in (0.25,1,5,20):
                for d in (.001,.1):
                    rows=[]
                    for seed in range(4):
                        r=ratios(probe(n,t,d,seed))
                        corr=np.fft.ifft(np.fft.fft(r-r.mean())*np.fft.fft(z-z.mean()).conj()).real/(len(z)*r.std()*z.std())
                        rows.append([r.mean(),corr[0],1+sum(corr[1:]>=corr[0])])
                        w.writerow([n,t,d,seed,*rows[-1]])
                    print(n,t,d,np.round(np.mean(rows,axis=0),4))
    # Fresh seeds and a disjoint zero window for the default parameters.
    z=ratios(np.load("zeros.npy")[400:800])
    scores=np.array([ratios(probe(12,5,.001,i)) for i in range(4,12)])
    corr=[np.corrcoef(s,z)[0,1] for s in scores]
    print("holdout",scores.mean(),np.mean(corr),z.mean())
    np.savetxt("holdout.csv",np.c_[np.arange(4,12),scores.mean(axis=1),corr],delimiter=",",header="seed,mean_ratio,correlation",comments="")
