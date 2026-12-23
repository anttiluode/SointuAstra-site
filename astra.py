"""Three chiral ring channels per site. Run from this directory."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.linalg import expm, eigh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P=np.array([2,3,5,7,11,13,17,19,23])
A,B=5000,5400
R=np.array([.012,.03,.06])
xy=np.array([(x,y) for y in range(3) for x in range(3)])*.135
xy+=np.random.default_rng(42).normal(0,.006,xy.shape)

def atom(target):
    # Fixed central field plus intensity of a stationary radial mode.
    core=np.array([2.,1.,.4])
    rho=np.ones(3)/3
    for _ in range(500):
        index=np.sqrt(1+5*(core**2+rho))
        H=np.diag(1/index)-.18*(np.eye(3,k=1)+np.eye(3,k=-1))
        v=eigh(H)[1][:,0]
        if max(abs(v*v-rho))<1e-12: break
        rho=.8*rho+.2*v*v
    else: raise RuntimeError("feedback failed")
    # Overall refractive index multiplier tunes the outer circulation.
    n=index*target/(2*np.pi*R[-1]*index[-1])
    assert min(n)>=1
    return 2*np.pi*R*n, np.sqrt((n*n-1)/5), abs(v)

def system(targets):
    times,fields,v=map(np.array,zip(*(atom(t) for t in targets)))
    H=np.zeros((27,27))
    for j in range(9):
        for a in range(2):
            i=3*j+a
            H[i,i+1]=H[i+1,i]=.85*v[j,a]*v[j,a+1]
    d=np.linalg.norm(xy[:,None]-xy,axis=-1)
    overlap=np.exp(-((d-2*R[-1])/.034)**2)
    np.fill_diagonal(overlap,0)
    H[2::3,2::3]=.6*overlap
    S=expm(1j*H)*np.exp(2j*np.pi*.1)
    assert np.max(abs(S.conj().T@S-np.eye(27)))<1e-12
    return times.ravel(),S,fields

def levels(t,S):
    # Sum of unwrapped phases grows linearly. Each crossing of 2 pi
    # increments the integer count, including multiple crossings.
    def count(k):
        U=S[None]*np.exp(1j*k[:,None,None]*t)
        phase=(np.angle(np.linalg.eigvals(U))%(2*np.pi)).sum(axis=1)
        return np.rint((k*t.sum()+np.angle(np.linalg.det(S))-phase)/(2*np.pi)).astype(int)
    x=np.arange(A,B+1.)
    c=count(x)
    assert min(np.diff(c))>=0
    j=np.repeat(np.arange(len(x)-1),np.diff(c))
    lo=x[j]; hi=lo+1
    ranks=np.arange(c[0]+1,c[-1]+1)
    for _ in range(23):
        mid=(lo+hi)/2
        left=count(mid)<ranks
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    return (lo+hi)/2

def variance(e):
    u=(e-A)*len(e)/(B-A)
    x=np.linspace(0,len(e)-10,10001)
    return np.var(np.searchsorted(u,x+10)-np.searchsorted(u,x))

def nearest(e,z):
    i=np.searchsorted(e,z).clip(1,len(e)-1)
    return np.where(abs(e[i]-z)<abs(e[i-1]-z),e[i],e[i-1])

if __name__=="__main__":
    z=np.load("zeros.npy")
    z=z[(z>A)&(z<B)]
    rng=np.random.default_rng(77)
    targets={"prime":np.log(P),"integer":np.log(np.arange(2,11)),
             "random":np.sort(rng.uniform(np.log(2),np.log(23),9))}
    lengths=np.log([2,3,4,5,7,8,9,11,13,16,17,19,23])
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    rows=[]; matches=[z]; peaks=[lengths]
    for name,q in targets.items():
        t,S,fields=system(q)
        e=levels(t,S)
        np.savetxt(name+".txt",e,fmt="%.8f")
        assert abs(len(e)-(B-A)*sum(t)/(2*np.pi))<27
        matches.append(nearest(e,z))
        def error(y):
            return np.mean(abs(nearest(e,y)-y))*len(e)/(B-A)
        null=[error(A+(z-A+s)%(B-A)) for s in rng.uniform(5,395,199)]
        rows.append([name,len(e),variance(e),error(z),np.mean(null),sum(null<=error(z))])
        if name=="prime":
            np.savetxt("rings.csv",np.c_[P,fields,t.reshape(-1,3)],delimiter=",",
                       header="prime,phi1,phi2,phi3,T1,T2,T3",comments="")
            for (x,y),p in zip(xy,P):
                for r in R:
                    ax[0].add_patch(plt.Circle((x,y),r,fill=False,color="#087d80",lw=2))
                ax[0].text(x,y,str(p),ha="center",va="center",fontsize=8)
    for name,e in zip(["zeros",*targets],matches[:1]+[np.loadtxt(n+".txt") for n in targets]):
        amp=abs(np.exp(1j*np.outer(lengths,e)).mean(axis=1))
        peaks.append(amp)
        ax[1].plot(np.round(np.exp(lengths)),amp,"o-",label=name)
    ax[0].autoscale(); ax[0].set_aspect("equal"); ax[0].axis("off")
    ax[0].set_title("Outer ring tuned to log p")
    ax[1].set(xlabel="Prime power q",ylabel="Normalized amplitude at log q",title="Return times in the spectra")
    ax[1].legend()
    fig.savefig("comparison.png",dpi=160)
    np.savetxt("peaks.csv",np.array(peaks).T,delimiter=",",header="length,zeros,prime,integer,random",comments="")
    np.savetxt("nearest.csv",np.array(matches).T,delimiter=",",header="zero,prime,integer,random",comments="")
    with open("summary.csv","w") as f:
        print("model,count,variance10,error,shift_mean,shifts_as_close_of_199",file=f)
        print("zeros",len(z),variance(z),"","","",sep=",",file=f)
        for row in rows: print(*row,sep=",",file=f)
