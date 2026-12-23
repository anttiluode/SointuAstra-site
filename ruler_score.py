"""Score fixed forecasts against two withheld intervals and synthetic checks."""
import csv,json
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from ruler_run import CASES
from ruler_predict import predict

def profile(t,u,r,w):
    win=np.hanning(len(t))
    return r*2*abs((win*np.exp(-1j*w*t))@(u-u.mean(axis=0)))/win.sum()

def persistent(r,profiles,h):
    def maxima(a):
        return r[find_peaks(a,prominence=.15*a.max())[0]]
    first,last=map(maxima,profiles)
    return np.array([x for x in last if np.any(abs(first-x)<=1.05*h)])

def score(x,y,h):
    pairs=sorted((abs(a-b),i,j) for i,a in enumerate(x) for j,b in enumerate(y))
    used=set(); seen=set()
    for dist,i,j in pairs:
        if dist<=.7*h and i not in used and j not in seen:
            used.add(i); seen.add(j)
    return len(used)

def nums(x): return ' '.join(f'{a:.3f}' for a in x)

if __name__=='__main__':
    with open('ruler/forecast.json') as f: forecasts=json.load(f)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    with open('ruler/scores.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['case','harmonic','omega','predicted','persistent','matches','ratios_to_first','late_max'])
        for name,m,h,*_ in CASES:
            d=np.load('ruler/'+name+'.npz')
            t,r,u=d['t'],d['r'],d['u']
            for n,pred in enumerate(forecasts[name]['antinode_radii'],1):
                w=n*forecasts[name]['omega']
                ps=[]
                for lo in (100,150):
                    sel=(t>=lo)&(t<lo+50)
                    ps.append(profile(t[sel],u[sel],r,w))
                obs=persistent(r,ps,h)
                out.writerow([name,n,w,nums(pred),nums(obs),score(pred,obs,h),nums(obs/obs[0]) if len(obs) else '',max(ps[1])])
                if name=='base':
                    ax=axes[n-1]
                    for i,y in enumerate(ps): ax.plot(r,y,'o-',ms=3,label=['100 to 150','150 to 200'][i])
                    for j,x in enumerate(pred): ax.axvline(x,color='#8b566d',ls=':',label='Predicted' if j==0 else None)
                    ax.set(title=f'{n} x core frequency ({w:.2f})',xlabel='Radius',ylabel='Radius x oscillation amplitude')
                    ax.legend()
    fig.savefig('ruler/test.png',dpi=150)
    # Pass known waves through the same temporal analysis and peak detector.
    r=np.arange(0,10.01,.5); t=np.arange(0,100,.2); w=2.5
    k=np.sqrt(w*w-2)
    pred=predict(r,np.ones_like(r),w)[1]
    for standing in (True,False):
        phase=w*t[:,None]
        u=(np.cos(phase)*np.sin(k*r) if standing else np.sin(k*r-phase))/np.maximum(r,.01)
        ps=[profile(t[s],u[s],r,w) for s in (slice(250),slice(250,None))]
        obs=persistent(r,ps,.5)
        print('standing' if standing else 'traveling',len(pred),len(obs),score(pred,obs,.5))
        assert score(pred,obs,.5)>=len(pred)-1 if standing else len(obs)==0
