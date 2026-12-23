"""Freeze forecasts from 40 <= t < 100. No late field access."""
import csv,json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import find_peaks
from ruler_run import CASES

def spectrum(t,y):
    dt=t[1]-t[0]
    f=2*np.pi*np.fft.rfftfreq(16384,dt)
    win=np.hanning(len(t))
    amp=2*abs(np.fft.rfft(win*(y-y.mean()),16384))/win.sum()
    candidate=find_peaks(amp)[0]
    main=candidate[amp[candidate].argmax()]
    return f[main],[(f[j],amp[j]) for j in candidate if amp[j]>=.02*amp[main]]

def predict(r,c,w):
    # Frozen speed, vacuum restoring coefficient 2. Regular radial standing wave.
    phi=cumulative_trapezoid(np.sqrt(max(w*w-2,0))/c,r,initial=0)
    target=np.arange(.5,phi[-1]/np.pi,1)*np.pi
    return phi,np.interp(target,phi,r).tolist() if len(target) else []

if __name__=='__main__':
    forecasts={}
    with open('ruler/phase.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['case','radius','speed','phase_1','phase_2','phase_3'])
        for name,*_ in CASES:
            d=np.load('ruler/'+name+'.npz')
            t=d['t']; sel=t<100
            w,peaks=spectrum(t[sel],d['u'][sel,0])
            r=d['r']; c=d['c'][sel].mean(axis=0)
            predictions=[predict(r,c,n*w) for n in (1,2,3)]
            forecasts[name]=dict(omega=w,lines=peaks,antinode_radii=[p[1] for p in predictions])
            for row in zip(r,c,*[p[0] for p in predictions]): writer.writerow([name,*row])
    with open('ruler/forecast.json','w') as f: json.dump(forecasts,f,indent=2)
