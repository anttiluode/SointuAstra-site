"""Radial 3D oscillon survey, same modified dynamics as core.py."""
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
import csv
out=Path('family'); out.mkdir(exist_ok=True)
A=np.arange(12,29,2)/10
W=np.arange(16,41,2)/10
grid=np.array([(a,w) for a in A for w in W])
def evolve(pairs,end,h=.2,R=60,dt=.08,period=200,tag='survey',kick=0):
    r=np.arange(h,R,h)
    drag=1-2*dt*np.maximum(0,(r-R+15)/15)**2
    a,w=pairs.T
    u=-a[:,None]*r*np.exp(-(r/w[:,None])**2)
    prev=u.copy()
    rows=[]; traces=[]; profiles=[]
    k=round(8/h)
    stride=round(.16/dt)
    steps=round(period/dt)
    for block in range(end//period):
        if block==4 and kick:
            prev-=dt*kick*r*np.exp(-(r/2)**2)
        samples=[]
        for j in range(steps):
            y=u/r
            if j%stride==0: samples.append(y[:,:k].copy())
            L=-2*u
            L[:,1:]+=u[:,:-1]
            L[:,:-1]+=u[:,1:]
            acc=L/h**2/(1+.1*y*y)-u*(1+y)*(2+y)
            prev,u=u,u+drag*(u-prev)+dt**2*acc
        s=np.asarray(samples)
        c=(4*s[:,:,0]-s[:,:,1])/3
        traces.append(c.astype('f'))
        sf=c-c.mean(0)
        power=abs(np.fft.rfft(sf*np.hanning(len(c))[:,None],n=16384,axis=0))
        omega=np.argmax(power,axis=0)*2*np.pi/(16384*stride*dt)
        profile=s.std(axis=0)
        profiles.append(profile)
        weight=(profile*r[:k])**2
        radius=np.sqrt((weight*r[:k]**2).sum(1)/weight.sum(1))
        assert np.isfinite(radius).all()
        for i,(amp,width) in enumerate(pairs):
            peaks=find_peaks(weight[i],prominence=.05*weight[i].max())[0]
            rows.append([amp,width,(block+1)*period,c[:,i].std(),omega[i],radius[i],profile[i,-1],len(peaks)])
    with open(out/(tag+'.csv'),'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['amplitude','width','end','sd','omega','rms_radius','sd_at_8','peaks'])
        writer.writerows(rows)
    np.savez_compressed(out/(tag+'.npz'),profiles=np.array(profiles,dtype='f'),r=r[:k],pairs=pairs,center=np.vstack(traces),interval=stride*dt)
    return np.array(rows)
if __name__=='__main__':
    data=evolve(grid,600)
    late=data[-len(grid):]
    live=late[(late[:,3]>.3)&(late[:,4]<np.sqrt(2))&(late[:,6]<.1*late[:,3])]
    print(len(live),live.min(0),live.max(0))
    print(live[live[:,4].argsort()[::max(1,len(live)//6)]])
