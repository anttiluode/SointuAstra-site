import numpy as np
from pathlib import Path
import csv
out=Path('clocks');out.mkdir(exist_ok=True)
def single(full,n,h=.4):
    dt=.3*h
    r=np.arange(h,64,h)
    drag=2*np.maximum(0,(r-49)/15)**2
    u=-2*r*np.exp(-(r/2.8)**2)
    prev=u.copy(); c=[]
    for i in range(round(500/dt)):
        y=u/r
        c.append((4*y[0]-y[1])/3)
        L=-2*u
        L[1:]+=u[:-1]; L[:-1]+=u[1:]
        N=n*n/(1+.1*y*y)
        acc=N*L/h**2-(N if full else 1)*u*(1+y)*(2+y)
        prev,u=u,u+(1-n*drag*dt)*(u-prev)+dt**2*acc
    return dt,np.array(c)
def rate(t,c):
    x=c-c.mean()
    i=np.where((x[:-1]<0)&(x[1:]>=0))[0]
    crossings=t[i]-x[i]*(t[1]-t[0])/(x[i+1]-x[i])
    return 2*np.pi*(len(i)-1)/(crossings[-1]-crossings[0]) if len(i)>2 else np.nan
if __name__=='__main__':
    with open(out/'single.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['full','h','external_N','sd','core_rate','homogeneous_rate','relative_rate'])
        for full in [False,True]:
            for h in [.4,.2,.1]:
                for n in [1,.8,.6]:
                    dt,c=single(full,n,h); t=np.arange(len(c))*dt
                    mask=(t*n>=120)&(t*n<280)
                    w=rate(t[mask],c[mask])
                    if n==1: ref=w
                    row=[full,h,n,c[mask].std(),w,np.sqrt(2)*(n if full else 1),w/ref]
                    writer.writerow(row);print(np.round(row,4))
