"""PhiWorld2 angular and energy diagnostics, no GUI."""
import numpy as np
from scipy.ndimage import laplace,maximum_filter,map_coordinates
from pathlib import Path
import csv
out=Path('flow');out.mkdir(exist_ok=True)
foot=np.ones((3,3),bool);foot[1,1]=False
def detect(u):
    a=abs(u)
    return (a>.5)&(a>maximum_filter(a,footprint=foot,mode='wrap'))
def trial(n,method='original',offset=0,time=11.76):
    h=128/n;dt=.08*h
    x=(np.arange(n)-n//2-offset)*h
    X,Y=np.meshgrid(x,x)
    R=np.hypot(X,Y);theta=np.arctan2(Y,X)
    u=2*np.exp(-R**2/(2*(128/15)**2));old=u.copy()
    def L(a):
        l=laplace(a,mode='wrap')
        if method=='nine':
            diag=sum(np.roll(a,(i,j),(0,1)) for i in [-1,1] for j in [-1,1])-4*a
            l=(4*l+diag)/6
        return l/h**2
    for _ in range(round(time/dt)):
        lap=L(u)
        acc=lap/(1+5*u*u+1e-9)+u-.2*u**3-.02*L(lap)
        old,u=u,u+(1-.001*dt)*(u-old)+dt**2*acc
    # Erase angular variation by sampling a circular mean and repainting it.
    r=np.arange(0,55,.05)
    a=np.linspace(0,2*np.pi,720,endpoint=False)
    pol=map_coordinates(u,[n//2+offset+np.outer(r,np.sin(a))/h,n//2+offset+np.outer(r,np.cos(a))/h],order=3)
    null=np.interp(R,r,pol.mean(1))
    rows=[]
    for tag,v in [('field',u),('circular',null)]:
        mask=detect(v)&(R<50)
        angle=theta[mask]
        rows.append([n,method,offset,tag,len(angle),np.mean(np.cos(4*angle)),np.mean(np.cos(8*angle)),np.sqrt(np.mean(pol.std(1)**2)) if tag=='field' else 0])
    if n==128 and method=='original' and offset==0:
        print(time,detect(u).sum(),detect(null).sum(),(detect(u) & detect(null)).sum())
        np.savez(out/('frame.npz' if time==11.76 else 'next.npz'),u=u,null=null,x=x)
    return rows
if __name__=='__main__':
    trial(128,time=11.84)
    with open(out/'angles.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['n','stencil','offset','sample','count','cos4','cos8','angular_rms'])
        for n in (128,256):
            for method,off in [('original',0),('original',.37),('nine',0)]:
                for row in trial(n,method,off):writer.writerow(row);print(row[:5],np.round(row[5:],5))
