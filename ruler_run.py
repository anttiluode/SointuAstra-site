"""Unforced 3D runs. Save spherical means, never inspect peaks here."""
import numpy as np
from scipy.ndimage import laplace
from pathlib import Path
CASES=[('base',32,.5,2.8,0),('offset',32,.5,2.8,.15),('wide',32,.5,3.,0),('box',44,.5,2.8,0),('fine',40,.4,2.8,0)]
def evolve(name,m,h,width,kick):
    dt=.4*h
    a=np.arange(-m,m+1,dtype='f')*h
    x,y,z=np.ix_(a,a,a)
    r=np.sqrt(x*x+y*y+z*z)
    drag=1-2*dt*np.clip((r-(m*h-5))/5,0,1)**2
    u=-2*np.exp(-(r/width)**2)+kick*np.exp(-((x-2)**2+(y-.7)**2+(z+.4)**2)/1.44)
    old=u.copy()
    mask=r<=10.01
    b=np.rint(r[mask]/h).astype(int)
    count=np.bincount(b)
    def mean(v): return np.bincount(b,v)/count
    radius=mean(r[mask])
    field=[]; speed=[]; times=[]
    for i in range(round(200/dt)):
        t=i*dt
        if t>=40:
            v=u[mask]
            field.append(mean(v))
            speed.append(mean((1+.1*v*v)**(-.5)))
            times.append(t)
        L=laplace(u,mode='constant')/h**2
        acc=L/(1+.1*u*u)-u*(1+u)*(2+u)
        old,u=u,u+drag*(u-old)+dt**2*acc
    np.savez_compressed('ruler/'+name,r=radius,t=times,c=speed,u=field)
    print(name,flush=True)
if __name__=='__main__':
    Path('ruler').mkdir(exist_ok=True)
    for case in CASES: evolve(*case)
