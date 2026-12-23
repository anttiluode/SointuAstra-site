"""Driven angular response of the full 3D core. No atomic data in dynamics."""
import numpy as np
from scipy.ndimage import laplace
from pathlib import Path

def cube(m=32,h=.5,w=1.3,amp=.006,empty=False):
    dt=.4*h
    a=np.arange(-m,m+1,dtype=np.float32)*h
    x,y,z=np.ix_(a,a,a)
    r=np.sqrt(x*x+y*y+z*z)
    drag=1-2*dt*np.clip((r-(m*h-5))/5,0,1)**2
    source=amp*(x*x-y*y)/9*np.exp(-r*r/9)
    u=-2*np.exp(-(r/2.8)**2)
    if empty: u.fill(0)
    old=u.copy()
    # Angular projection in complete spherical bins, excluding sponge.
    mask=(r>=h/2)&(r<m*h-5-h/2)
    b=np.rint(r[mask]/h).astype(int)
    q=((x*x-y*y)+0*z)[mask]/r[mask]**2
    norm=np.bincount(b,q*q)[1:]
    out=[]
    for i in range(round(200/dt)):
        t=i*dt
        if t>=60:
            out.append(np.r_[t,u[m,m,m],np.bincount(b,u[mask]*q)[1:]/norm])
        L=laplace(u,mode='constant')/h**2
        acc=L/(1+.1*u*u)-u*(1+u)*(2+u)
        if 60<=t<100:
            acc+=source*(np.sin(np.pi*(t-60)/40)**2*np.cos(w*(t-60)))
        old,u=u,u+drag*(u-old)+dt**2*acc
    data=np.array(out)
    assert np.isfinite(data).all()
    name=f'cube_{m}_{h}_{w}_{amp}_{int(empty)}'
    np.savez_compressed(name,t=data[:,0],center=data[:,1],response=data[:,2:],r=h*np.arange(1,len(norm)+1))
    print(name,np.std(data[-200:,2:12]),flush=True)

if __name__=='__main__':
    cube(amp=0)
    for w in [1.3,1.,1.5,1.7,.7]:
        cube(w=w)
    cube(empty=True)
    cube(w=1.5,empty=True)
    cube(m=42,w=1.5)
    cube(m=42,w=1.5,empty=True)
