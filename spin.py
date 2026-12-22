"""Three spin representations, one energy-based nonlinear wave model."""
import numpy as np
from scipy.ndimage import laplace
from pathlib import Path
OUT=Path('spin'); OUT.mkdir(exist_ok=True)
def dot(a,b):
    return np.einsum('i...,i...->...',a,b)
def lap(q):
    return np.stack([laplace(x,mode='constant') for x in q])
def start(n,m,h,seed):
    a=np.arange(-m,m+1,dtype='f')*h
    xyz=np.array(np.meshgrid(a,a,a,indexing='ij'))
    r2=dot(xyz,xyz)
    q=np.zeros((n,)+r2.shape,'f')
    q[0]=1.25*np.exp(-r2/9)
    rng=np.random.default_rng(seed)
    v=np.zeros_like(q)
    # Smooth off-axis velocity perturbations, no assigned winding.
    for j in range(10):
        pos=rng.normal(size=3).astype('f')*1.6
        vec=rng.normal(size=4).astype('f')[:n]
        d=xyz-pos[:,None,None,None]
        v+=vec[:,None,None,None]*np.exp(-dot(d,d)/3)
    v*=np.exp(-r2/18)
    v*=np.sqrt(.6/(h**3*((1+.1*dot(q,q))*dot(v,v)).sum()))
    return xyz,q,v
def force(q,v,L):
    s=dot(q,q)
    return (L+(.1*dot(v,v)-2*(1-s)**2)*q-.2*dot(q,v)*v)/(1+.1*s)
def energy(q,v,L,h):
    s=dot(q,q)
    return h**3*np.sum(.5*((1+.1*s)*dot(v,v)-dot(q,L))+s*(1-s+s*s/3),dtype='d')
def run(n,m=24,h=.6,seed=11):
    xyz,q,v=start(n,m,h,seed)
    r=np.sqrt(dot(xyz,xyz))
    dt=h/3
    drag=2*np.clip((r-(m*h-4.2))/4.2,0,1)**2
    L=lap(q)
    old=q-dt*v+.5*dt**2*(force(q,v,L/h**2)-drag*v)
    cuts=[]; times=[]; energies=[]
    for i in range(round(120/dt)):
        L=lap(q)/h**2
        half=(q-old)/dt
        # Center velocity-dependent terms with one predictor correction
        pred=half+.5*dt*(force(q,half,L)-drag*half)
        nxt=q+dt*(half+dt*(force(q,pred,L)-drag*pred))
        if i%round(1/dt)==0:
            times.append(i*dt)
            energies.append(energy(q,(nxt-old)/(2*dt),L,h))
            cuts.append(q[:,m-10:m+11,m-10:m+11,m-10:m+11].copy())
        old,q=q,nxt
    assert np.isfinite(energies).all()
    name=f'{n}_{m}_{seed}'
    np.savez_compressed(OUT/(name+'.npz'),t=times,q=np.array(cuts,dtype='f'),E=energies,h=h)
    print(name,energies[0],energies[-1],flush=True)
if __name__=='__main__':
    for n in (1,2,4): run(n)
    for n in (1,2,4): run(n,seed=29)
    for n in (1,2,4): run(n,m=30)
