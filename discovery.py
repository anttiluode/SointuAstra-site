"""Randomized pulse census. No frequency or shell targets in the solver."""
from pathlib import Path
import numpy as np
out=Path('discovery');out.mkdir(exist_ok=True)
def design():
    rng=np.random.default_rng(307)
    a=rng.uniform(.8,2.4,256)
    w=rng.uniform(1.3,4.2,256)
    b=rng.uniform(-.45,.45,256)
    v=rng.uniform(-.35,.35,256)
    return np.array([[i,a[i],w[i],b[i],v[i],T] for i in range(256) for T in (0,.05,.1,.2)])
def run(params,h=.25,R=40,dense=False):
    dt=.4*h
    r=np.arange(h,R,h)
    drag=1-dt*(.001+2*np.maximum(0,(r-R+12)/12)**2)
    _,a,w,b,v,T=params.T[:,:,None]
    u=r*(-a*np.exp(-(r/w)**2)+b*np.exp(-(r/(.45*w))**2))
    velocity=v*r*np.exp(-(r/w)**2)
    samples=[]
    for i in range(round(240/dt)):
        y=u/r
        if i%round(.2/dt)==0:
            samples.append(y[:,round(4/h)-1:round(14/h):round(.5/h)].copy() if dense else np.stack([(4*y[:,0]-y[:,1])/3,*[y[:,round(x/h)-1] for x in (2,4,8,14)]],axis=-1))
        L=-2*u;L[:,1:]+=u[:,:-1];L[:,:-1]+=u[:,1:]
        acc=L/h**2*((1+5*T)/(1+5*T*(1+y)**2))-u*(1+y)*(2+y)
        if i==0: prev=u-dt*velocity+.5*dt**2*(acc-.001*velocity)
        prev,u=u,u+drag*(u-prev)+dt**2*acc
    return np.array(samples,dtype='f').transpose(1,0,2)
def batch(params,name,h=.25,R=40,dense=False):
    data=np.concatenate([run(params[i:i+48],h,R) for i in range(0,len(params),48)])
    assert np.isfinite(data).all()
    np.savez_compressed(out/(name+'.npz'),params=params,data=data)
    print(name,len(data),flush=True)
if __name__=='__main__':
    p=design()
    batch(p,'main')
    batch(p[:128],'fine',.125)
    batch(p[:128],'far',.25,64)
