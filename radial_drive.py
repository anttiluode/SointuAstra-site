"""Radial 3D drive scan. u=r*(field-1), same dynamics as core.py."""
import numpy as np
W=np.arange(6,19)/10
def scan(R=135,h=.2,A=.002,empty=False):
    dt=h/4
    r=np.arange(h,R,h)
    drag=1-2*dt*np.maximum(0,(r-R+15)/15)**2
    freqs=np.r_[0,W,W]
    src=np.r_[0,np.ones(len(W)),-np.ones(len(W))][:,None]*A*r*np.exp(-(r/3)**2)
    u=np.broadcast_to(-2*r*np.exp(-(r/2.8)**2),src.shape).copy()
    if empty: u.fill(0)
    old=u.copy()
    samples=[]
    for i in range(round(200/dt)):
        t=i*dt
        y=u/r
        if i%round(.2/dt)==0 and t>=60:
            samples.append(y[:, :round(20/h)].copy())
        L=-2*u
        L[:,1:]+=u[:,:-1]
        L[:,:-1]+=u[:,1:]
        acc=L/h**2/(1+.1*y*y)-u*(1+y)*(2+y)
        if 60<=t<100:
            acc+=src*np.cos(freqs[:,None]*(t-60))*np.sin(np.pi*(t-60)/40)**2
        old,u=u,u+drag*(u-old)+dt**2*acc
    data=np.array(samples)
    base=data[:,0]
    plus,minus=np.split(data[:,1:],2,axis=1)
    diff=(plus-minus)/2
    # Remove best local projection onto the undriven time derivative
    # over each 10-unit interval, to reduce core clock shifts.
    residual=diff.copy()
    v=np.gradient(base,.2,axis=0)
    for i in range(0,len(v),50):
        sl=slice(i,i+50)
        g=v[sl,None,:]
        d=diff[sl]
        residual[sl]-=g*((g*d).sum(axis=(0,2),keepdims=True)/(np.sum(g*g)+1e-30))
    assert np.isfinite(residual).all()
    np.savez_compressed(f'radial_{R}_{h}_{A}_{int(empty)}',w=W,r=r[:base.shape[1]],t=60+.2*np.arange(len(base)),base=base.astype('f'),raw=diff.astype('f'),response=residual.astype('f'))

if __name__=='__main__':
    scan()
    scan(empty=True)
    scan(A=.001)
    scan(h=.1)
