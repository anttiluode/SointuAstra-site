"""Axisymmetric 3D pair, free axial motion, no imposed reflecting cavity."""
from clocks_single import *
from scipy.signal import find_peaks
def seed(h,width,full):
    dt=.3*h
    r=np.arange(h,64,h)
    u=-2*r*np.exp(-(r/width)**2); prev=u.copy()
    snaps=[]
    for i in range(round(110/dt)):
        y=u/r
        if i*dt>=90: snaps.append(np.r_[(4*y[0]-y[1])/3,y])
        L=-2*u;L[1:]+=u[:-1];L[:-1]+=u[1:]
        N=1/(1+.1*y*y)
        acc=N*L/h**2-(N if full else 1)*u*(1+y)*(2+y)
        prev,u=u,u+(1-2*dt*np.maximum(0,(r-49)/15)**2)*(u-prev)+dt**2*acc
    snaps=np.array(snaps)
    p=find_peaks(-snaps[:,0],distance=round(4/dt))[0]
    a,b=p[-3:-1]
    return np.r_[0,r],snaps,a,b
def run(d,phase,width=2.8,h=.4,full=True,box=32,end=240):
    dt=.3*h
    z=np.arange(-round(box/h),round(box/h)+1)*h
    r=(np.arange(round((box-8)/h))+.5)*h
    drag=1-2*dt*np.clip((np.maximum(abs(z)-box,r[:,None]-(box-8))+8)/8,0,1)**2
    def initial(pos,w,f):
        x,s,a,b=seed(h,w,full)
        k=a+round(f*(b-a))
        R=np.hypot(z-pos,r[:,None])
        return np.array([np.interp(R,x,v) for v in s[k-1:k+1]])
    old,u=initial(-d/2,2.8,0)+initial(d/2,width,phase)
    lines=[]; power=[]
    ratio=h/(2*r[:,None])
    for i in range(round(end/dt)):
        if i%2==0: lines.append(u[0].copy())
        if 120<=i*dt<240: power.append(u[:,len(z)//2].copy())
        L=-4*u
        L[:,1:]+=u[:,:-1]; L[:,:-1]+=u[:,1:]
        L[:-1]+=(1+ratio[:-1])*u[1:]; L[1:]+=(1-ratio[1:])*u[:-1]
        N=1/(1+.1*u*u)
        acc=N*L/h**2-(N if full else 1)*u*(1+u)*(2+u)
        old,u=u,u+drag*(u-old)+dt**2*acc
    assert np.isfinite(u).all()
    name=f'pair_{d}_{phase}_{width}_{h}_{int(full)}_{box}'
    np.savez_compressed(out/(name+'.npz'),z=z,r=r,dt=2*dt,line=np.array(lines,dtype='f'),mid=np.array(power,dtype='f'))
    print(name,flush=True)
cases=[(d,p) for d in (8,12,16) for p in (0,.25,.5)]+[(12,.25,2.4),(12,.25,2.8,.4,False),(12,.25,2.8,.4,True,40),(12,.25,2.8,.25)]
if __name__=='__main__':
    for args in cases: run(*args)
    for d in (12,16): run(d,.25,box=36,end=600)
    for p in (0,.5): run(12,p,h=.25)
