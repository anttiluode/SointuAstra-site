"""Run python core.py. Dimensionless spherically symmetric 3D test."""
import numpy as np
from scipy.ndimage import laplace
import matplotlib.pyplot as plt

def replay(n):
    x=np.arange(n)-n//2
    f=2*np.exp(-(x[:,None]**2+x**2)/(2*(128/15)**2))
    prev=f.copy()
    for _ in range(147):
        L=laplace(f,mode="wrap")
        a=L/(1+5*f*f+1e-9)+f-.2*f**3-.02*laplace(L,mode="wrap")
        prev,f=f,f+.99992*(f-prev)+.08**2*a
    return f[n//2,n//2:n//2+50]

def run(T,R,h,w=2.8,linear=False):
    dt=h/4
    r=np.arange(h,R,h)
    drag=2*np.maximum(0,(r-R+15)/15)**2
    u=-2*r*np.exp(-(r/w)**2)
    prev=u.copy()
    samples=[]
    for i in range(round(500/dt)):
        y=u/r
        if i%round(.1/dt)==0:
            samples.append([i*dt,1+(4*y[0]-y[1])/3,1+y[round(10/h)-1]])
        lap=(np.pad(u,(1,1))[:-2]+np.pad(u,(1,1))[2:]-2*u)/h**2
        a=lap/(1+T*y*y)-u*(2 if linear else (1+y)*(2+y))
        prev,u=u,u+(1-drag*dt)*(u-prev)+dt**2*a
    time,c,outer=np.array(samples).T
    s=c[-2000:]
    omega=np.argmax(abs(np.fft.rfft((s-s.mean())*np.hanning(len(s)))))*2*np.pi/200
    print(T,R,h,w,linear,round(s.std(),5),round(omega,4),round(outer[-2000:].std(),5))
    return time,c,outer

if __name__=="__main__":
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    a,b=replay(128),replay(256)
    print("max difference",max(abs(a-b)))
    ax[0].plot(a,label="128 squared")
    ax[0].plot(b,"--",label="256 squared")
    ax[0].set(title="Original 2D pulse at t = 11.76",xlabel="Distance from center",ylabel="Field")
    print("T R h width linear core_SD omega SD_at_10")
    for args in [(0,60,.1,2.8,True),(0,60,.1),(.1,60,.1),(.5,60,.1),(1,60,.1),(5,60,.1),(.1,120,.1),(.1,60,.05),(.1,60,.1,1.5),(.1,320,.1)]:
        t,c,o=run(*args)
        if args in [(0,60,.1,2.8,True),(.1,60,.1),(.1,120,.1)]:
            label="Linear" if len(args)==5 else "Nonlinear R="+str(args[1])
            ax[1].plot(t[::50],c.reshape(-1,50).std(axis=1),label=label)
    ax[1].set(title="3D radial pulse",xlabel="Time",ylabel="Central field SD over 5 time units")
    for p in ax: p.legend()
    fig.savefig("core.png",dpi=150)
