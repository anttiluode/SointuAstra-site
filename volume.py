import numpy as np
from scipy.ndimage import laplace
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

def run(m,h,kick,linear=False):
    dt=.4*h
    a=np.arange(-m,m+1,dtype=np.float32)*h
    x,y,z=np.ix_(a,a,a)
    r=np.sqrt(x*x+y*y+z*z)
    drag=2*np.clip((r-(m*h-5))/5,0,1)**2
    u=-2*np.exp(-(r/2.8)**2)+kick*np.exp(-((x-2)**2+(y-.7)**2+(z+.4)**2)/1.44)
    old=u.copy()
    center=[]; snapshots=[]
    for i in range(round(160/dt)):
        center.append(u[m,m,m])
        if i*dt>=100: snapshots.append(u[:,:,m].copy())
        L=laplace(u,mode='constant')/h**2
        acc=L-2*u if linear else L/(1+.1*u*u)-u*(1+u)*(2+u)
        old,u=u,u+(1-drag*dt)*(u-old)+dt**2*acc
    c=np.array(center)
    std=np.std(snapshots,axis=0)
    s=c[-len(snapshots):]
    omega=np.argmax(abs(np.fft.rfft((s-s.mean())*np.hanning(len(s)),16384)))*2*np.pi/(dt*16384)
    b=np.rint(r[:,:,m]/h).astype(int)
    profile=(np.bincount(b.ravel(),weights=std.ravel())/np.bincount(b.ravel()))[:m+1]
    peaks=find_peaks(profile,prominence=.01*max(profile))[0]
    print(m,h,kick,linear,s.std(),omega,profile[round(8/h)],peaks*h,flush=True)
    tag=f'{m}_{h}_{kick}_{linear}'
    np.savetxt(tag+'.csv',np.c_[a[m:],profile],delimiter=',',header='radius,midplane_sd',comments='')
    return np.arange(len(c))*dt,c,std,a

if __name__=='__main__':
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for args,label in [((32,.5,.15),'Perturbed'),((32,.5,.15,True),'Linear'),((32,.5,0),'Symmetric seed'),((42,.5,.15),'Larger box'),((40,.4,.15),'Finer grid')]:
        t,c,std,a=run(*args)
        if label=='Perturbed':
            ax[0].imshow(std.T,origin='lower',extent=[a.min(),a.max()]*2,cmap='magma')
            ax[0].set(title='Late oscillation strength',xlabel='x',ylabel='y')
        ax[1].plot(t,c,label=label,lw=.8)
        ax[2].plot(a[len(a)//2:],std[len(a)//2:,len(a)//2],label=label)
    ax[1].set(xlim=(125,160),xlabel='Time',ylabel='Field displacement',title='Center of the box')
    ax[2].set(xlim=(0,10),xlabel='Distance along x',ylabel='Field standard deviation',title='Profile from t = 100 to 160')
    ax[2].legend()
    fig.savefig('volume.png',dpi=150)
