import numpy as np
from scipy.ndimage import maximum_filter,label
dt=.05
x=np.arange(128)-64
r=np.hypot(x[:,None],x)
z=(1.6*np.exp(-r**2/(2*(128/14)**2))).astype(complex)
prev=z*np.exp(-.85j*dt)
bins=np.rint(r).astype(int).ravel()
foot=np.ones((3,3),bool);foot[1,1]=0
rows=[]
for i in range(6001):
    if i%20==0 or i in [1864,1865]:
        q=(prev.conj()*z).imag/dt
        a=abs(z)
        profile=np.bincount(bins,q.ravel())/np.bincount(bins)
        row=[i*dt,q.sum(),q[r<=15].sum(),q[r<=6].sum(),profile[0],profile[:16].max(),np.argmax(profile[:16]),a.max(),((a>.5)&(a>maximum_filter(a,footprint=foot,mode='wrap'))).sum(),label(a>.5)[1]]
        rows.append(row)
        if i in (0,1864,1865) or i in range(1700,2010,50):print(np.round(row,4),flush=True)
    s=abs(z)**2
    L=np.roll(z,1,0)+np.roll(z,-1,0)+np.roll(z,1,1)+np.roll(z,-1,1)-4*z
    prev,z=z,z+(z-prev)+dt**2*(L/(1+1e-9)-(1-1.2*s+.35*s*s)*z)
np.savetxt('gemini_frame.csv',rows,delimiter=',',header='time,Q,Q15,Q6,center,radial_max,r_peak,amplitude,markers,components',comments='')
print(np.min(rows[-100:],0),np.max(rows[-100:],0))
import matplotlib.pyplot as plt
t,Q,outer,inner,*_=np.array(rows).T
fig,ax=plt.subplots(figsize=(9,3.4),layout='constrained')
for curve,name in [(inner,'Inside radius 6'),(outer-inner,'Between 6 and 15'),(Q,'Whole grid')]:
    ax.plot(t,curve,label=name)
ax.axvline(93.2,ls=':',color='k')
ax.set(xlabel='Simulation time',ylabel='Field charge',title='Charge moves between the center and rim')
ax.legend(loc='center left',bbox_to_anchor=(1,0.5))
fig.savefig('gemini_flow.png',dpi=150)
