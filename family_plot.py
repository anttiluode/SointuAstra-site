import matplotlib.pyplot as plt
from family import np,out,A,W,grid
def load(name):
    return np.loadtxt(out/(name+'.csv'),skiprows=1,delimiter=',')
fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
d=load('survey')[-len(grid):]
live=(d[:,3]>.3)&(d[:,4]<np.sqrt(2))&(d[:,6]<.1*d[:,3])
assert live.sum()==61 and np.all(d[live,7]==1)
ax=axes[0]
im=ax.imshow(d[:,3].reshape(len(A),len(W)),origin='lower',extent=(1.5,4.1,1.1,2.9),aspect='auto',cmap='viridis')
ax.scatter(d[live,1],d[live,0],s=7,color='white')
ax.set(title='61 of 117 pass at t = 600',xlabel='Initial width',ylabel='Initial amplitude')
fig.colorbar(im,ax=ax,orientation='horizontal',label='Central oscillation SD',shrink=.8)
for tag in ('long','fine','far'):
    x=load(tag).reshape(-1,6,8)
    assert np.array_equal(x[-1,:,3]>.3,[1,1,1,0,0,0])
    if tag=='fine':
        for s in x.transpose(1,0,2):
            axes[1].plot(s[:,2],s[:,3],label=f'{s[0,0]:g}, {s[0,1]:g}')
axes[1].set(title='Six cores followed longer',xlabel='Time',ylabel='Central oscillation SD')
axes[1].legend(title='Amplitude, width',fontsize=8,ncol=2)
for h in (.2,.1):
    p=load('pressure'+str(h))
    p=p[(p[:,0]==1050)&(p[:,1]<=.10)]
    axes[2].plot(p[:,1],p[:,2],'o-',label=f'Grid step {h}')
axes[2].set(title='After pressure is removed',xlabel='Pressure coefficient',ylabel='Central SD, t = 1050 to 1200')
axes[2].legend()
fig.savefig(out/'family.png',dpi=150)
