"""Discrete flux budget, using the constant-speed reference energy."""
from flow_angles import *
import matplotlib.pyplot as plt
def budget(dt):
    d=np.load(out/'frame.npz')
    x=d['x'];R=np.hypot(x[:,None],x)
    u=2*np.exp(-R**2/(2*(128/15)**2));old=u.copy()
    L=lambda y:laplace(y,mode='wrap')
    masks=np.array([R<=r for r in (8,20,36)])
    rows=[]
    for i in range(round(24/dt)):
        l=L(u); c=1/(1+5*u*u+1e-9)
        f=c*l+u-.2*u**3-.02*L(l)
        nxt=u+(1-.001*dt)*(u-old)+dt**2*f
        v=(nxt-old)/(2*dt)
        # Exact rate for semidiscrete reference gradient + bending energies.
        dl=L(v)
        div=v*l+.02*(l*dl-v*L(l))
        grad=np.zeros_like(u)
        for k in (0,1):
            for sign in (-1,1):
                diff=np.roll(u,sign,k)-u
                grad+=.25*diff**2
                div+=.5*diff*(np.roll(v,sign,k)-v)
        E=.5*v*v+.05*(u*u-5)**2+grad+.01*l*l
        source=(c-1)*v*l
        damp=.001*v*(u-old)/dt
        vals=np.array([[a[mask].sum() for a in (E,-div,source,damp)] for mask in masks])
        rows.append(vals)
        if dt==.08 and i in (146,147,148):
            print(i,detect(u).sum())
        old,u=u,nxt
    data=np.array(rows)
    for j in range(3):
        val=data[:,j]
        delta=val[-1,0]-val[0,0]
        F,S,D=(val[1:,1:]+val[:-1,1:]).sum(axis=0)*dt/2
        print(dt,j,np.round([delta,F,S,D,delta+F-S+D],3))
    return data
if __name__=='__main__':
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    d=np.load(out/'frame.npz')
    d=np.load(out/'next.npz')
    for axis,key,title in zip(ax[:2],['u','null'],['PhiWorld2 at step 148','Angular variation removed']):
        u=d[key];i,j=np.where(detect(u))
        axis.imshow(u,cmap='viridis',vmin=-3.5,vmax=3.5)
        axis.scatter(j,i,s=9,c='tomato')
        axis.set_title(title);axis.set_axis_off()
    assert np.array_equal(detect(d['u']),detect(d['null']))
    for dt in (.08,.04):
        a=budget(dt)
        t=np.arange(len(a))*dt
        np.savetxt(out/f'budget{dt}.csv',np.c_[t,a.reshape(len(t),-1)],delimiter=',',header='time,'+','.join(f'{key}_{r}' for r in [8,20,36] for key in ['E','out','source','damping']),comments='')
        if dt==.04:
            for j,r in enumerate([8,20,36]):ax[2].plot(t,a[:,j,1],label=f'r = {r}')
    ax[2].axhline(0,color='black',lw=.6)
    ax[2].set(title='Transport across each circle',xlabel='Time',ylabel='Reference power (outward positive)')
    ax[2].legend()
    fig.savefig(out/'flow.png',dpi=150)
