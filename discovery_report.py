"""Classify transient episodes and test phase coherence against unrelated runs."""
import numpy as np
from discovery import out
import csv
import matplotlib.pyplot as plt
def classify(name):
    z=np.load(out/(name+'.npz'))
    p=z['params']
    d=z['data'].astype(float).reshape(len(p),12,100,5)
    sd=d.std(axis=2)
    alive=(sd[:,:,0]>.25)&(sd[:,:,0]>4*sd[:,:,3])
    x=d-d.mean(axis=2,keepdims=True)
    win=np.hanning(100)
    spec=abs(np.fft.rfft(x[:,:,:,0]*win,n=512,axis=2))
    w=spec.argmax(2)*2*np.pi/(.2*512)
    # Three consecutive late blocks required for ongoing localization.
    groups=np.where(alive[:,-3:].all(1),'ongoing',np.where(alive[:,-1],'uncertain',np.where(alive.any(1),'ended','none')))
    with open(out/(name+'.csv'),'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','A','width','inner','velocity','T','status','first','last','active_blocks','late_omega','late_sd'])
        for q,a,g,omega,s in zip(p,alive,groups,w,sd):
            ix=np.flatnonzero(a)
            writer.writerow([*q,g,20*ix[0] if len(ix) else '',20*(ix[-1]+1) if len(ix) else '',len(ix),np.median(omega[-3:]),s[-3:,0].mean()])
    if name=='main':
        np.savez_compressed(out/'blocks.npz',active=alive,sd=sd,omega=w)
    return p,d,alive,groups,w
def phase(p,d,alive,groups,w):
    # A time-dependent reference follows each core. Test its second harmonic at r=8.
    keep=np.where(alive[:,4:].all(1))[0]
    rng=np.random.default_rng(42)
    t=np.arange(100)*.2
    kernel=np.hanning(100)*np.exp(-1j*w[keep,4:,None]*t)
    y=d[keep,4:];y=y-y.mean(2,keepdims=True)
    first=(kernel*y[:,:,:,0]).sum(2)
    second=kernel*np.exp(-1j*w[keep,4:,None]*t)
    def score(signal):
        c=(second*signal).sum(2)
        return abs(np.exp(1j*(np.angle(c)-2*np.angle(first))).mean(1))
    true=score(y[:,:,:,3])
    null=[]
    for _ in range(100):
        idx=np.arange(len(keep))
        for T in np.unique(p[:,5]):
            ii=np.where(p[keep,5]==T)[0]
            idx[ii]=np.roll(ii,rng.integers(1,len(ii)))
        null.append(score(y[idx,:,:,3]))
    print('phase',len(keep),np.median(true),np.median(null),np.percentile(np.median(null,axis=1),[5,95]))
    np.savetxt(out/'phase.csv',np.c_[keep,true,np.median(null,axis=0)],delimiter=',',header='row_index,coherence,median_unrelated',comments='')
    return true,np.array(null)
if __name__=='__main__':
    p,d,a,g,w=classify('main')
    print(np.unique(g,return_counts=True))
    for T in np.unique(p[:,5]):
        ix=p[:,5]==T
        print(T,np.unique(g[ix],return_counts=True),np.percentile(np.median(w[ix&(g=='ongoing'),-3:],1),[10,50,90]))
    for name in ['fine','far']:
        q,_,_,s,_=classify(name)
        assert np.allclose(p[:len(q)],q)
        print(name,sum((s=='ongoing')==(g[:len(q)]=='ongoing')),sum(s==g[:len(q)]))
    true,null=phase(p,d,a,g,w)
    fig,ax=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    colors=['#137974','#ba6034','#8995a8','#a14e82']
    bottom=np.zeros(4)
    for group,color in zip(['ongoing','ended','none','uncertain'],colors):
        counts=(g.reshape(-1,4)==group).sum(0)
        ax[0].bar(['0','0.05','0.10','0.20'],counts,bottom=bottom,color=color,label=group)
        bottom+=counts
    ax[0].legend(ncol=2,fontsize=8,loc='upper center')
    ax[0].set(title='Same 256 seeds at each setting',xlabel='Tension',ylabel='Runs',ylim=(0,305))
    for T,color in zip(np.unique(p[:,5]),colors):
        ax[1].plot(np.arange(10,240,20),a[p[:,5]==T].sum(0),'o-',label=str(T),color=color,ms=3)
    ax[1].set(title='Localized central signals',xlabel='Time',ylabel='Active runs per setting')
    ax[1].legend(title='Tension',fontsize=8)
    ax[2].hist([true,np.median(null,axis=0)],bins=np.linspace(0,1,16),color=colors[:2],label=['Same run','Unrelated median'])
    ax[2].set(title='Core and outer second harmonic',xlabel='Phase coherence',ylabel='Runs')
    ax[2].legend()
    fig.savefig(out/'census.png',dpi=150)
