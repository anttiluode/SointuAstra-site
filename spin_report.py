"""Analyze the saved central volume, following drift of the core."""
from spin import OUT,np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import csv
labels=['Real scalar','Complex scalar','Spinor']
fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
rows=[]
for path in sorted(OUT.glob('*.npz')):
    n,m,seed=map(int,path.stem.split('_'))
    data=np.load(path)
    q=data['q'].astype(float); h=float(data['h'])
    xyz=np.indices(q.shape[2:]).reshape(3,-1).T*h-10*h
    dens=(q*q).sum(1).reshape(len(q),-1)
    col=[1,2,4].index(n)
    for start in (40,80):
        sl=slice(start,start+40)
        rho=dens[sl].mean(0)
        center=rho@xyz/rho.sum()
        for _ in range(5):
            wt=rho*np.exp(-np.sum((xyz-center)**2,axis=1)/6)
            center=wt@xyz/wt.sum()
        X=xyz-center
        r=np.linalg.norm(X,axis=1)
        radius=min(4.,6-max(abs(center)))
        mask=r<radius
        Y=X[mask]; w=rho[mask]
        eig=np.linalg.eigvalsh((Y.T*w)@Y/w.sum())
        b=np.floor(r[mask]/h).astype(int)
        prof=np.bincount(b,w)/np.bincount(b)
        rings=find_peaks(prof,prominence=.05*prof.max())[0]
        # Traceless second moments. Includes drift relative to the window center.
        mom=np.einsum('ti,ij,ik->tjk',dens[sl][:,mask],Y,Y)
        tr=np.trace(mom,axis1=1,axis2=2)
        quad=mom-np.eye(3)*tr[:,None,None]/3
        strength=np.linalg.norm(quad.mean(0))/tr.mean()
        spec=np.linalg.norm(np.fft.rfft((quad-quad.mean(0))*np.hanning(40)[:,None,None],axis=0),axis=(1,2))
        freq=2*np.pi*np.argmax(spec[1:]+0)/40+2*np.pi/40
        spin=np.zeros(3); curr=0.
        if n>1:
            z=q[sl,::2]+1j*q[sl,1::2]
            J=np.stack([np.imag((z.conj()*np.gradient(z,h,axis=k)).sum(1)).reshape(40,-1)[:,mask] for k in (2,3,4)],axis=2)
            J=J.mean(0)
            curr=np.linalg.norm(J,axis=1).sum()/w.sum()
            spin=np.cross(Y,J).sum(0)/w.sum()
        rows.append([path.stem,start,data['E'][0],data['E'][start+39],radius,w.max(),prof[0]/prof.max(),len(rings),np.sqrt(eig[0]/eig[-1]),strength,freq,curr,*spin])
        if start==80 and m==24 and seed==11:
            j=round(center[2]/h)+10
            axes[0,col].imshow(rho.reshape(21,21,21)[:,:,j].T,origin='lower',extent=(-6.3,6.3,-6.3,6.3),vmin=0,vmax=.9,cmap='magma')
            axes[0,col].set_title(labels[col])
            axes[0,col].set_xlabel('x')
            axes[0,col].set_ylabel('y')
            axes[1,col].plot((np.arange(len(prof))+.5)*h,prof,'o-',color='#177978')
            axes[1,col].set(xlabel='Radius from core',ylabel='Mean density',ylim=(0,.95))
with open(OUT/'results.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('run start initial_energy end_energy radius peak_density center_fraction extra_peaks axis_ratio quadrupole peak_density_quadrupole_omega mean_current Lx Ly Lz'.split())
    writer.writerows(rows)
fig.suptitle('Three fields after release  |  t = 80 to 119, common intensity scale')
fig.savefig(OUT/'comparison.png',dpi=150)
assert len(rows)==18
for row in rows[1::2]: print(row[0],np.round(row[5:13],5),round(np.linalg.norm(row[-3:]),6))
