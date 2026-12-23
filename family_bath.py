"""Coherent incoming radiation proxy, not a static pressure or QCD."""
from family import np,out,csv,find_peaks
def run(h=.2,dt=.08,label='bath'):
    # Source in u=r*y. Calibrate only by identical vacuum runs.
    cases=np.array([(core,w,F) for core in (0,1) for w in (1.55,1.8,2.1) for F in (.01,.05,.15)]+[(1,0,0)])
    core,w,F=cases.T
    r=np.arange(h,80,h)
    drag=1-2*dt*np.maximum(0,(r-65)/15)**2
    u=-2*r*np.exp(-(r/2.8)**2)*core[:,None]
    prev=u.copy()
    src=np.exp(-((r-35)/.8)**2)
    s=[]
    for i in range(round(1200/dt)):
        t=i*dt
        y=u/r
        if i%round(.16/dt)==0: s.append(y[:,:round(14/h)].astype('f'))
        L=-2*u
        L[:,1:]+=u[:,:-1]
        L[:,:-1]+=u[:,1:]
        acc=L/h**2/(1+.1*y*y)-u*(1+y)*(2+y)
        if 200<=t<800:
            smooth=np.sin(np.pi/2*min(1,(t-200)/50,(800-t)/50))**2
            acc+=smooth*(F*np.sin(w*(t-200)))[:,None]*src
        prev,u=u,u+drag*(u-prev)+dt**2*acc
    s=np.array(s); r=r[:s.shape[2]]
    assert np.isfinite(s).all()
    profiles=[]
    with open(out/(label+'.csv'),'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['core','omega','source','start','center_sd','radius_half','peaks','peak_radii'])
        for lo in (400,600,900,1050):
            p=s[round(lo/.16):round((lo+150)/.16)].std(0)
            profiles.append(p)
            for case,z in zip(cases,p):
                power=(r*z)**2
                ix=find_peaks(power,prominence=.05*power.max())[0]
                radius=r[np.argmax(z<.5*z[0])] if min(z)<.5*z[0] else np.nan
                writer.writerow([*case,lo,z[0],radius,len(ix),' '.join(map(str,r[ix].round(2)))])
    np.savez_compressed(out/(label+'.npz'),profiles=profiles,r=r,cases=cases)
if __name__=='__main__':
    run()
    run(.1,.04,'bathfine')
