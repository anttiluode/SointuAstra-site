"""Phenomenological pressure times occupied volume, not derived from PhiWorld."""
import numpy as np,csv
from family import out,find_peaks
def test(h,dt):
    r=np.arange(h,80,h)
    drag=1-2*dt*np.maximum(0,(r-65)/15)**2
    P=np.array([0,.005,.02,.05,.055,.06,.065,.07,.075,.08,.085,.09,.095,.1,.2,.4])
    u=np.tile(-2*r*np.exp(-(r/2.8)**2),(len(P),1))
    old=u.copy()
    samples=[]
    for i in range(round(1200/dt)):
        t=i*dt
        y=u/r
        if i%round(.16/dt)==0: samples.append(y[:,:round(12/h)].astype('f'))
        L=-2*u
        L[:,1:]+=u[:,:-1]
        L[:,:-1]+=u[:,1:]
        ramp=np.clip(min((t-200)/100,(800-t)/100),0,1)
        acc=L/h**2/(1+.1*y*y)-u*(1+y)*(2+y)-4*ramp*P[:,None]*u*y*y/(1+y**4)**2
        old,u=u,u+drag*(u-old)+dt**2*acc
    samples=np.asarray(samples)
    x=r[:samples.shape[-1]]
    rows=[]
    for lo in (400,600,900,1050):
        s=samples[round(lo/.16):round((lo+150)/.16)]
        for p,v in zip(P,s.transpose(1,0,2)):
            z=v.std(0)
            power=(x*z)**2
            volume=4*np.pi*h*np.sum(x*x*np.mean(v**4/(1+v**4),axis=0))
            radius=np.sqrt(np.sum(power*x*x)/sum(power))
            omega=np.argmax(abs(np.fft.rfft((v[:,0]-v[:,0].mean())*np.hanning(len(v)),16384)))*2*np.pi/(16384*.16)
            rows.append([lo,p,z[0],radius,volume,omega,len(find_peaks(power,prominence=.05*power.max())[0])])
    with open(out/f'pressure{h}.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['start','pressure','sd','rms_radius','occupied_volume','omega','peaks'])
        writer.writerows(rows)
    print(h,np.array(rows)[7:14].round(3),np.array(rows)[-7:,2].round(3))
if __name__=='__main__':
    test(.2,.08)
    test(.1,.04)
