"""307 Magic Box field audit. No GUI, agents or nested simulations."""
import numpy as np
from scipy.ndimage import laplace,binary_opening,label
from pathlib import Path
import csv
out=Path('magic');out.mkdir(exist_ok=True)
def count(y,level):
    lab,n=label(binary_opening(y>level))
    return np.count_nonzero(np.bincount(lab.ravel())[1:]>=10)
def replay(name,n,T):
    x,y,z=np.ix_(*([np.arange(n)-n//2]*3))
    if name=='sphere': a=2*np.exp(-.5*((np.sqrt(x*x+y*y+z*z)-n/3)/(n/10))**2)
    if name=='torus': a=2*np.exp(-.5*((np.sqrt(x*x+y*y)-n/3)**2+z*z)/(n/8)**2)
    if name=='wave': a=np.sin(x*8*np.pi/n)*np.sin(y*8*np.pi/n)*np.sin(z*8*np.pi/n)
    a=a.astype('f'); old=a.copy(); rows=[]
    for i in range(401):
        if i in (0,20,50,100,200,400):
            rows.append([name,n,T,i/10,*[count(a,l) for l in (.5,1,2)],(a>64/n).mean()])
        L=laplace(a,mode='nearest' if name=='wave' else 'wrap')
        old,a=a,a+.9999*(a-old)+.01*(L/(1+T*a*a+1e-6)+a*(1-.2*a*a))
    return rows
def pulse(h,w,kind,R=8,shift=0):
    dt=.1*min(1,2*h)
    axis=np.arange(-round(R/h),round(R/h)+1,dtype='f')*h
    x,y,z=np.ix_(axis,axis,axis)
    r=np.sqrt((x-shift)**2+y*y+z*z)
    damp=.001+2*np.clip((np.sqrt(x*x+y*y+z*z)-R+2)/2,0,1)**2
    a=np.float32(np.sqrt(5))*(1-2*np.exp(-(r/w)**2))
    old=a.copy(); center=[]; sample=[]
    for i in range(round(80/dt)):
        if i%round(.1/dt)==0:
            line=a[:,len(axis)//2,len(axis)//2]
            center.append(np.interp(shift,axis,line))
            if i*dt>=40: sample.append(line.copy())
        c=1/(1+5*a*a+1e-6) if kind=='lens' else (1/26 if kind=='matched' else 1.)
        L=laplace(a,mode='nearest')/h**2
        old,a=a,a+(1-damp*dt)*(a-old)+dt**2*(c*L+a*(1-.2*a*a))
    t=np.arange(len(center))*.1
    s=np.array(center)[t>=40]
    f=np.argmax(abs(np.fft.rfft((s-s.mean())*np.hanning(len(s)),4096)))*2*np.pi/409.6
    sd=np.std(sample,axis=0)
    return [h,w,kind,R,shift,s[:200].std(),s[200:].std(),f,sd[abs(axis-shift)<2].max(),sd[(abs(axis-shift)>=3)&(abs(axis-shift)<=5)].mean()],center
if __name__=='__main__':
    with open(out/'box.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['seed','N','T','time','components05','components1','components2','display_fraction'])
        for name in ('wave','torus','sphere'):
            for n in (32,64):
                for T in (5,0): writer.writerows(replay(name,n,T))
    traces=[]
    with open(out/'pulse.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['h','width','law','R','offset','sd40','sd60','omega','inner_max','outer_mean'])
        for h in (1,.5,.25):
            for w in (.6,2.8):
                for kind in ('lens','matched','fast'):
                    row,c=pulse(h,w,kind);writer.writerow(row);traces.append(c)
                    print(row[:3],np.round(row[5:],3),flush=True)
    np.save(out/'traces.npy',traces)
