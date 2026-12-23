"""Hold width divided by vacuum speed fixed. Probe varying lens contrast."""
from magic import np,out,csv
def sweep(h):
    dt=h/10
    T=np.array([0,.01,.03,.05,.1,.2,.4,.8,1.6,3.2,5])[:,None]
    r=np.arange(h,64,h)
    drag=.001+2*np.maximum(0,(r-49)/15)**2
    u=np.tile(-2*r*np.exp(-(r/(.6*np.sqrt(26)))**2),(len(T),1))
    old=u.copy(); samples=[]
    for i in range(round(300/dt)):
        y=u/r
        if i%round(.1/dt)==0: samples.append(np.stack([(4*y[:,0]-y[:,1])/3,y[:,round(8/h)-1]]))
        L=-2*u;L[:,1:]+=u[:,:-1];L[:,:-1]+=u[:,1:]
        c=(1+5*T)/(1+5*T*(1+y)**2)
        acc=c*L/h**2-u*(1+y)*(2+y)
        old,u=u,u+(1-drag*dt)*(u-old)+dt**2*acc
    data=np.array(samples)*np.sqrt(5)
    assert np.isfinite(data).all()
    for i,t in enumerate(T[:,0]):
        x=data[2000:,0,i]
        omega=np.argmax(abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),8192)))*2*np.pi/819.2
        yield [h,t,x.std(),omega,data[2000:,1,i].std()]
if __name__=='__main__':
    with open(out/'contrast.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['h','T','sd','omega','sd_at_8'])
        for h in (.2,.1):
            for row in sweep(h): writer.writerow(row);print(np.round(row,4))
