"""Fine radial control in the same 3D continuum equation as the 307 pulse test."""
from magic import np,out,csv
def test(h):
    dt=h/4
    r=np.arange(h,24,h)
    drag=.001+2*np.maximum(0,(r-18)/6)**2
    w=np.repeat([.6,2.8],3)
    u=-2*r*np.exp(-(r/w[:,None])**2)
    old=u.copy(); samples=[]
    for i in range(round(80/dt)):
        y=u/r
        if i%round(.1/dt)==0: samples.append(np.stack([(4*y[:,0]-y[:,1])/3,y[:,round(5/h)-1]]))
        L=-2*u
        L[:,1:]+=u[:,:-1];L[:,:-1]+=u[:,1:]
        c=1/(1+25*(1+y)**2+1e-6)
        c[1::3]=1/26;c[2::3]=1
        acc=c*L/h**2-u*(1+y)*(2+y)
        old,u=u,u+(1-drag*dt)*(u-old)+dt**2*acc
    data=np.array(samples)*np.sqrt(5)
    assert np.isfinite(data).all()
    for i in range(6):
        x=data[400:,0,i]
        omega=np.argmax(abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),4096)))*2*np.pi/409.6
        yield [h,w[i],('lens','matched','fast')[i%3],x.std(),omega,data[400:,1,i].std()]
if __name__=='__main__':
    with open(out/'radial.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['h','width','law','sd','omega','sd_at_5'])
        for h in (.2,.1,.05,.025):
            for row in test(h): writer.writerow(row);print(*row[:3],np.round(row[3:],3))
