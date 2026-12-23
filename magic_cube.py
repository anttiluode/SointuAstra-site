from magic import out,np,laplace,csv
def test(T,h):
    dt=h/3
    a=np.arange(-round(12/h),round(12/h)+1,dtype='f')*h
    x,y,z=np.ix_(a,a,a)
    r=np.sqrt(x*x+y*y+z*z)
    u=-2*np.exp(-r*r/(.36*26))+.05*np.exp(-((x-2)**2+(y-.7)**2+(z+.4)**2))
    old=u.copy()
    drag=1-dt*(.001+2*np.clip((r-8)/4,0,1)**2)
    c=[]; outer=[]
    for i in range(round(160/dt)):
        if i*dt>=100:
            c.append(u.flat[u.size//2])
            outer.append(u.flat[u.size//2+round(6/h)])
        acc=(1+5*T)/(1+5*T*(1+u)**2)*laplace(u,mode='nearest')/h**2-u*(1+u)*(2+u)
        old,u=u,u+drag*(u-old)+dt**2*acc
    assert np.isfinite(c).all()
    f=np.argmax(abs(np.fft.rfft((c-np.mean(c))*np.hanning(len(c)),4096)))*2*np.pi/(4096*dt)
    return [h,T,np.std(c)*np.sqrt(5),f,np.std(outer)*np.sqrt(5)]
if __name__=='__main__':
    with open(out/'cube.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['h','T','sd','omega','sd_at_6'])
        for h in (.6,.5):
            for T in (0,.1,.2):
                row=test(T,h);writer.writerow(row);print(row,flush=True)
