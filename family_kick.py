"""Baseline and velocity kicks from the same pre-kick state."""
from family import np,out
def test(h,R,dt,tag,end=10000):
    r=np.arange(h,R,h)
    drag=1-2*dt*np.maximum(0,(r-R+15)/15)**2
    kicks=np.array([0.,-.1,-.03,.03,.1])
    u=np.tile(-2*r*np.exp(-(r/2.8)**2),(len(kicks),1))
    prev=u.copy()
    trace=[]
    for i in range(round(end/dt)):
        if i==round(800/dt):
            prev-=dt*kicks[:,None]*r*np.exp(-(r/2)**2)
        y=u/r
        if i%round(.16/dt)==0:
            trace.append(np.stack([(4*y[:,0]-y[:,1])/3,y[:,round(12/h)-1],y[:,round(22/h)-1]],axis=-1))
        L=-2*u
        L[:,1:]+=u[:,:-1]
        L[:,:-1]+=u[:,1:]
        acc=L/h**2/(1+.1*y*y)-u*(1+y)*(2+y)
        prev,u=u,u+drag*(u-prev)+dt**2*acc
    trace=np.array(trace)
    assert np.isfinite(trace).all()
    np.savez_compressed(out/(tag+'.npz'),trace=trace.astype('f'),kick=kicks)
    sd=trace[:,:,0].reshape(-1,625,len(kicks)).std(1)
    print(tag,100*(1+np.max(np.where(sd>.3,np.arange(len(sd))[:,None],-1),axis=0)),sd[-1],flush=True)
if __name__=='__main__':
    test(.2,60,.08,'kick')
    test(.1,60,.04,'kickfine')
