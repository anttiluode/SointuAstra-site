"""Check phase propagation across radii 4 to 14 in selected cases."""
from discovery import np,out,run
def test():
    z=np.load(out/'main.npz')
    keep=np.where(np.load(out/'blocks.npz')['active'][:,4:].all(1))[0]
    ids=np.r_[tuple(keep[z['params'][keep,5]==t][:12] for t in (0,.05,.1,.2))]
    y=run(z['params'][ids],dense=True)[:,600:]
    t=np.arange(600)*.2
    r=np.arange(4,14.01,.5)
    c=z['data'][ids,600:,0]
    w=2*np.pi*np.argmax(abs(np.fft.rfft((c-c.mean(1,keepdims=True))*np.hanning(600),8192)),1)/(8192*.2)
    a=np.einsum('it,itr->ir',np.hanning(600)*np.exp(-2j*w[:,None]*t),y-y.mean(1,keepdims=True))
    phase=np.unwrap(np.angle(a),axis=1)
    fit=np.polyfit(r,phase.T,1)
    rms=np.std(phase-fit[0,:,None]*r,axis=1)
    k=-fit[0]
    pred=np.sqrt(4*w*w-2)
    np.savetxt(out/'propagation.csv',np.c_[ids,w,k,pred,rms],delimiter=',',header='row_index,omega,k_out,k_vacuum,phase_rms',comments='')
    print('outward',sum(k>0),'clean',sum((k>0)&(rms<.3)),'median relative error',np.median(abs(k/pred-1)))
if __name__=='__main__': test()
