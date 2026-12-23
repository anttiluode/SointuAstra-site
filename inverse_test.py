from inverse import *
def test(n,trials):
    best=json.loads((out/'frozen.json').read_text())
    T,A,g=best['flow']
    labels=['scalar','same_no_phase','flow','shuffled','GOE','GUE']
    results=[]; raw=[]
    for seed in range(100*n,100*n+trials):
        rng=np.random.default_rng(seed+12345)
        st=field(n,seed,T,A)
        control=field(n,seed,*best['scalar'][:2])
        mix=(st[0],rng.permutation(st[1].ravel()).reshape(st[1].shape),st[2])
        spectra=[spectrum(control,0),spectrum(st,0),spectrum(st,g),spectrum(mix,g)]
        if len(results)==0:
            np.testing.assert_allclose(spectrum(st,g,'gradient'),spectra[1],atol=1e-10,rtol=0)
            np.testing.assert_allclose(spectrum(st,-g),spectra[2],atol=1e-10,rtol=0)
        for complex_ in [False,True]:
            M=rng.normal(size=(n**3,n**3))
            if complex_: M=M+1j*rng.normal(size=M.shape)
            spectra.append(eigvalsh(M+M.T.conj())[n**3//5:4*n**3//5])
        raw.append(spectra)
        results.append([stats(e) for e in spectra])
    d=np.array(results)
    np.savez_compressed(out/f'test{n}.npz',data=d,spectra=raw,labels=labels)
    for name,x in zip(labels,d.transpose(1,0,2)):print(n,name,np.round(score(x),4),flush=True)
if __name__=='__main__':
    test(7,40)
    test(9,24)
