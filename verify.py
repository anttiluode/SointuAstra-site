from astra import *

for name in ("prime","integer","random"):
    q={"prime":np.log(P),"integer":np.log(np.arange(2,11)),
       "random":np.sort(np.random.default_rng(77).uniform(np.log(2),np.log(23),9))}[name]
    t,S,_=system(q)
    np.testing.assert_allclose(t[2::3],q)
    e=np.loadtxt(name+".txt")
    assert np.all(np.diff(e)>0)
    U=S[None]*np.exp(1j*e[:,None,None]*t)
    residual=np.min(abs(np.linalg.eigvals(U)-1),axis=1).max()
    print(name,len(e),residual)
    assert residual<3e-7
    z=np.loadtxt("nearest.csv",skiprows=1,delimiter=",")
    np.testing.assert_allclose(nearest(e,z[:,0]),z[:,["zero","prime","integer","random"].index(name)],rtol=0,atol=1e-8)
