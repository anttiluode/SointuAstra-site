"""Symmetry controls and a bounded circulation diagnostic."""
from spin import *
import csv
def rotate(q,theta):
    c,s=np.cos(theta/2),np.sin(theta/2)
    return np.concatenate([c*q[:2]-s*q[2:],s*q[:2]+c*q[2:]])
_,q,v=start(4,8,.6,11)
q,v=q.astype(float),v.astype(float)
np.testing.assert_allclose(rotate(q,2*np.pi),-q,atol=1e-12)
np.testing.assert_allclose(rotate(q,4*np.pi),q,atol=1e-12)
for angle in (1.1,2*np.pi,4*np.pi):
    a,b=rotate(q,angle),rotate(v,angle)
    np.testing.assert_allclose(dot(a,a),dot(q,q),atol=1e-12)
    np.testing.assert_allclose(force(a,b,lap(a)),rotate(force(q,v,lap(q)),angle),atol=1e-12)
# Projected spinor overlap phase on closed loops (need not be quantized).
def turns(z):
    links=(z.conj()*np.roll(z,-1,axis=-1)).sum(axis=1)
    return np.angle(links).sum(axis=-1)/(2*np.pi)
theta=np.arange(32)*2*np.pi/32
assert abs(turns(np.exp(1j*theta)[None,None,:])[0]-1)<1e-8
with open(OUT/'loops.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['run','start','plane','radius_cells','eligible','large_turns','max_abs_turn'])
    for path in sorted(OUT.glob('*.npz')):
        if path.name.startswith('1_'): continue
        q=np.load(path)['q']
        for start in [40,80]:
            z=q[start:start+40,::2]+1j*q[start:start+40,1::2]
            rho=(abs(z)**2).sum(1)
            center=np.array(np.unravel_index(rho.mean(0).argmax(),rho.shape[1:]))
            for i,j in [(0,1),(1,2),(2,0)]:
                for k in (2,3):
                    pts=np.tile(center,(32,1))
                    pts[:,i]+=np.rint(k*np.cos(theta)).astype(int)
                    pts[:,j]+=np.rint(k*np.sin(theta)).astype(int)
                    loop=z[:,:,*pts.T]
                    good=(abs(loop)**2).sum(1).min(-1)>.02*rho.mean(0).max()
                    t=abs(turns(loop[good]))
                    out.writerow([path.stem,start,str(i)+str(j),k,len(t),sum(t>.75),t.max(initial=0)])
print('rotation and positive winding controls passed')
a=np.loadtxt(OUT/'loops.csv',skiprows=1,usecols=(4,5,6),delimiter=',')
print(a[:,:2].sum(0),a[:,2].max())
