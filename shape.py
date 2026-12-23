"""Shape diagnostic only. The field has no probability interpretation."""
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
x=np.linspace(0,12,1201)
H=x*x*(2-x)**2*np.exp(-x)
ax.plot(x,H/H.max(),color='black',label='Hydrogen 2s reference')
for path in sorted(Path('.').glob('*_False.csv')):
    r,s=np.loadtxt(path,skiprows=1,delimiter=',').T
    q=(r*s)**2
    q/=q.max()
    peaks=find_peaks(q,prominence=.05)[0]
    print(path,r[peaks])
    ax.plot(r,q,'.-',label=path.stem.split('_False')[0])
ax.set(xlim=(0,12),ylabel='Fraction of own maximum',xlabel='Radius in separate units (simulation units or Bohr radii)',title='One peak in the field proxy, two in hydrogen 2s')
ax.legend()
fig.savefig('shape.png',dpi=150)
