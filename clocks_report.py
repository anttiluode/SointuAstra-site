import numpy as np
from clocks_single import out,csv,rate
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
rows=[]
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for path in sorted(out.glob('pair*.npz')):
    d=np.load(path); z=d['z']; u=d['line']; t=np.arange(len(u))*float(d['dt'])
    _,gap,ph,w,h,full,B=path.stem.split('_')
    local=[]
    for start in range(0,round(len(t)*float(d["dt"])),20):
        take=(t>=start)&(t<start+20)
        sd=u[take].std(0)
        idx=find_peaks(sd,height=.3,prominence=.15,distance=round(3/float(h)))[0]
        sep=diff=f1=f2=np.nan
        shells=0
        if len(idx)==2:
            l,r=idx
            sep=z[r]-z[l]
            a,b=u[take][:,idx].T
            f1,f2=rate(t[take],a),rate(t[take],b)
            wave=np.exp(-1j*1.25*t[take])*np.hanning(len(a))
            diff=np.angle((wave@b)*np.conj(wave@a))/(2*np.pi)
            for x in (sd[:l+1][::-1],sd[r:]):
                x=x[:round(8/float(h))+1]
                weight=(x*np.arange(len(x)))**2
                shells+=max(0,len(find_peaks(weight,prominence=.05*weight.max())[0])-1)
        local.append([start+10,len(idx),sep,diff,f1,f2,shells])
        rows.append([path.stem,*local[-1]])
    x=np.array(local)
    print(path.stem, np.round(x[[0,5,-1],2],2),np.round(x[[0,5,-1],3],2),int(x[:,6].sum()),''.join(str(int(v)) for v in x[:,1]))
    if (gap,w,h,full,B)==('12','2.8','0.4','1','32'):
        ax=axes[['0','0.25','0.5'].index(ph)]
        ax.imshow(np.abs(u),extent=[z[0],z[-1],240,0],aspect='auto',cmap='inferno',vmin=0,vmax=1.6)
        ax.set(title=f'Initial offset {ph} turn',xlabel='Position along pair axis',ylabel='Time',xlim=(-21,21))
with open(out/'summary.csv','w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['case','time','peaks','distance','relative_turn','omega_left','omega_right','extra_axial_peaks']);writer.writerows(rows)
fig.savefig(out/'pair.png',dpi=150)
