import matplotlib.pyplot as plt
from magic import out,np
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
d=np.genfromtxt(out/'box.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
d=d[(d['seed']=='wave')&(d['N']==64)&(d['T']==5)]
for key,k in zip(['components05','components1','components2'],[.5,1,2]):
    axes[0].plot(d['time'],d[key],'o-',label=f'Level {k}')
axes[0].set(title='One Wave run, three counts',xlabel='Time',ylabel='Connected regions')
for ax,file,title in zip(axes[1:],['contrast','cube'],['Radial 3D, time 200 to 300','Full 3D, time 100 to 160']):
    a=np.loadtxt(out/(file+'.csv'),delimiter=',',skiprows=1)
    for h in np.unique(a[:,0]):
        s=a[(a[:,0]==h)&(a[:,1]<=.4)]
        ax.plot(s[:,1],s[:,2],'o-',label=f'Grid step {h}')
    ax.set(title=title,xlabel='Tension at matched vacuum speed',ylabel='Central oscillation SD',ylim=(0,2.6))
for ax in axes: ax.legend(fontsize=8);ax.grid(alpha=.15)
fig.savefig(out/'comparison.png',dpi=150)
