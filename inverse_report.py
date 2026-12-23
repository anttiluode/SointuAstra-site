from inverse import *
import matplotlib.pyplot as plt
def variance(e):
    i=np.arange(len(e))
    x=np.polynomial.Polynomial.fit(e,i,3)(e)[30:-30]
    assert np.all(np.diff(x)>0)
    pos=np.linspace(x[0],x[-1]-10,3000)
    return np.var(np.searchsorted(x,pos+10)-np.searchsorted(x,pos))
fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
x=edges[:-1]+.075
rows=[]
for n in [7,9]:
    a=np.load(out/f'test{n}.npz')
    labels=list(a['labels'])
    for j,label in enumerate(labels):
        d=a['data'][:,j]
        var=np.array([variance(e) for e in a['spectra'][:,j]])
        rows.append([n,label,len(d),*score(d),d[:,0].std(ddof=1)/np.sqrt(len(d)),var.mean()])
        if n==9 and label in ('flow','same_no_phase','shuffled'):
            ax[0].plot(x,d[:,1:].mean(0),'o',ms=4,label={'flow':'Local phase coupling','same_no_phase':'Same field, no phase','shuffled':'Shuffled phases'}[label])
    dif=a['data'][:,2,0]-a['data'][:,3,0]
    print('paired r change, SE',n,dif.mean(),dif.std(ddof=1)/np.sqrt(len(dif)))
z=np.load('zeros.npy')
d=np.array([stats(e) for e in np.array_split(z,10)])
rows.append([0,'zeros',10,*score(d),d[:,0].std(ddof=1)/np.sqrt(10),np.mean([variance(e) for e in np.array_split(z,10)])])
with open(out/'validation.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['n','model','samples','r','error_GUE','error_GOE','se_r','variance10']);w.writerows(rows)
ax[0].plot(x,gue,'k-',label='Unitary prediction')
ax[0].plot(x,goe,'k--',label='Orthogonal prediction')
ax[0].set(xlabel='Separation in mean spacings',ylabel='Pair density',title='Local spacing on fresh 9? fields')
ax[0].legend(fontsize=8,loc='lower right')
sub=[rows[i] for i in [7,8,9,11,12]]
bars=ax[1].bar(['No phase','Local','Shuffled','GUE','Zeta'],[r[-1] for r in sub],color=['#d18a37','#007f80','#7486b3','#55616a','#944964'])
ax[1].bar_label(bars,fmt='%.3f')
ax[1].set(ylim=(0,1.2*max(r[-1] for r in sub)),title='Longer range on the same spectra',ylabel='Count variance in ten mean spacings')
fig.savefig(out/'comparison.png',dpi=150)
