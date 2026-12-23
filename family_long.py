from family import evolve,np
pairs=np.array([[2,2.8],[2.6,2.8],[2.8,3.4],[1.6,3.4],[1.8,2.4],[1.2,3.6]])
if __name__=='__main__':
    for name,h,R,dt in [('long',.2,60,.08),('fine',.1,60,.04),('far',.2,120,.08)]:
        result=evolve(pairs,4000,h,R,dt,tag=name)
        print(name,result[-6:,3:6],flush=True)
