"""Exploratory outgoing-wave diagnostic, using exp(-i omega t)."""
import json,csv
import numpy as np
from ruler_run import CASES
with open('ruler/forecast.json') as f: forecasts=json.load(f)
with open('ruler/propagation.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['case','start','second_harmonic_k_vacuum','outward_k','phase_rms','outer_to_peak'])
    for name,*_ in CASES:
        d=np.load('ruler/'+name+'.npz')
        w=2*forecasts[name]['omega']
        for lo in (100,150):
            t=d['t']; sel=(t>=lo)&(t<lo+50)
            r=d['r']; outer=(r>=5)&(r<=9.9)
            z=r*((np.hanning(sel.sum())*np.exp(-1j*w*t[sel]))@d['u'][sel])
            phase=np.unwrap(np.angle(z[outer]))
            line=np.polyfit(r[outer],phase,1)
            out.writerow([name,lo,np.sqrt(w*w-2),-line[0],np.std(phase-np.polyval(line,r[outer])),np.mean(abs(z[outer]))/max(abs(z))])
