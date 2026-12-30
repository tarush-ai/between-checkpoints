"""Re-score the frozen four windows only. No new selections."""
from lib import *
archive=src('pilot')
visits=[];out={}
for row in src('selection')['cases']:
    p=row['parent'];z=archive[str(p)]
    assert z['case']==row
    visits.extend([row['event'],row['event']+20,row['quiet'],row['quiet']+20])
    signed={}
    for where in ['event','quiet']:
        a=z[where];lev=T(a['level']);move=T(a['from_start'])
        e=lev[:,0,:]
        num=T(a['sham'])
        assert num<.0008
        delta=move[:,0,:,5:7]
        pos=(delta[...,1]>.02).all((1,2));neg=(delta[...,2]<-.02).all((1,2))
        timed=(pos|neg)
        raw=(e[:,:,1,1]>0).all(1)
        clean=(e[:,:,0,1]>0).all(1)
        assert z['strides'][0 if where=='event' else 1][0]==[1,0,21,int(pos.sum()),int(neg.sum()),int(raw.sum())]
        signed[where]=dict(competent=clean.sum(),response=raw.sum(),dates=(A(21)+row[where])[timed],resolved=(timed&clean&raw).sum(),
            sham=num,max_gap=T(a['interpolation_error'])[:,0,:,5:7,0].abs().max(),
            max_change=delta[...,0].abs().max(),unrelated=move[:,1,:,5:7,0].abs().max())
    def read(key):
        v=T(z[key])[0]
        return dict(response=v[:,1],raw=v[:,2],excess=v[:,5:7],both=(v[:,1,1]>0).all())
    out[str(p)]=dict(case=row,address=I([row['unit']])[:,None]//I([1536]),within=I(row['unit'])%1536,wall=z['wall'],updates=z['verified'], 
        panels=signed,change=read('effect'),quiet=read('control'),net=read('diff'))
save(**{'pilotread.json':packout(dict(visits=I(visits).unique(),cases=out,wall=archive['wall_s'],boot=archive['boot_s'],device=archive['peak_bytes']))})
