"""Exclude BC1 sources before assigning new disjoint domains. No BC1 scores."""
from common11 import *
from engine25 import copybank
import lexical25 as L
def run(item):
    chunks,used,old=L.make()
    assert [old[i]['eligible'] for i in range(4)]==[True,True,True,False]
    print('reconstructed domains',len(used),flush=True)
    splits=[('C0',0,256),('CA',256,512),('CB',512,768),('A',768,1024),('B',1024,1280)]
    data={};support=[]
    for j in [1,2,0]:
        bank=[]
        for i in (1,0):
            raw=chunks[2*j+i]
            raw=raw[~t.isin(raw[:,1],used)]
            q=L.unique(L.roundtrip(raw[at(len(raw),252501+2*j+i)],j))
            assert len(q)>=640,(i,j,len(q))
            bank.append(q[:640])
            used=t.cat([used,q[:640,1]])
            assert used.unique().numel()==len(used)
            support.append(dict(task=j,direction=i,n=len(q),kept=640))
        z=t.stack(bank[::-1],1).flatten(0,1)
        for part,a,b in splits:
            s=z[a:b];left=s[:,3:35].clone();right=left.clone()
            left[:,-1],right[:,-1]=L.TOKENS[j]
            data[str(j)+part]=dict(x=t.cat([left,right]),target=s[:,35].clone(),foil=None,sign=1-2*(ar(b-a)%2))
    for j,(part,a,b) in enumerate(splits):
        data['4'+part]=copybank(252530+j,b-a)
    assert t.cat([data['4'+p]['x'][:256,:25] for p,_,_ in splits]).unique(dim=0).size(0)==1280
    return dict(previous=old,disjoint_domains=used.numel(),support=support,parts=splits),data
