"""Cost scenarios, no extrapolated run counted as a measurement."""
import csv,torch as t
from pathlib import Path
from metrics18 import T
from wire23 import fields
def capacity(means,blocks):
    obs=51394784;w=305579520;full=916738976
    def byteschedule(n):
        k=t.arange(1,n+1,device='cuda')
        terminal=(k==n)|(k%240==0)
        weights=(~terminal)&(k%20==0)
        a=int(terminal.sum());b=int(weights.sum())
        snapshots=305638389+a*full+b*w
        packets=29767904+n*obs
        return dict(steps=n,full=a,weights=b,native=1,genesis=1,snapshots=snapshots,packets=packets,both=int(T([snapshots,packets]).sum()))
    old=list(csv.DictReader((Path(__file__).parent/'dc21-saves.csv').open()))
    ws=T([float(r['seconds']) for r in old if r['tier']=='weights']).median()
    fs=T(2.012622572015971) # DC23 W13940 synchronous full save.
    model={}
    for line,f in means.items():
        n=29042 if line=='U' else 29052
        sched=byteschedule(n)
        r=T(f['ms'])/1000
        starts=[]
        for on in [False,True]:
            z=[q for q in blocks if q['line']==line and q['tag']=='service' and q['on']==on]
            a=T([q['child_s']-q['seconds'] for q in z])
            starts.append(a.mean())
        # Use a weights save as proxy for initial native save, one measured P2
        # increment for genesis. Final short interval ends in a real full save.
        elapsed=(n-1)*r+t.stack(starts)+ws*(1+sched['weights'])+fs*sched['full']+T([0,1])*(r[1]-r[0])
        pair=t.stack(starts).sum()+259*r.sum()+2*(12*ws+fs)
        model[line]=dict(schedule=sched,projected_h=(elapsed/3600).tolist(),projected_usd=(elapsed*4.162962962962962/3600).tolist(),
            six_pairs_s=float(6*pair),six_pairs_usd=float(6*pair*4.162962962962962/3600),
            one_pair_s=float(pair),pair_bytes=sched['both']+sched['snapshots'],
            pair_h=float(elapsed.sum()/3600),pair_usd=float(elapsed.sum()/3600*4.162962962962962),
            incoming_obs_Bps=float(obs/r[1]),two_slot_zero_drain_s=float(2*r[1]),
            optimistic_h=(r*n/3600).tolist(),base_cost_s=t.stack(starts).tolist(),target_2h=bool(elapsed[1]<=7200))
    assert model['D']['schedule']['both']==2012025167253
    # 20 warm plus 240 measured crosses 13 regular saves including one full per arm.
    state=12*w+full
    single=260*obs+2*state
    pilot=60*obs+6*w
    table=[]
    for name,v in fields(1).items():
        costs=T(v['bytes'])*T([3,1,24,27,60,260,29052])
        table.append(dict(name=name,bytes=v['bytes'],phase=v['phase'],shape=v['shape'],dtype=v['dtype'],
            **dict(zip(['measured_arm','warm_arm','service','retained','default_pilot','full_member','strict_trajectory'],map(int,costs.tolist())))))
    return dict(fields=table,model=model,weight_s=float(ws),full_s=float(fs),initial_free=111883304960,safety_floor=110000000000,
       headroom=1883304960,pinned=2*obs,spent_packets=27*obs,pilot_one_pair=pilot,held_one_pair=single,
       six_held=6*single,two_lines_min=12*single,accounting='20/240 schedule. Minimum packet and save bytes, excludes manifests, retries, analysis and safety margin.')
