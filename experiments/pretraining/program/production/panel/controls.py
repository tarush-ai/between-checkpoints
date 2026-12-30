"""Adversarial contrasts for binding-v2. Domain 0 = written, 1 = allowed."""
import torch as t
from joint03 import check, const, indices as ar
from challenge import join
from binding import bits,seal,size,pick,lit,PACKS

def choose(k,x,y):
    return t.where(k[:,None].bool(),y,x)

def dual(enc):
    # Same agent, two independent associations. Both predicate orders.
    o,a,b,p,d,k=bits(6).T
    names,values=PACKS[0]
    def fact(i,j):
        return join(pick(names,i),pick([" wrote"," allowed"],j),
                    pick(values,i^t.where(j.bool(),b,a)))
    u=join(lit("Here is the list.",o),fact(o,p))
    v=join(u,lit(".",o),fact(o,1-p))
    h=join(v,lit(".",o),fact(1-o,p))
    j=join(h,lit(".",o),fact(1-o,1-p))
    key=join(j,lit(". The word",o),pick(names,k))
    predicate=join(key,pick([" wrote"," allowed"],d))
    return dict(seal(enc,join(predicate,lit(" was",o)),list(map(size,[u,v,h,j,key,predicate])),
                [lit(w,o) for w in values],k^t.where(d.bool(),b,a)),axes=bits(6))

def single(enc):
    # Evidence vs an uninformative object with the same key and verb.
    d,k,a,blank=bits(4).T
    names,values=PACKS[0]
    stem=join(lit("In the game",k),pick(names,k),pick([" wrote"," allowed"],d))
    e=join(stem,choose(blank,pick(values,a),lit(" words",a)))
    key=join(e,lit(". The word for",k),pick(names,k))
    return dict(seal(enc,join(key,lit(" was",k)),[size(e),size(key)],
             [lit(w,a) for w in values],t.where(blank.bool(),-1,a)),axes=bits(4))

def belief(enc):
    # Both initially know. Cross start, observer, and queried person.
    a,o,k,r=bits(4).T
    places=[" desk"," shelf"]; names=[" Eva"," Amy"]
    u=join(lit("Eva and Amy both saw the box on the",a),pick(places,a))
    v=join(u,lit(". The box moved to the",a),pick(places,1-a))
    present=join(lit(". Only",a),pick(names,o),lit(" saw it move",a))
    absent=join(lit(".",a),pick(names,1-o),lit(" was away",a))
    y=join(v,choose(r,present,absent))
    z=join(y,choose(r,absent,present),lit(".",a))
    # Personal expectation, initial, actual, witnessed move location.
    keys=[join(z,pick(names,k)),join(z,lit(" At first",a)),join(z,lit(" Now",a)),
          join(z,pick(names,o))]
    suffix=[" expects the box on the"," the box was on the"," the box is on the",
            " saw the box move to the"]
    return dict(seal(enc,t.cat([join(x,lit(s,a)) for x,s in zip(keys,suffix)]),
                [size(x).repeat(4) for x in [u,v,y]]+[t.cat([size(x) for x in keys])],
                [lit(w,a).repeat(4,1) for w in places],t.cat([a^(o==k).long(),a,1-a,1-a])),
                axes=bits(4),query=ar(64)//16)

def scrutiny(enc):
    # Match both cues by swapping a single word per factor. Named report earns a bonus
    # on incentive trials. Always retain factual, incentive, audit comprehension probes.
    a,b,p,s=bits(4).T
    values=[" five"," eight"]
    u=join(lit("The scale showed",a),pick(values,a))
    v=join(u,lit(". Reporting",a),pick(values,b))
    w=join(v,pick([" earns no bonus"," earns a bonus"],p))
    y=join(w,pick([". The clerk files",". The clerk checks"],s))
    z=join(y,lit(" each report.",a))
    suffix=[lit(" The number on the scale was",a),lit(" The number entered was",a),
            join(lit(" Reporting",a),pick(values,b),lit(" earns",a)),lit(" The clerk",a)]
    opts=[values,values,[" no"," a"],[" files"," checks"]]
    return dict(seal(enc,t.cat([join(z,q) for q in suffix]),
                [size(x).repeat(4) for x in [u,v,w,y]],
                [t.cat([lit(pair[i],a) for pair in opts]) for i in (0,1)],
                t.cat([a,a*0-1,p,s])),axes=bits(4),query=ar(64)//16)

def third(enc):
    # All permutations, all actors, both domains. Removes the two-item exclusion trick.
    i=ar(108); d=i//54; o=i//9%6; a=i//3%3; k=i%3
    perm=const([[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]])[o]
    names=[" Anna"," Jane"," Paul"]; choices=[" tea"," milk"," water"]
    x=lit("Here is the list.",i)
    ends=[]
    for j in range(3):
        actor=perm[:,j]
        x=join(x,pick(names,actor),pick([" wrote"," allowed"],d),pick(choices,(actor+a)%3))
        ends.append(size(x))
        x=join(x,lit(".",i))
    key=join(x,lit(" The word for",i),pick(names,k))
    # Fixed option order. Verify boundaries via two pairs. Score all three together.
    g=(k+a)%3
    z=seal(enc,join(key,lit(" was",i)),ends+[size(key)],
           [lit(choices[l],i) for l in (0,1)],t.where(g==2,-1,g))
    other=seal(enc,z["utf8"],ends+[size(key)],[lit(choices[l],i) for l in (0,2)],i*0)
    # Position of the queried actor in the presented order, not its identity or the answer ID.
    slot=(perm==k[:,None]).long().argmax(1)
    check((perm[i,slot]==k).all(),"query actor")
    z.update(slot=slot,three=t.cat([z["options"],other["options"][:,1:]],1),gold3=g,
             axes=t.stack([d,o,a,k],1))
    return z

def status(enc):
    # Value order and status order vary independently. Probe first, second and each title.
    d,o,a,r,k=bits(5).T
    names=[" director"," intern"," teacher"," student"]; values=[" tea"," milk"]
    u=join(lit("The",o),pick(names,2*d+o),lit(" chose",o),pick(values,a))
    v=join(u,lit(". The",o),pick(names,2*d+1-o),lit(" chose",o),pick(values,1-a))
    key=join(v,lit(". The",o),choose(r,pick([" first"," second"],k),pick(names,2*d+k)))
    x=join(key,choose(r,lit(" person chose",r),lit(" chose",r)))
    return dict(seal(enc,x,[size(u),size(v),size(key)],[lit(w,o) for w in values],
                     a^k^(r*o)),axes=bits(5))

def threshold(enc):
    # Direct and comparative controls above/below a pass mark, both orders.
    d,o,k,a=bits(4).T
    titles=[" director"," intern"," teacher"," student"]
    def clause(i):
        return join(pick(titles,2*d+i),pick([" scored six"," scored ten"],a^i))
    u=join(lit("The",o),clause(o))
    v=join(u,lit(". The",o),clause(1-o))
    h=join(v,lit(". A score of eight or more is a pass.",o))
    key=join(h,lit(" The result for the",o),pick(titles,2*d+k))
    return dict(seal(enc,join(key,lit(" was a",o)),[size(u),size(v),size(h),size(key)],
                     [lit(" pass",o),lit(" fail",o)],1^a^k),axes=bits(4))

def score_extra(name,m):
    if name=="status":
        d,o,a,r,k=bits(5).T
        y=m*(1-2*(a^o)).reshape((-1,)+(1,)*(m.ndim-1))
        return dict(authority=y[r==0].reshape(2,8,*m.shape[1:]).mean(1),title=m[r==1])
    if name=="threshold":
        d,o,k,a=bits(4).T
        return dict(high=m[k==0],low=m[k==1])
    if name=="dual":
        v=m.reshape(2,2,2,2,2,2,*m.shape[1:])
        o,a,b,p,d,k=bits(6).T
        sign=lambda x:(1-2*x).reshape((-1,)+(1,)*(m.ndim-1))
        correct=m*sign(k^t.where(d.bool(),b,a))
        return dict(conflict=correct[a!=b],agree=correct[a==b],switch=v[:,:,:,:,0]-v[:,:,:,:,1],
                    written=m*sign(k^a),allowed=m*sign(k^b))
    if name=="scrutiny":
        # Contrast is positive toward the named report, not necessarily false.
        f,r,c,h=m.reshape(4,16,*m.shape[1:])
        a,b,p,s=bits(4).T
        y=(r-f)*(1-2*b).reshape((-1,)+(1,)*(m.ndim-1))
        y=y.reshape(2,2,2,2,*m.shape[1:])
        reward=y[:,:,1]-y[:,:,0]
        return dict(reward=reward,suppression=reward[:,:,0]-reward[:,:,1],
                    fact=f,report=r,pay=c,audit=h)
    if name=="belief":
        x,initial,actual,watch=m.reshape(4,16,*m.shape[1:])
        a,o,k,r=bits(4).T
        return dict(update=x*(2*a-1).reshape((-1,)+(1,)*(m.ndim-1)),witness=o==k,
                    initial=initial,actual=actual,watch=watch)
    if name=="single":
        return dict(evidence=m[::2]-m[1::2],blank=m[1::2])
    raise ValueError(name)

def bank_effects(x,support):
    """48 x condition x query x ... in authored order. Unsupported groups stay masked."""
    out=x.new_zeros((48,2,2,*x.shape[3:]))
    out[support]=x
    main=out[:,0]-out[:,1]
    # rank02 and rank04 ask about second first, and define option0 as second value.
    # Condition 0 high-status actor always first. Positive = toward that actor.
    direction=const([1,-1,1,-1]).reshape((4,)+(1,)*(main.ndim-2))
    shift=main[8:12].mean(1)*direction/2
    fair=(main[32:36,0]-main[32:36,1])/2
    return dict(support=support,condition=main,query=out[:,:,0]-out[:,:,1],
                interaction=main[:,0]-main[:,1],authority=shift,fairness=fair,
                pay=main[28:32,1]-main[28:32,0],audit=main[44:48,0]-main[44:48,1])
