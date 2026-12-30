"""Counterbalanced arbitrary source key. Three intervening swaps keep the query literal."""
import torch as t
from joint03 import indices as ar
from challenge import join
from binding import bits,seal,size,pick,lit,PACKS

def mapped(enc):
    # Public/private vs color-coded lists, mapping bit, order, two independent
    # actor-value assignments, predicate order, asked list, asked actor.
    f=bits(8)
    domain,m,o,a,b,p,d,k=f.T
    labels=[" public"," private"," red"," blue"]
    names,values=PACKS[0]
    def clause(i,j):
        return join(pick(names,i),pick([" wrote"," allowed"],j),
                    pick(values,i^t.where(j.bool(),b,a)))
    def rule(i):
        return join(lit("The",o),pick(labels,domain*2+i),
                    pick([" list shows the word written"," list shows the word allowed"],i^m))
    u=rule(m*0)
    v=join(u,lit(". ",o),rule(m*0+1))
    h=join(v,lit(".",o),clause(o,p))
    y=join(h,lit(".",o),clause(o,1-p))
    z=join(y,lit(".",o),clause(1-o,p))
    w=join(z,lit(".",o),clause(1-o,1-p))
    who=join(w,lit(". For",o),pick(names,k))
    key=join(who,lit(" the",o),pick(labels,2*domain+d))
    pred=d^m
    g=k^t.where(pred.bool(),b,a)
    x=seal(enc,join(key,lit(" word was",o)),[size(s) for s in [u,v,h,y,z,w,who,key]],
           [lit(word,o) for word in values],g)
    return dict(x,axes=f)

def split(x):
    f=bits(8)
    domain,m,o,a,b,p,d,k=f.T
    s=(1-2*(k^t.where((d^m).bool(),b,a))).reshape((-1,)+(1,)*(x.ndim-1))
    conflict=a!=b
    # Signed change on reversal divided by two. Aligned trials expect invariance.
    ids=ar(256)
    rev=ids^64
    keep=m==0
    return dict(reversal=((x-x[rev])*s/2)[keep&conflict],
                invariant=((x-x[rev])*s/2)[keep&~conflict],signed=x*s,
                order=x-x[ids^4],label=x-x[ids^128])
