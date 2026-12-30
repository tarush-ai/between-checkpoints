"""Validation-only. The clock and the signed contrast are part of the cache key."""
from dataclasses import dataclass

import torch as t

from .layout import require, pin
from .observer import cuda


def endpoint(head, pairs, h, actual, eligible):
    cuda(head,pairs,h,actual,eligible)
    require(pairs.shape==(len(h),2) and pairs.dtype==t.long and (pairs>=0).all()
            and (pairs<len(head)).all() and (pairs[:,0]!=pairs[:,1]).all()
            and actual.dtype == h.dtype == head.dtype == t.float32
            and actual.shape==eligible.shape==(len(h),) and eligible.dtype==t.bool
            and h.size(1)==head.size(1), "contrast operands")
    # Difference in double, gain in h, no head bias for pinned topology.
    u = head[pairs[:,0]].double()-head[pairs[:,1]].double()
    return dict(u=u,h=h.double(),actual=actual.clone(),eligible=eligible.clone())


def cross(left,right,connected=True):
    cuda(*left.values(),*right.values())
    ok = left["eligible"] & right["eligible"] & connected
    raw = t.stack([(i["u"]*j["h"]).sum(-1) for i in (left,right) for j in (left,right)],1)
    a,b,c,d = raw.unbind(1)
    D,J = d-a,b-c
    A,B = ((b-a)+(d-c))/2, ((c-a)+(d-b))/2
    error = t.stack((a-left["actual"],d-right["actual"]),1)
    def keep(x):
        return x.masked_fill(~ok[:,None],0)
    return dict(cross=keep(raw), allocation=keep(t.stack((A,B,D,J),1)),
                error=keep(error),edge=ok)


@dataclass(frozen=True)
class Carry:
    state: int
    identity: str
    contract: str
    fields: dict

    @classmethod
    def restore(cls, state, identity, contract, fields, receipt, verify):
        require(pin(contract) and pin(identity) and receipt["state"]==state
                and receipt["identity"]==identity and receipt["contract"]==contract
                and receipt["access"]=="validation-only" and pin(receipt["payload"])
                and verify(fields,receipt) is True, "uncertified credit restart")
        require(set(fields)=={"u","h","actual","eligible"}
                and fields["h"].dtype==fields["u"].dtype==t.float64
                and fields["u"].shape==fields["h"].shape and fields["h"].ndim==2
                and fields["actual"].dtype==t.float32 and fields["eligible"].dtype==t.bool
                and fields["actual"].shape==fields["eligible"].shape==(len(fields["h"]),),
                "carry inventory")
        cuda(*fields.values())
        return cls(state,identity,contract,{k:x.detach().clone() for k,x in fields.items()})


@t.no_grad()
def advance(previous, state, parent, identity, contract, current):
    require(pin(identity) and pin(parent) and pin(contract) and type(state) is int and state>=0,
            "state pin")
    linked = previous is not None and (previous.state,previous.identity,previous.contract)==(
        state-1,parent,contract)
    row = cross(previous.fields if linked else current,current,linked) if state else None
    # Do not mutate the committed prior cache. The caller promotes only after 07 seals.
    new = Carry(state,identity,contract,{k:x.detach().clone() for k,x in current.items()})
    return row,new

