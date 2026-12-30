"""Device-side ownership only. No host allocation, file I/O, release or publication."""
from dataclasses import dataclass

import torch as t

from .layout import require, pin, digest, ALIGN, Unsupported
from .trainer import names, short, scalar


DTYPE = dict(f32=t.float32,bf16=t.bfloat16,f64=t.float64,i32=t.int32,u32=t.uint32,
             i64=t.int64,bool8=t.bool,u8=t.uint8)


def snapshot(tr, role, resume):
    """Private borrowed views for immediate packing on the optimizer stream only."""
    require(role in ("native","full","weights"), "non-save")
    ps = names(tr)
    data = {"weight/"+n:p.detach() for n,p in ps}
    data.update({"buffer/"+short(n):v.detach().reshape(v.shape or (1,))
                 for n,v in tr.model.named_buffers()})
    if role=="full":
        steps = []
        for n,p in ps:
            st = tr.optim.state[p]
            for key in ("exp_avg","exp_avg_sq"):
                data[key+"/"+n] = st[key].detach()
            steps.append(scalar(st["step"],p.device))
        vec = t.stack(steps)
        require((vec==tr.global_step).all(), "restart counters")
        data["steps"] = vec.long()
    if role in ("native","full"):
        require(resume is not None and resume["step"]==tr.global_step
                and resume["verified"] is True and pin(resume["receipt"])
                and all(pin(resume[n]) for n in ("rng","schedule","cursor","scaler","numeric",
                                                 "optimizer","model","data_order","runtime")),
                "03 restart witness")
        data["resume"] = resume["bytes"]
    return data


def check_table(table, parts, device):
    require(set(parts)==set(table["fields"]) and table["alignment"]==ALIGN, "packet fields")
    pos = 0
    for name,f in sorted(table["fields"].items(),key=lambda kv: kv[1]["offset"]):
        x = parts[name]
        require(x.device==device and x.dtype==DTYPE[f["dtype"]] and list(x.shape)==f["shape"]
                and x.numel()==f["count"] and x.numel()*x.element_size()==f["bytes"]
                and f["offset"]==pos, "tensor topology "+name)
        pos += f["bytes"]
    require(pos==table["logical_bytes"]==table["worst_transfer_bytes"] and
            (pos+ALIGN-1)//ALIGN*ALIGN==table["allocation_bytes"], "packet extent")


def finite(parts):
    results = []
    for name,x in parts.items():
        if not x.is_floating_point():
            continue
        if name=="F":
            valid = parts["slots"][:,2].bool()
            results.extend((x[valid].isfinite().all(),(x.view(t.int32)[~valid]==0x7fc00000).all()))
        elif name=="alignment":
            results.append((x.isfinite() | (x.view(t.int32)==0x7fc00000)).all())
        else:
            results.append(x.isfinite().all())
    require(not results or t.stack(results).all(), "nonfinite packet")


@dataclass(frozen=True)
class Ready:
    identity: str
    schema: str
    name: str
    producer: object
    data: object
    version: int


@t.no_grad()
def freeze(table,parts,device,identity,schema):
    """The model can reuse its storage after producer on this stream, never before."""
    require(device.type=="cuda" and device.index==t.cuda.current_device()
            and pin(identity) and pin(schema), "source scope")
    check_table(table,parts,device)
    finite(parts)
    raw = t.empty(table["allocation_bytes"],device=device,dtype=t.uint8)
    require(raw.data_ptr()%ALIGN==0, "device alignment")
    for name,x in parts.items():
        f = table["fields"][name]
        raw.narrow(0,f["offset"],f["bytes"]).copy_(x.detach().contiguous().view(t.uint8).flatten())
    ready = t.cuda.Event()
    ready.record(t.cuda.current_stream(device))
    return Ready(identity,schema,table["kind"],ready,raw[:table["logical_bytes"]],raw._version)


def read(table,raw):
    """01 CUDA reader after the owner has waited for the producer or verified readback."""
    require(raw.is_cuda and raw.dtype==t.uint8 and raw.ndim==1 and raw.is_contiguous()
            and raw.numel()==table["logical_bytes"], "raw device extent")
    parts = {}
    for name,f in table["fields"].items():
        # Unaligned fields and zero-copy aliases must not escape the packet.
        buf = raw.narrow(0,f["offset"],f["bytes"]).clone()
        parts[name] = buf.view(DTYPE[f["dtype"]]).reshape(f["shape"])
    check_table(table,parts,raw.device)
    finite(parts)
    return parts


@dataclass(frozen=True)
class Completion:
    key: str
    generation: int
    identity: str
    producer: object
    done: object


class Drain:
    """Single submitting operator, ticket checks performed under the pool lock."""
    def __init__(self, device, fence, check_ticket, limit):
        require(device.type=="cuda" and device.index==t.cuda.current_device()
                and pin(fence) and callable(check_ticket) and type(limit) is int and limit>0,
                "drain binding")
        self.device,self.fence,self.check,self.limit = device,fence,check_ticket,limit
        self.stream = t.cuda.Stream(device=device)
        self.live,self.last = {},{}

    def submit(self, packet, ticket, host, reservation, packet_id, identity, schema):
        slot = ticket.kind,ticket.slot
        expected = {"snapshot":"state","observation":"observation",
                    "carry":"analysis","credit":"analysis"}[packet.name]
        require(ticket.fence==self.fence and ticket.reservation==reservation and
                ticket.packet==packet_id and ticket.kind==expected and ticket.size==packet.data.numel()
                and packet.identity==identity and packet.schema==schema
                and packet.data.device==self.device and packet.data._version==packet.version
                and ticket.generation>self.last.get(slot,0) and slot not in self.live
                and self.check(ticket,host) is True, "stale or unreserved copy")
        require(host.device.type=="cpu" and host.dtype==t.uint8 and host.is_pinned()
                and host.is_contiguous() and host.shape==packet.data.shape
                and host.data_ptr()%ALIGN==0, "host allocation")
        if len(self.live)>=self.limit:
            raise Unsupported("device backpressure")
        done = t.cuda.Event()
        event = Completion(ticket.key,ticket.generation,identity,packet.producer,done)
        # Retain the source even on a failed enqueue. Quarantine the attempt on error.
        self.live[slot] = (event,packet,host)
        self.last[slot] = ticket.generation
        with t.cuda.stream(self.stream):
            self.stream.wait_event(packet.producer)
            packet.data.record_stream(self.stream)
            host.copy_(packet.data,non_blocking=True)
            done.record(self.stream)
        return event

    def completed(self,ticket,event):
        """Pool.completed callback. Reclaim only the device source here."""
        slot = ticket.kind,ticket.slot
        require(slot in self.live and self.live[slot][0] is event
                and event.key==ticket.key and event.generation==ticket.generation
                and ticket.fence==self.fence, "wrong completion generation")
        _,packet,host = self.live[slot]
        require(packet.version==packet.data._version and self.check(ticket,host) is True,
                "copy source or reservation changed")
        if not event.done.query():
            return False
        del self.live[slot]
        return True


@t.no_grad()
def saved(table,raw,receipt,expected,verify,consume):
    """Consume a verified save on the selected device."""
    require(receipt["verified"] is True and receipt["identity"]==expected
            and pin(expected) and table["kind"]=="snapshot" and pin(receipt["payload"])
            and verify(raw,receipt,table) is True, "saved-state identity")
    parts = read(table,raw)
    local = {n:v for n,v in parts.items() if n.startswith(("weight/","buffer/"))}
    before = {n:v._version for n,v in local.items()}
    result = consume(local)
    require(all(local[n]._version==version for n,version in before.items()), "save mutated")
    return result


class Mirror:
    """C. One outstanding immutable version. Explicit device copy and semantic fences."""
    def __init__(self,source,peer,verify):
        require(source.type==peer.type=="cuda" and source.index!=peer.index and
                t.cuda.can_device_access_peer(source.index,peer.index) and
                t.cuda.can_device_access_peer(peer.index,source.index), "peer unavailable")
        self.source,self.peer,self.verify = source,peer,verify
        self.send = t.cuda.Stream(device=source)
        self.receive = t.cuda.Stream(device=peer)
        self.pending = None

    def send_version(self,packet,version):
        require(self.pending is None and packet.data.device==self.source and
                packet.version==packet.data._version and packet.identity==version["identity"]
                and packet.schema==version["schema"] and packet.name==version["kind"]
                and all(pin(version[k]) for k in ("model","task","policy","payload","schema","identity"))
                and type(version["step"]) is int and version["step"]>=0, "peer version")
        self.pending = (packet,digest(version),None,None)
        with t.cuda.stream(self.receive):
            replica = t.empty_like(packet.data,device=self.peer)
            with t.cuda.stream(self.send):
                self.send.wait_event(packet.producer)
                replica.copy_(packet.data,non_blocking=True)
                copied = t.cuda.Event()
                copied.record(self.send)
            self.receive.wait_event(copied)
            ready = t.cuda.Event()
            ready.record(self.receive)
        self.pending = (packet,digest(version),replica,ready)
        return ready

    def evaluate(self,version,consume):
        packet,key,replica,ready = self.pending
        require(key==digest(version) and ready is not None and not isinstance(ready,dict), "stale mirror")
        with t.cuda.stream(self.receive):
            require(self.verify(replica,version) is True, "wrong mirrored bytes")
            before = replica._version
            result = consume(replica,version)
            require(replica._version==before and pin(result["digest"]), "peer result")
            done = t.cuda.Event()
            done.record(self.receive)
        ack = dict(version=key,result=result["digest"],event=done)
        self.pending = (packet,key,replica,dict(ack))
        return result,ack

    def acknowledge(self,ack,receipt):
        packet,key,_,issued = self.pending
        require(issued==ack and key==ack["version"]==receipt["version"]
                and ack["result"]==receipt["result"] and receipt["safe"] is True
                and ack["event"].query() and packet.version==packet.data._version, "unsafe peer release")
        self.pending = None


def read_v3(table,raw):
    """Private 01 bridge after v3 structural/header checks under its pinned reader."""
    require(raw.is_cuda and raw.ndim==1 and raw.dtype==t.uint8 and raw.is_contiguous()
            and table["version"]==3 and table["sign_bit"]==17 and pin(table["schema"])
            and raw.numel()==table["logical_bytes"], "v3 extent")
    out = {}
    for key,f in table["fields"].items():
        dt = t.uint8 if f["dtype"]=="bytes" else DTYPE[f["dtype"]]
        out[key] = raw.narrow(0,f["offset"],f["bytes"]).clone().view(dt).reshape(f["shape"])
    if "arg" in out:
        word = out["arg"].long()
        out["index"] = word & ((1<<table["index_bits"])-1)
        out["negative"] = (word>>table["sign_bit"]).bool()
        limit = out["M"].numel()//2
        require((word < (1<<(table["sign_bit"]+1))).all() and (out["index"]<limit).all(),
                "legacy extrema")
    return out

