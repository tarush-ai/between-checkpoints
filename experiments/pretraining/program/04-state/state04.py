"""Local staging only. No launch, archive modification or CPU tensor math."""
import hashlib
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as now

import torch as t

RUN = "rmp-strict-1797557479/Reference"
COMMON = "trajectory_id attempt update weight_step phase config packing software hardware kernels precision".split()
FULL = "groups counters lr scheduler scaler rng cursor accumulation trainer".split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check(step, tier, meta, layout):
    require(tier in ("weights", "full"), "tier")
    for field in COMMON + (FULL if tier == "full" else []):
        require(field in meta and meta[field] not in (None, "", [], {}), field)
    require(meta["trajectory_id"] == RUN and meta["phase"] == "post_update"
            and meta["update"] == meta["weight_step"] == step and 1 <= step <= 29052, "join")
    names = {row[0]: row[1:] for row in layout}
    require(len(names) == len(layout), "duplicate")
    model = {k[6:]: v for k, v in names.items() if k.startswith("model/")}
    require(model and all(v[0] == "float32" for v in model.values()), "model dtype")
    require(sum(v[-1] for v in model.values()) == 305579520, "Reference model size")
    if tier == "weights":
        require(len(names) == len(model), "unexpected restart fields")
    else:
        require(all(k.startswith(("model/", "m1/", "m2/", "aux/")) for k in names), "namespace")
        require(meta["cursor"] == 96 * step and meta["accumulation"] == 0, "cursor")
        require(set(meta["counters"]) == set(model), "Adam counters")
        for prefix in ("m1/", "m2/"):
            require({k[3:]: v for k, v in names.items() if k.startswith(prefix)} == model, prefix)


def encode(raw, prev, unit):
    # One flag per byte (candidate) or int32 (prior control). Independent chunk counts.
    dtype = {1: t.uint8, 4: t.int32}[unit]
    shifts = t.arange(8, device="cuda", dtype=t.uint8)
    pieces, counts = [], []
    for a, b in zip(raw.split(1 << 24), prev.split(1 << 24)):
        x = a.view(dtype) ^ b.view(dtype)
        mask = x != 0
        flags = (mask.view(-1, 8).byte() << shifts).sum(1, dtype=t.uint8)
        values = x[mask].view(t.uint8)
        pieces.extend((flags, values))
        counts.append(values.numel())
    return t.cat(pieces), counts


def decode(blob, prev, unit, counts):
    dtype = {1: t.uint8, 4: t.int32}[unit]
    shifts = t.arange(8, device="cuda", dtype=t.uint8)
    chunks = prev.split(1 << 24)
    require(len(chunks) == len(counts), "index")
    out = t.empty_like(prev)
    i = 0
    for a, b, size in zip(chunks, out.split(1 << 24), counts):
        end = i + a.numel() // (8 * unit)
        mask = ((blob[i:end, None] >> shifts) & 1).bool().flatten()
        dst = b.view(dtype)
        dst.zero_()
        # Offset may not be word aligned.
        dst[mask] = blob[end:end+size].clone().view(dtype)
        dst.bitwise_xor_(a.view(dtype))
        i = end + size
    require(i == blob.numel(), "trailing payload")
    return out


def publish(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        require(f.write(data) == len(data), "short write")
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(buf):
    # Transport checksum only. Tensor comparisons run on CUDA.
    return hashlib.sha256(buf).hexdigest()


def read_blob(root, step, doc):
    host = t.empty(doc["bytes"], device="cpu", dtype=t.uint8, pin_memory=True)
    view = memoryview(host.numpy())
    with (root / f"{step}.bin").open("rb") as f:
        require(f.readinto(view) == len(view) and not f.read(1), "truncated or oversized")
    require(digest(view) == doc["sha256"], "transport checksum")
    return host.cuda(non_blocking=True)


def restore(root, step, receipts):
    """Receipts are a trusted in-memory int -> manifest SHA map, separate from scratch."""
    root = Path(root)
    raw = identity = None
    for k in range(step, max(0, step-8), -1):
        data = (root / f"{k}.json").read_bytes()
        require(digest(data) == receipts[k], "manifest checksum")
        doc = json.loads(data)
        require(doc["schema"] == 1, "version")
        check(k, doc["tier"], doc["meta"], doc["layout"])
        key = (doc["meta"]["attempt"], doc["tier"], doc["layout"])
        if identity is None:
            identity = key
            chain = []
        require(key == identity, "mixed chain")
        chain.append((k, doc))
        if doc["base"] is None:
            break
        require(doc["base"] == k - 1, "nonadjacent")
    require(chain[-1][1]["base"] is None, "missing independent base")
    for k, doc in reversed(chain):
        blob = read_blob(root, k, doc)
        raw = blob if raw is None else decode(blob, raw, doc["unit"], doc["counts"])
    result = {}
    i = 0
    for name, dtype, shape, n in doc["layout"]:
        result[name] = raw[i:i+n].clone().view(getattr(t, dtype)).reshape(shape)
        i += n
    require((i + 31) // 32 * 32 == raw.numel(), "layout length")
    t.cuda.current_stream().synchronize()
    return result, doc["meta"]


class Writer:
    def __init__(self, root, start, tier="full", slots=2, stride=1, unit=0, sync=False, periodic_only=False):
        require(t.cuda.device_count() == 1, "one CUDA GPU required")
        require(slots in (2, 8, 32) and stride in (0, 1, 8, 32, 128), "policy")
        require(unit in (0, 1, 4) and (not unit or stride == 1), "delta policy")
        self.root = Path(root)
        self.root.mkdir(mode=0o700, exist_ok=False)
        self.periodic_only = periodic_only
        require(not periodic_only or stride > 1, "periodic stride")
        self.start = self.last = start
        self.tier, self.slots, self.stride, self.unit, self.sync = tier, slots, stride, unit, sync
        self.ring, self.futures, self.receipts = {}, {}, {}
        self.pending = deque()
        self.events, self.writes, self.requests = [], [], []
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.stream = t.cuda.Stream()
        self.prev = self.layout = self.attempt = None

    def _save(self, k):
        if k in self.futures:
            return
        if len(self.pending) == 2:
            self.pending.popleft().result()
        f = self.pool.submit(self._write, *self.ring[k])
        self.pending.append(f)
        self.futures[k] = f
        if self.sync:
            f.result()

    @t.no_grad()
    def capture(self, step, tensors, meta, requests=()):
        begin = now()
        require(step == self.last + 1, "noncontiguous")
        if self.periodic_only and (step-self.start) % self.stride:
            self.last = step
            return None
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        old = step - self.slots * (self.stride if self.periodic_only else 1)
        buf = None
        if old in self.ring:
            if old in self.futures:
                self.futures[old].result()
            _, buf, _, done = self.ring.pop(old)
            t.cuda.current_stream().wait_event(done)
        stall = now() - begin
        layout = []
        for name, x in tensors.items():
            require(x.is_cuda and x.is_contiguous(), name)
            layout.append([name, str(x.dtype).split(".")[-1], list(x.shape), x.numel()*x.element_size()])
        meta = json.loads(canonical(meta))
        check(step, self.tier, meta, layout)
        if self.layout is None:
            self.layout, self.attempt = layout, meta["attempt"]
        require(self.layout == layout and self.attempt == meta["attempt"], "changed mapping or attempt")
        n = sum(row[-1] for row in layout)
        n = (n + 31) // 32 * 32
        if buf is None:
            buf = t.empty(n, device="cuda", dtype=t.uint8)
        start, done = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
        start.record()
        i = 0
        equal = t.ones((), device="cuda", dtype=t.bool)
        for x in tensors.values():
            data = x.detach().reshape(-1).view(t.uint8)
            part = buf[i:i+data.numel()]
            part.copy_(data)
            equal.logical_and_((data == part).all())
            i += data.numel()
        buf[i:].zero_()
        done.record()
        require(equal.item(), "live snapshot mismatch")
        self.ring[step] = (step, buf, meta, done)
        q = now()
        if self.periodic_only:
            requests = ()
        if self.stride and (step-self.start) % self.stride == 0:
            self._save(step)
        for target in requests:
            if target in self.ring:
                self._save(target)
            self.requests.append((step, target, target in self.ring, target in self.futures, begin))
        self.events.append(dict(step=step, copy_check_ms=start.elapsed_time(done),
                                queue_submit_s=now()-q, reuse_wait_s=stall,
                                callback_s=now()-begin, pending=len(self.pending)))
        self.last = step
        return done

    def _write(self, k, raw, meta, done):
        with t.cuda.stream(self.stream), t.no_grad():
            self.stream.wait_event(done)
            raw.record_stream(self.stream)
            begin = now()
            delta = self.unit and (k-self.start-1) % 8
            blob, counts = encode(raw, self.prev, self.unit) if delta else (raw, [])
            self.stream.synchronize()
            encoded = now()
            host = t.empty_like(blob, device="cpu", pin_memory=True)
            host.copy_(blob, non_blocking=True)
            self.stream.synchronize()
            staged = now()
            view = memoryview(host.numpy())
            doc = dict(schema=1, tier=self.tier, meta=meta, layout=self.layout,
                       base=k-1 if delta else None, unit=self.unit if delta else 0,
                       counts=counts, bytes=len(view), sha256=digest(view))
            record = canonical(doc)
            serialized = now()
            publish(self.root / f"{k}.bin", view)
            written = now()
            del view, host
            read = read_blob(self.root, k, doc)
            self.stream.synchronize()
            loaded = now()
            decoded = decode(read, self.prev, self.unit, counts) if delta else read
            self.stream.synchronize()
            unpacked = now()
            require(t.equal(decoded, raw), "GPU readback mismatch")
            if self.unit:
                self.prev = decoded
            path = self.root / f"{k}.json"
            publish(path, record)
            require(path.read_bytes() == record, "manifest readback")
            self.receipts[k] = digest(record)
            self.writes.append(dict(step=k, bytes=len(record)+doc["bytes"], pinned_buffer=doc["bytes"],
                                    depth=(k-self.start-1)%8 if self.unit else 0,
                                    encode_s=encoded-begin, d2h_s=staged-encoded,
                                    serialize_s=serialized-staged, fsync_s=written-serialized,
                                    read_h2d_s=loaded-written, decode_s=unpacked-loaded,
                                    verified_at=now(), total_s=now()-begin))

    def close(self):
        self.pool.shutdown(wait=True)
        for f in self.futures.values():
            f.result()
        self.stream.synchronize()
        require(self.futures.keys() == self.receipts.keys(), "dropped record")
        return self.receipts
