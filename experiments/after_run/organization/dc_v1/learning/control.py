"""Clean controls and fenced replay, shared by disposable steps and forks."""
from contextlib import contextmanager
from dataclasses import dataclass

from .restore import (Unsupported, advance, after, batch_at, bits, connected,
                      cursor, digest, fresh, require)


@dataclass
class World:
    request: dict
    pin: dict
    runtime: object
    call: object
    fence: object
    key: str

    @property
    def start(self):
        return self.request["clock"]["state"]

    def stage(self, kind, payload):
        self.fence()
        # In-process private tensors, never a durable receipt or public response.
        self.runtime.stage(self.key, kind, payload)

    def selection(self, k, selector=None):
        tx = self.request["treatment"]
        name = selector or tx["selector"]
        if name not in self.pin["selectors"]:
            raise Unsupported("unapproved target")
        block, unit = self.pin["selectors"][name]
        require(0 <= block < 16 and 0 <= unit < 1536, "physical address")
        mask = self.runtime.mask(tx["uses"], k, name)
        from .routes import Selection
        return Selection(block, unit, mask, self.pin["norm_epsilon"])


def raw_step(world, session, k):
    world.fence()
    batch, _ = batch_at(session, world.pin, k)
    loss = advance(session.trainer, batch)
    after(session, world.pin, k, loss, reference=True)


def qualify(world, inspect=None):
    """Two independent restores. A bad null invalidates the whole comparison family."""
    pin = world.pin
    base, start, end, stop = connected(world.request, pin)
    states, attempts = {}, []
    try:
        for name in ("untouched", "instrumented"):
            with fresh(world.runtime, pin) as session:
                require(session.attempt and session.attempt not in attempts, "duplicate attempt")
                attempts.append(session.attempt)
                for k in range(base, stop + 1):
                    if k > base:
                        if name == "instrumented" and start < k <= end:
                            from .native import measured
                            result = measured(world, session, k, reference=True, force=True)
                            if inspect:
                                inspect(session, k, result)
                        else:
                            raw_step(world, session, k)
                    state = session.state_id()
                    require(state, "anonymous state")
                    if name == "untouched":
                        states[k] = state
                        if k == start:
                            require(state == world.request["lineage"]["parent"] and
                                    world.request["lineage"]["cursor"] == 96 * k,
                                    "resolved entering parent or cursor mismatch")
                            world.runtime.freeze(world.key, session, state)
                    else:
                        require(state == states[k], "clean duplicate state mismatch")
        receipt = dict(parent=states[start], cursor=96 * start, span=pin["span"],
                       attempts=attempts, anchors=pin["anchors"], terminal=states[stop],
                       first=states[start + 1], clean=True, E_A2=True)
        world.stage("clean_pair", dict(receipt=receipt, states=states))
        return receipt, states
    except Exception:
        world.runtime.block(world.key, attempts, "clean_control")
        raise


@contextmanager
def child(world, receipt, identity):
    """Only fork from the sealed clean snapshot, never from a prior child."""
    world.fence()
    require(receipt["clean"] and len(set(receipt["attempts"])) == 2, "missing null pair")
    with world.runtime.fork(world.key, receipt["parent"], identity) as session:
        cursor(session.trainer, world.start)
        require(session.state_id() == receipt["parent"] and session.isolated is True,
                "nonidentical fork")
        require(session.environment() == world.pin["environment"], "fork environment")
        try:
            yield session
        finally:
            require(world.runtime.frozen_id(world.key) == receipt["parent"], "parent mutated")


def arm_id(world, arm):
    return digest(dict(resolved=world.key, clock=world.request["clock"], arm=arm))


def require_tap(tap, reference, selection, mask):
    """Compare on the admissible projection only. Preserve the native reduction tree."""
    import torch
    block, unit = selection.block, selection.unit
    require(tap.stages == ["clip", "step"] and len(tap.sums) == len(tap.div) == 2 and
            len(tap.errors) == len(tap.a2) == 32 and
            bits(torch.stack(tap.sums) / 196608, torch.stack(tap.div)), "accumulation")
    ce = torch.cat(tap.ce)
    require(not ce.masked_select(~mask[:, :-1]).any() and ce.isfinite().all(), "CE support")
    e = torch.cat([tap.errors[i, block][:, unit] for i in range(2)])
    a2 = torch.stack([tap.a2[i * 16 + block][unit] for i in range(2)])
    if reference is not None:
        require(reference["address"] == (block, unit) and bits(reference["mask"], mask)
                and bits(e, reference["E"]) and bits(a2, reference["A2"])
                and bits(ce, reference["CE"]), "E/A2, CE or support parity")
    return dict(E=e, A2=a2, CE=ce, mask=mask)

