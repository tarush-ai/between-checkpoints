"""Immutable restart and exact input cursor for the Reference trainer."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json


class Invalid(ValueError):
    """Broken identity, parity, or assignment. Never promote this attempt."""


class Unsupported(RuntimeError):
    """Missing scientific operand or unsupported trainer topology."""


class MissingProvider(Unsupported):
    pass


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf8")).hexdigest()


def cuda(*values):
    import torch
    device = torch.device("cuda", torch.cuda.current_device())
    require(all(isinstance(v, torch.Tensor) and v.device == device for v in values),
            "expected tensors on assigned CUDA device")


def bits(a, b):
    """Include signed zero, shape and dtype. Scalar step buffers may be 0-D."""
    import torch
    cuda(a, b)
    return (a.dtype == b.dtype and a.shape == b.shape and
            torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                        b.detach().contiguous().reshape(-1).view(torch.uint8)))


def same_map(left, right, label):
    require(list(left) == list(right), label + " ordering")
    for key in left:
        require(bits(left[key], right[key]), label + " mismatch at " + str(key))


def connected(request, record):
    """Cover restart through warmup, intervention, observation and next clean anchor."""
    clock = request["clock"]
    start, horizon = clock["state"], clock["horizon"]
    end = start + horizon
    base, stop = record["restart"], record["stop"]
    require(record["lineage"] == request["lineage"] and record["access"] == request["access"]
            and record["policy"] == request["policy"] and record["span"] == clock["span"],
            "wrong origin, mask, exposure or policy")
    require(record["tier"] == "full" and record["accumulation"] == 0 and
            record["cursor"] == base * 96 and record["immutable"] is True,
            "not an immutable full update boundary")
    if not 0 <= base <= start <= end <= stop or record["states"] != list(range(base, stop + 1)):
        raise Unsupported("entire connected legal horizon required")
    if record["updates"] != list(range(base + 1, stop + 1)) or record["protected"]:
        raise Unsupported("missing transition or protected interval")
    anchors = record["anchors"]
    if not anchors or anchors != sorted(set(anchors)) or anchors[-1] != stop or anchors[0] < base:
        raise Unsupported("missing terminal or unordered required anchor")
    require(record["reference"] == "dolma60-6198" and request["lineage"]["seed"] == "6198"
            and request["lineage"]["branch"] == "intact", "unsupported Reference lineage")
    require(record["denominator"] == 196608 and record["microbatches"] == [48, 48]
            and record["clip"] == [1, None] and record["tokenizer"] and record["rng"]
            and record["scheduler"] and record["environment"], "recipe not pinned")
    for k in range(base + 1, stop + 1):
        row = record["rows"][str(k)]
        require(row["step"] == k and row["cursor"] == (k - 1) * 96 and
                all(row[name] for name in ("input", "mask", "predictors", "rng_before",
                                            "rng_after", "schedule", "attempt")),
                "unbound input or increment")
    return base, start, end, stop


def parameters(tr):
    params = dict(tr.model.named_parameters())
    require(len(tr.optim.param_groups) == 1, "single native optimizer group required")
    group = tr.optim.param_groups[0]
    require(len(group["params"]) == len(params) and
            {id(p) for p in params.values()} == {id(p) for p in group["params"]},
            "unexpected Adam membership")
    require((group["weight_decay"], *group["betas"], group["eps"]) == (.05, .9, .95, 1e-8)
            and group["max_grad_norm"] == 1 and group["max_grad_norm_ratio"] is None
            and not group.get("amsgrad") and not group.get("maximize"), "optimizer policy")
    return params


def ordered(tr, pin):
    params = parameters(tr)
    names = {id(p): n.removeprefix("transformer.") for n,p in params.items()}
    require(list(params) == pin["parameter_order"] and len(params) == 99 and
            digest([names[id(p)] for p in tr.optim.param_groups[0]["params"]])
            == pin["optimizer_order"], "ordered model or optimizer schema")
    return params


def cursor(tr, k):
    require((tr.global_step, tr.global_train_examples_seen_this_epoch,
             tr.global_train_tokens_seen) == (k, k * 96, k * 196608), "trainer cursor")


def check_parent(session, pin):
    import torch
    tr, k = session.trainer, pin["restart"]
    cursor(tr, k)
    params = ordered(tr, pin)
    require(session.environment() == pin["environment"] and session.rng() == pin["rng"]
            and session.scheduler() == pin["scheduler"] and session.tokenizer == pin["tokenizer"],
            "environment, randomness, schedule or tokenizer drift")
    state = session.root
    for name, p in params.items():
        cuda(p)
        require(p.dtype == torch.float32 and p.grad is None, "nonempty accumulation")
        require(bits(p, state["model/" + name]) and p.data_ptr() != state["model/" + name].data_ptr(),
                "weight or mutable parent alias")
        st = tr.optim.state.get(p, {})
        if not k and not st:
            continue
        require(set(st) == {"exp_avg", "exp_avg_sq", "step"} and
                st["step"].to(p.device).eq(k).all(), "missing or wrong Adam increment")
        for key, prefix in (("exp_avg", "m1/"), ("exp_avg_sq", "m2/")):
            value, source = st[key], state[prefix + name]
            require(value.shape == p.shape and value.dtype == p.dtype and bits(value, source)
                    and value.data_ptr() != source.data_ptr(), "moment mismatch or alias")
        require((st["exp_avg_sq"] >= 0).all(), "negative second moment")
    require(session.state_id() == pin["root_state"], "complete restored state digest")


@contextmanager
def fresh(runtime, pin):
    """The operator supplies isolated, pinned trainer construction and joint02.resume."""
    with runtime.open(pin["root_receipt"]) as session:
        require(session.root_digest() == pin["root_digest"], "restart payload")
        session.resume(deepcopy(pin["metadata"]))
        session.trainer.model.train()
        check_parent(session, pin)
        try:
            yield session
        finally:
            require(session.root_digest() == pin["root_digest"], "immutable root changed")


def batch_at(session, pin, k):
    import torch
    tr = session.trainer
    cursor(tr, k - 1)
    ordered(tr, pin)
    row = pin["rows"][str(k)]
    batch, mask = session.batch(k)
    ids, included = batch["input_ids"], batch["instance_mask"]
    cuda(ids, included, mask)
    require(ids.shape == mask.shape == (96, 2048) and included.shape == (96,)
            and mask.dtype == included.dtype == torch.bool and not mask[:, -1].any()
            and not mask[~included].any(), "predictor support")
    for key, tensor in (("input", ids), ("mask", included), ("predictors", mask)):
        require(session.tensor_digest(tensor) == row[key], "batch " + key)
    require(session.rng() == row["rng_before"] and session.environment() == pin["environment"],
            "entering RNG or numeric drift")
    return batch, mask


def advance(tr, batch):
    """Call the production loss and optimizer once. Never reconstruct a training CE."""
    tr.global_step += 1
    tr.global_train_examples_seen_this_epoch += 96
    tr.global_train_tokens_seen += 196608
    return tr.train_step(batch, reduce_global_loss=tr.should_log_this_step())["train/CrossEntropyLoss"]


def after(session, pin, k, loss, *, reference):
    tr, row = session.trainer, pin["rows"][str(k)]
    cursor(tr, k)
    require(session.rng() == row["rng_after"] and session.scheduler() == row["schedule"]
            and session.environment() == pin["environment"], "RNG, schedule or environment drift")
    for p in ordered(tr, pin).values():
        require(tr.optim.state[p]["step"].to(p.device).eq(k).all(), "Adam advance")
    if reference:
        require(session.verify_reference(k, loss) is True, "reference update digest")
        if k in pin["anchors"]:
            same_map(dict(tr.model.named_parameters()), session.anchor(k), "clean anchor")

