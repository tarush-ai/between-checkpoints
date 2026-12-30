"""Reference acceptance bindings. No archive descriptors accepted by this fixture."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import os,json,hashlib,time,traceback,pickle
import torch as t
from experiments.after_run.organization.dc_v1.learning import restore
from experiments.after_run.organization.dc_v1.integration import bindings
from experiments.after_run.organization.dc_v1.capture import observer
from experiments.after_run.organization.dc_v1.effects import clean,scores
import check02,joint02,native

digest=restore.digest
sha=lambda b:hashlib.sha256(b).hexdigest()
DEVICE="cuda:0"
SITES={"target":[15,439],"peer":[15,444]}
STATE=None
SINK={}
def td(v):
    if v.numel()*v.element_size()>512*1024**2:
        # digest02 uses int32 kernel lengths. Full prediction heads exceed 2^31.
        return digest([str(v.dtype),list(v.shape),[td(x) for x in v.detach().split(1,0)]])
    return bytes(check02.digest(v).tolist()).hex()

def envelope(x):
    if t.is_tensor(x):return [str(x.dtype),list(x.shape),td(x)]
    if isinstance(x,(list,tuple)):return [envelope(v) for v in x]
    if isinstance(x,dict):return {str(k):envelope(v) for k,v in x.items()}
    return x

def group(tr):
    return digest(tr.optim.state_dict()["param_groups"])

def rng(tr):
    return digest({k:bytes(check02.rng_hash(v).tolist()).hex() for k,v in tr.trainer_state_dict()["rng"].items()})

def state(tr):
    parts=check02.fields(tr)
    return digest([list(parts),td(t.stack(list(parts.values()))),group(tr),tr.global_step,
                   tr.global_train_tokens_seen,tr.global_train_examples_seen_this_epoch])

def environment():
    assert t.are_deterministic_algorithms_enabled() and not t.backends.cuda.matmul.allow_tf32
    assert not t.backends.cuda.mem_efficient_sdp_enabled() and t.backends.cuda.flash_sdp_enabled()
    return digest([os.environ["DC_NATIVE_SHA"],os.environ["DC_TEST_UUID"],str(t.__version__),
                   t.version.cuda,t.backends.cudnn.version(),os.environ["CUBLAS_WORKSPACE_CONFIG"]])

def synthetic(seed):
    gen=t.Generator(device=DEVICE).manual_seed(seed)
    ids=t.randint(100,49000,(96,2048),device=DEVICE,generator=gen)
    include=t.arange(96,device=DEVICE)%48!=47
    pred=include[:,None]&(t.arange(2048,device=DEVICE)<2047)
    return dict(input_ids=ids,instance_mask=include),pred

def clone(d):return {k:v.detach().clone() for k,v in d.items()}
def restore_parent(s):
    tr=s.tr
    tr.optim.zero_grad(set_to_none=True)
    joint02.resume(tr,s.root,s.meta)
    tr.model.train()
    assert state(tr)==s.parent

class Take:
    def take(self,*args):pass
