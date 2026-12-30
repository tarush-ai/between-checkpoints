"""The only training-step driver. Reset from the admitted immutable restart at every arm."""
from lab31 import *
import inspect
from experiments.after_run.organization.dc_v1.learning import restore,memory
def model(tr):return {n.removeprefix('transformer.'):p.detach() for n,p in tr.model.named_parameters()}
def group(tr,p):
    g,=[z for z in tr.optim.param_groups if any(q is p for q in z['params'])]
    return {n:g[n] for n in ('lr','eps','betas','weight_decay')}
def grads(tr):
    return h.digest([[h.ref.td(q.grad.detach().contiguous()) for q in restore.parameters(tr).values()],
         h.ref.group(tr),h.ref.rng(tr),tr.global_step,tr.global_train_tokens_seen,tr.global_train_examples_seen_this_epoch])
def digest(x):return h.ref.td(x.contiguous())
def loadblock(B):
    return {k:(p.detach(),B.tr.optim.state[p]['exp_avg'],B.tr.optim.state[p]['exp_avg_sq']) for k,p in restore.parameters(B.tr).items()}
class Tree:
    def __init__(self,s,item):
        self.s=s;self.tr=s.tr;self.item=item;self.k=item['parent'];self.root=s.parent
        self.states={};self.checked={};self.mask=[];self.tape=[];self.train=[];self.snap={};self.debit=0;self.steps=0
        self.params=restore.parameters(self.tr)
        self.seen=t.zeros(50304,dtype=t.bool,device=D)
        self.guard=basic()
        self.observer=None
        if item['study'] in ('implant','repair','order'):
            from opposition31 import Meter
            self.observer=Meter(self)
        assert self.k==h.dates[0] and h.dates[-1]==self.k+20
        assert h.sha(inspect.getsource(type(self.tr).get_labels).encode())==json.loads(Path('grant.json').read_bytes())['meta']['labels']
    def reset(self,name,n):
        h.ref.restore_parent(self.s)
        assert h.ref.state(self.tr)==self.root and self.root==self.s.parent
        assert not any(p.grad is not None for p in self.params.values())
        self.name=name;self.n=n;self.begin=tick()
        if name!='anchor':
            self.debit+=1
            assert self.debit<=self.item['siblings']
            print('DEBIT',name,n,flush=True)
        self.losses=[]
    def step(self,i,before=None,edit=None,match=False,trace=False):
        x=self.tr
        anchor=self.name=='anchor'
        b,m=h.data(self.k+i)
        assert t.equal(x.get_labels(b)!=-100,m[:,:-1])
        assert x.global_step==self.k+i-1
        if anchor:
            self.seen[b['input_ids'].flatten()]=True
            self.mask.append([int(m.sum()),digest(m),digest(b['input_ids'])])
        else:
            assert digest(m)==self.mask[i-1][1] and digest(b['input_ids'])==self.mask[i-1][2]
            if edit is not None:
                b=dict(b,input_ids=b['input_ids'].clone())
                edit(b['input_ids'],m)
                assert t.equal(x.get_labels(b)!=-100,m[:,:-1])
            self.steps+=1
            assert self.steps<=self.item['transitions']
            print('BRANCH',self.name,i,flush=True)
        if anchor or match:assert h.ref.rng(x)==(self.rng[i-1] if i>1 else self.initial)
        old=x.optim.step;called=[]
        def invoke(*a,**kw):
            called.append(1)
            if i<=2 and (anchor or trace or match):
                token=grads(x)
                if anchor:self.checked[i]=token
                else:assert self.checked[i]==token
            if before is not None:
                with t.no_grad():before()
            if anchor and self.observer is not None:
                with t.no_grad():self.observer.before()
            result=old(*a,**kw)
            if anchor and self.observer is not None:
                with t.no_grad():self.observer.after()
            return result
        x.optim.step=invoke
        then=tick()
        try:loss=restore.advance(x,b)
        finally:x.optim.step=old
        assert len(called)==1 and x.global_step==self.k+i
        if anchor:print('TRAIN_RETURNED',i,flush=True)
        split=tick()
        if anchor or match:
            h.check.verify(x,self.s.records[str(self.k+i)],b,loss)
            if anchor:
                self.rng[i]=h.ref.rng(x)
                self.states[i]=h.ref.state(x)
                self.train.append([split-then,tick()-split])
            else:assert h.ref.state(x)==self.states[i]
        assert h.ref.rng(x)==self.rng[i]
        self.losses.append(t.as_tensor(loss,device=D).detach().double().mean())
    def end(self):
        assert len(self.losses)==self.n
        out=dict(arm=self.name,length=self.n,secs=tick()-self.begin,last=h.ref.state(self.tr),
              losses=t.stack(self.losses))
        self.tape.append(out)
        print('SEALED_ARM',self.name,self.n,flush=True)
    def anchor(self,inspect_step):
        self.reset('anchor',20)
        self.initial=h.ref.rng(self.tr);self.rng={}
        for i in range(1,21):
            self.step(i)
            with t.no_grad():inspect_step(i)
        with t.no_grad():
            ref,_=h.snapshot(self.k+20)
            assert all(restore.bits(p,ref['model/'+n]) for n,p in self.tr.model.named_parameters())
            del ref
        self.end()
        h.ref.restore_parent(self.s)
    def finish(self,data):
        h.ref.restore_parent(self.s)
        assert self.root==h.ref.state(self.tr)
        if self.observer is not None:data['opposition']=self.observer.result()
        data.update(parent=self.k,root=self.root,history=self.s.roothash,endpoint=self.states[20],train=self.train,
           checked=self.checked,mask=self.mask,guard=self.guard,rng=h.digest(self.rng),arms=self.tape,siblings=self.debit,
           transitions=self.steps,one_step=sum(z['length']==1 for z in self.tape),restored=True)
        return data
def runstage(s):
    global output
    cfg=json.loads(os.environ['DC_ITEM'])
    B=Tree(s,cfg)
    mod=importlib.import_module(cfg['study']+'31')
    data,private=mod.run(B)
    output=B.finish(data),private
