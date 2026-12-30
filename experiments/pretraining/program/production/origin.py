"""Initial anchor has no F or optimizer update. Never pass it to post-update Adam restore."""
import json
import os
from pathlib import Path
from escrow import canonical,identity,ref,require,publish,packet,sha,FULL,MAXMETA

NATIVE=(0,12,285,295,*range(1250,28751,1250),15010,29042,29052)
FILES=('model.pt','optim.pt','train.pt','config.yaml')


def pin_native(k,archive):
    require(k in NATIVE,'unscheduled native')
    pins={}
    for name in FILES:
        path=Path(f'step{k}-unsharded',name)
        pin=archive['out/Reference/'+str(path)]
        pins[name]=ref(path)
        require(pins[name]==[pin['size'],pin['sha256']],'untrusted native')
    return pins


def compare(tr,k,archive):
    from check02 import native
    require(tr.global_step==k,'native clock')
    pins=pin_native(k,archive)
    import torch as t
    # Only archived, authenticated Reference members. Deserialization is for
    # transport. check02.native performs value comparisons on CUDA.
    def read(name):
        return t.load(Path(f'step{k}-unsharded',name+'.pt'),map_location='cpu',weights_only=False)
    require(set(read('model'))=={key for key,_ in tr.model.named_parameters()},'native model keys')
    saved=read('optim')
    live=tr.optim.state_dict()
    require(set(saved)==set(live) and set(saved['state'])==set(live['state']) and
            all(set(v)==set(saved['state'][i]) for i,v in live['state'].items()),
            'native optimizer keys')
    state=read('train')
    current=tr.trainer_state_dict()
    require(set(state)==set(current) and set(state['rng'])==set(current['rng']),'native trainer keys')
    if k==0:
        require(not saved['state'] and not live['state'],'nonempty W0 moments')
    del saved,live,state,current
    if k or not hasattr(tr,'reference_initial'):
        native(tr,k)
    else:
        # The archive is saved before the ladder's mandatory self-restore.
        # Recheck all post-restore values with the explicitly prescribed LR reset.
        from check02 import equal,rng_hash
        require(tr.reference_initial['pins']==pins and tr.scheduler_current==0,'origin clock')
        weights=read('model')
        for name,value in tr.model.named_parameters():
            equal(0,name,value,weights[name])
        del weights
        original=read('optim')
        want=original['param_groups']
        for group in want:
            group['lr']=tr.scheduler.get_lr(tr.cfg.optimizer.learning_rate,0,tr.scheduler_max)
            group['initial_lr']=tr.cfg.optimizer.learning_rate
            if group.get('weight_decay',0)>0:group['weight_decay']=tr.cfg.optimizer.weight_decay
        actual=tr.optim.state_dict()
        equal(0,'post_restore_groups',actual['param_groups'],want)
        require(not actual['state'] and not original['state'],'moments')
        post=tr.trainer_state_dict()
        persisted=read('train')
        for name,value in post.items():
            if 'checkpoints' in name:continue
            if name=='rng':
                for n,item in value.items():equal(0,n,rng_hash(item),rng_hash(persisted[name][n]))
            else:equal(0,name,value,persisted[name])
        tr.reference_initial['after']=sha(canonical(actual['param_groups']))
    if k==0:
        require(not tr.optim.state_dict()['state'] and tr.global_train_tokens_seen==0 and
                tr.global_train_examples_seen_this_epoch==0,'populated W0')
    return pins


def save_zero(folder,tr,binding):
    # Preserve the original authenticated native serialization, not an invented
    # initialized Adam moment array. compare() checks the fresh trainer first.
    pins=compare(tr,0,tr.reference_archive)
    header=dict(version=2,binding=identity(binding),step=0,kind='native-zero',
                order=list(FILES),pins=pins)
    publish(folder/'state',canonical(header))
    with (folder/'snapshot').open('xb') as out:
        for name in FILES:
            with Path('step0-unsharded',name).open('rb') as f:
                while part:=f.read(4<<20):
                    require(out.write(part)==len(part),'W0 write')
        out.flush()
        os.fsync(out.fileno())
    from escrow import syncdir
    syncdir(folder)
    parts={key:ref(folder/key) for key in ('snapshot','state')}
    check_zero(folder,tr,binding,parts)
    return parts


def check_zero(folder,tr,binding,parts):
    # The independent worker must itself start from fresh deterministic W0.
    # Check every native member against its external receipt before trusting it.
    import hashlib
    require(ref(folder/'snapshot')==parts['snapshot'] and parts['snapshot'][0]<=FULL and
            ref(folder/'state')==parts['state'] and parts['state'][0]<=MAXMETA,'W0 transport')
    pins=pin_native(0,tr.reference_archive)
    want=dict(version=2,binding=identity(binding),step=0,kind='native-zero',
              order=list(FILES),pins=pins)
    require((folder/'state').read_bytes()==canonical(want),'wrong W0')
    with (folder/'snapshot').open('rb') as src:
        for name in FILES:
            left,h=pins[name]
            check=hashlib.sha256()
            while left:
                part=src.read(min(4<<20,left))
                require(part,'short native member')
                check.update(part)
                left-=len(part)
            require(check.hexdigest()==h,'W0 member')
        require(not src.read(1),'trailing W0 data')
    compare(tr,0,tr.reference_archive)


def initial(root,tr,recorder,binding,remote,genesis,records,permit):
    from reference import snapshot
    root.mkdir(mode=0o700)
    require(remote.bind==identity(binding) and recorder.tr is tr and recorder.binding==binding,
            'W0 scope')
    permit()
    pins=compare(tr,0,tr.reference_archive)
    require(records[0]==dict(step=0,kind='native-zero',pins=pins),'initial record')
    observation=recorder.initial()
    row=packet(root,remote.bind,0,'full',sha(canonical(records[0])),genesis,
               observation,snapshot(tr,binding),binding['layout'])
    head=sha(canonical(row))
    publish(root/'initial-seal',canonical(dict(head=head,binding=remote.bind)))
    try:
        permit()
        require(remote.persist(root/'0',row)==dict(binding=remote.bind,step=0,
                committed=True,manifest=head),'unconfirmed W0')
    except BaseException:
        remote.freeze()
        publish(root/'W0-HOLD',canonical(dict(head=head,accepted_updates=0)))
        raise
    return head

