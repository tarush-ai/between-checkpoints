"""CUDA-only F-stream acquisition. No training entrypoint or optimizer."""
import torch as t
import joint03 as x


def draw_once(mask,attempt):
    # The caller supplies the actual loss-aligned predictor mask, not attention_mask.
    rng=t.cuda.get_rng_state()
    draw=x.training_sample(mask,attempt)
    assert t.equal(t.cuda.get_rng_state().cuda(),rng.cuda())
    index,valid=draw['index'],draw['valid']
    assert t.equal(mask.gather(1,index.clamp_min(0)) & valid,valid)
    assert (index[~valid]==-1).all() and ((index[valid]>=0)&(index[valid]<2047)).all()
    assert t.equal(valid.sum(1),draw['n8']) and t.equal(valid[:,0].long(),draw['n1'])
    ordered=index.sort(1).values
    assert ((ordered[:,1:]!=ordered[:,:-1]) | (ordered[:,1:]==-1)).all()
    return draw


def slots(draw,k,absolute_starts,row_ids,tokens):
    """32 bytes per site. Pack count and sample size to retain exact n/N, including n=0."""
    assert k in (1,8)
    assert all(v.is_cuda and v.shape==(96,) and v.dtype==t.long for v in (absolute_starts,row_ids))
    loc=draw['index'][:,:k]
    def cover(z):
        return z[:,None].expand(-1,k)
    assert tokens.is_cuda and tokens.shape==(96,2048) and tokens.dtype==t.long
    idx=loc.clamp_min(0)
    # Four little-endian 64-bit words. Sequence key, absolute start, packed
    # position+1:12 / valid:1 / micro:1 / eligible:12 / selected:4 / schema:8,
    # then two uint32 IDs (observed low). Invalid implies no observed IDs.
    meta=(loc+1)|((loc>=0).long()<<12)|((x.indices(96)[:,None]//48)<<13)
    meta=meta|(cover(draw['count'])<<14)|(cover(draw['n'+str(k)])<<26)|(1<<30)
    pair=tokens.gather(1,idx)|(tokens.gather(1,idx+1)<<32)
    return t.stack((cover(row_ids),cover(absolute_starts),meta,pair.masked_fill(loc<0,-1)),2).contiguous()


def summary(native):
    a=native.detach().float().view(-1,1536)
    return t.stack((a.mean(0),a.abs().amax(0),(a>0).float().mean(0)))


class Native:
    """S4 adapter. Call once per attempted update, attach before forward only."""
    def __init__(self,draw,k):
        assert k in (0,1,8)
        self.draw,self.k=draw,k
        self.handles=[]
        self.summaries=[]
        self.sample=[]
        self.dtype=None

    @t.no_grad()
    def take(self,b,i,out):
        assert b*16+i==len(self.summaries) and 0<=i<16 and b in (0,1)
        assert out.is_cuda and out.shape==(48,2048,1536)
        if self.dtype is None:
            self.dtype=out.dtype
        assert self.dtype==out.dtype and out.dtype in (t.bfloat16,t.float16,t.float32)
        self.summaries.append(summary(out))
        if self.k:
            self.sample.append(x.training_layer(out,self.draw,b,self.k))

    def attach(self,blocks,b):
        assert not self.handles and len(blocks)==16 and len(self.summaries)==16*b
        for i,block in enumerate(blocks):
            def hook(module,args,out,i=i):
                self.take(b,i,out)
            self.handles.append(block.act.register_forward_hook(hook))

    def remove(self,b):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        assert len(self.summaries)==16*(b+1)

    def result(self):
        assert len(self.summaries)==32 and not self.handles
        out=dict(summary=t.stack(self.summaries).view(2,16,3,1536))
        if self.k:
            out['F']=t.stack(self.sample).view(2,16,48,self.k,1536).permute(
                0,2,3,1,4).contiguous().view(96,self.k,16,1536)
        return out


def fake_stream():
    # Synthetic pre-materialized activations for acquisition-only timing.
    # Cold and attended data are deliberately not claimed.
    mask=t.ones((96,2048),dtype=t.bool,device='cuda')
    mask[:,-1]=False
    mask[0]=False
    mask[1,3:]=False
    mask[2,1::2]=False
    draw=draw_once(mask,1)
    again=draw_once(mask,1)
    assert all(t.equal(draw[k],again[k]) for k in draw)
    g=x.gen(320)
    layers=[t.randn((48,2048,1536),device='cuda',dtype=t.bfloat16,generator=g)
            for _ in range(32)]
    starts=x.indices(96)*2048
    row_ids=x.indices(96)
    tokens=t.randint(2,46000,(96,2048),device='cuda',generator=g)
    def collect(k,include_draw=False):
        sample=x.training_sample(mask,1) if include_draw and k else draw
        lane=Native(sample,k)
        for n,prod in enumerate(layers):
            lane.take(n//16,n%16,prod)
        result=lane.result()
        if k:
            result['slots']=slots(sample,k,starts,row_ids,tokens)
        return result

    baseline=collect(0)
    first=collect(1)
    eight=collect(8)
    assert t.equal(first['summary'],baseline['summary']) and t.equal(eight['summary'],baseline['summary'])
    for k,out in ((1,first),(8,eight)):
        valid=draw['valid'][:,:k]
        assert t.isfinite(out['F'][valid]).all() and t.isnan(out['F'][~valid]).all()
        assert out['slots'].shape==(96,k,4)
        seq,start,meta,pair=out['slots'].unbind(2)
        assert t.equal(seq,row_ids[:,None].expand_as(seq)) and t.equal(start,seq*2048)
        assert t.equal((meta&4095)-1,draw['index'][:,:k])
        assert t.equal(valid,((meta>>12)&1).bool()) and t.equal((meta>>13)&1,seq//48)
        assert t.equal((meta>>14)&4095,draw['count'][:,None].expand_as(seq))
        assert t.equal((meta>>26)&15,valid.sum(1)[:,None].expand_as(seq))
        assert (meta>>30==1).all() and (pair[~valid]==-1).all()
        i=draw['index'][:,:k][valid]
        assert t.equal(pair[valid]&0xffffffff,tokens[seq[valid],i])
        assert t.equal(pair[valid]>>32,tokens[seq[valid],i+1])
        # Independent flat-offset gather and bitwise storage comparison.
        for n,prod in enumerate(layers):
            b,i=divmod(n,16)
            sl=slice(48*b,48*b+48)
            local=valid[sl]
            ids=draw['index'][sl,:k]+x.indices(48)[:,None]*2048
            expected=prod.flatten(0,1).index_select(0,ids[local]).float()
            saved=out['F'][sl,:,i][local]
            assert t.equal(saved.view(t.int32),expected.view(t.int32))
    keep=draw['valid'][:,0]
    assert t.equal(first['F'][keep,0],eight['F'][keep,0])
    return collect,draw,mask

