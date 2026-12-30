"""Atlas v3. All offsets are absolute. No native struct alignment."""
import hashlib, json, math, re, struct
from custody import require

END=29052
FRAME=1048576
OBS=51394784
P0=29767904
SIZE={'native':305638389,'full':916738976,'weights':305579520,'observation':0}
SLICE=('grad','theta','movement','alignment','moment1','moment2')
DIAG='S0 S1 contribution0 contribution1 C preclip coefficient q G1 increment cross cosine ratio theta delta alignment m v residual G_delta theta_delta post worst decay beta1 beta2 epsilon min_step max_step max_G max_delta reserved'.split()
COUNTS='eligible0 eligible1 denominator finite status active groups valid'.split()
def sha(b): return hashlib.sha256(b).hexdigest()
def pin(h): return isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h) is not None
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def parse(raw):
    def unique(pairs):
        require(len(dict(pairs))==len(pairs),'duplicate')
        return dict(pairs)
    x=json.loads(bytes(raw),object_pairs_hook=unique)
    require(canonical(x)==raw,'noncanonical')
    return x
def step(k):
    require(type(k) is int and 0<=k<=END,'step')
    return k
def tier(k):
    if not step(k): return 'native'
    if k==END or k%120==0: return 'full'
    return 'weights' if k%20==0 else 'observation'
def extent(k): return OBS if step(k) else P0

def layout(training):
    fields={}
    off=0
    def add(name,shape,source,phase='post',dtype='f32',denominator='one',valid='all',unit='activation'):
        nonlocal off
        n=math.prod(shape)*dict(f32=4,u32=4,i64=8,bool8=1,bytes=1)[dtype]
        fields[name]=dict(shape=list(shape),dtype=dtype,offset=off,bytes=n,phase=phase,source=source,
                          denominator=denominator,valid=valid,unit=unit,cadence='per update' if training else 'genesis',
                          reconstruction='direct little endian C order')
        off+=n
    add('legacy',(442424 if training else 294968,),'native triple if training, copy triple/margin, context triple/margin',
        'mixed' if training else 'post',denominator='98304 native, 592 copy, 432 context per half, one per margin',unit='product, fraction, logits')
    if training: add('F',(96,16,1536),'sampled product','pre',valid='slot valid else canonical NaN')
    add('N',(64,16,1536),'natural q31')
    add('stats',(3,16,1536),'N weighted mean, square, positive',denominator='monitor weights')
    add('D',(128,16,1536),'L B O q31',valid='O shape only')
    add('scores',(128,4),'options A B LSE A-B',valid='O shape only',unit='logits')
    add('C',(32,16,1536),'copy q36')
    add('edges',(32,16,12),'copy 36 to 13',denominator='37 keys',unit='probability')
    add('key',(32,16,1536),'binding q30')
    add('evidence',(8,2,16,1536),'binding quartet q21 q25')
    if training:
        add('A2',(2,16,1536),'mean square','pre',denominator='98304',unit='squared activation')
        add('arg',(2,16,1536),'first absolute maximum with sign in bit 17','pre','u32',unit='site')
        for name in SLICE:
            add(name,(3,16,1536),'up gate down '+name,'transition',unit='cosine' if name=='alignment' else 'L2',
                valid='positive norms else canonical NaN' if name=='alignment' else 'all')
        add('E',(96,16,1536),'negative activation times loss gradient summed over sites','pre',denominator='196608',unit='nats')
    add('H',(312,384),'normalized score sites then lexical post-exposure')
    start=off
    for name,shape,dtype,source in [('slots',(96,1,4),'i64','row start position pair'),('M',(96,2048),'bool8','shifted support'),
                  ('T512',(512,),'bytes','optimizer diagnostics'),('header',(4100,),'bytes','u32 length + canonical JSON'),
                  ('T',(3584,),'bytes','u32 length + deterministic JSON'),('CE',(96,2047),'f32','unreduced fused CE')]:
        add(name,shape,source,'binding' if name=='header' else 'transition',dtype,
            valid='M' if name=='CE' and training else 'all' if training or name=='header' else 'reserved zero',
            unit='nats' if name=='CE' else 'metadata')
    add('Bedge',(32,16,12,2),'binding 31 to 21,25',denominator='32 keys',unit='probability')
    add('copy_edit',(5,32),'copy deletions',valid='active arms',unit='logits')
    add('natural',(64,),'successor log p',unit='nats')
    add('natural_edit',(5,64,2),'successor log p, TV',valid='active arms',unit='nats, probability')
    add('reserved',(2044,),'zero','reserved','bytes',valid='never',unit='bytes')
    require(off-start==FRAME and off==(OBS if training else P0),'extent')
    return fields

MAP=dict(version=3,zero=layout(False),update=layout(True),f64=DIAG,u32=COUNTS,
         flags='u8[99] at 384, grad/advanced/pre/post/moments, zero to 512')
SCHEMA=sha(canonical(MAP))
def fields(k): return MAP['update' if step(k) else 'zero']

def header(k,binding,mode,length):
    require(pin(binding) and mode in ('P3','P5') and 0<=length<=3580 and bool(length)==bool(step(k)),'header')
    return dict(version=3,schema=SCHEMA,binding=binding,operator='right-padded-248x37-f32',score='binding-v2',
                native_dtype='bf16' if k else None,mode=mode,present=[i<int(mode[1]) for i in range(5)],
                O=False,roles=['N64-fixed','L64','B32','O32-placeholder','C32','context24'],
                step=k,draw=k,pre=k-1 if k else None,post=k,training=bool(k),T_length=length)

def region(raw,size):
    require(len(raw)<=size-4,'json overflow')
    return (struct.pack('<I',len(raw))+raw).ljust(size,b'\0')

def encode(k,binding,mode,parts,telemetry=None):
    table=fields(k)
    data=dict(parts)
    require(not {'T','header','reserved'}.intersection(data),'owned fields')
    if k:
        raw=canonical(telemetry)
        data['T']=region(raw,3584)
    else:
        require(telemetry is None,'genesis')
        raw=b''
        for key in ('slots','M','T512','T','CE'):
            require(key not in data,'training at genesis')
            data[key]=bytes(table[key]['bytes'])
    data['header']=region(canonical(header(k,binding,mode,len(raw))),4100)
    data['reserved']=bytes(2044)
    require(data.keys()==table.keys(),'inventory')
    for key,f in table.items():
        require(memoryview(data[key]).nbytes==f['bytes'],key)
    return b''.join(data[n] for n in table)

