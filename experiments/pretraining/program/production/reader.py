"""Independent wire reader, chunk index and source lookup. CPU decoder tests use dummy bytes only."""
from bisect import bisect_right
from itertools import accumulate
from math import isfinite,prod
from struct import unpack_from,iter_unpack
from v3 import sha,pin,require,parse,canonical,SCHEMA,fields

OFF=[0,1769696,11206880,17498336,17793248,30376160,30378208,33523936,33548512,36694240,
     38267104,38463712,38660320,38955232,39250144,39545056,39839968,40134880,40429792,49866976]
NAMES='legacy F N stats D scores C edges key evidence A2 arg grad theta movement alignment moment1 moment2 E H'.split()
SUPPORT=dict(zip('slots M T512 header T CE Bedge copy_edit natural natural_edit reserved'.split(),
                 [0,3072,199680,200192,204292,207876,993924,1043076,1043716,1043972,1046532]))
def offsets(k):
    pos=dict(zip(NAMES,OFF)) if k else dict(legacy=0,**{n:p-10027008 for n,p in zip(NAMES[2:10],OFF[2:10])},H=28240096)
    start=50346208 if k else 28719328
    pos.update({n:start+p for n,p in SUPPORT.items()})
    return pos

def doc(buf):
    n,=unpack_from('<I',buf)
    require(0<n<=len(buf)-4 and not any(buf[4+n:]),'length or tail')
    return parse(buf[4:4+n]),n

def decode(body,k,binding,mode,*,dummy=False):
    require(len(body)==(51394784 if k else 29767904) and mode in ('P3','P5') and pin(binding),'frame identity')
    table=fields(k)
    positions=offsets(k)
    require(positions=={n:f['offset'] for n,f in table.items()},'offset')
    parts={n:memoryview(body)[a:a+table[n]['bytes']] for n,a in positions.items()}
    h,_=doc(parts['header'])
    arms=3 if mode=='P3' else 5
    length=0
    if k:
        data,length=doc(parts['T'])
        require(set(data)==set('attempt before after accepted tokens mask order loss optimizer successor verification T_d T_l'.split())
                and data['attempt']==data['after']==k and data['before']==k-1 and data['accepted'] is True
                and data['order']==dict(first_sequence=96*(k-1),count=96,packed_bytes=393216*(k-1))
                and all(pin(data[n]) for n in ('tokens','mask','optimizer','successor','verification'))
                and data['T_l']['tokens']==196608*k and data['T_l']['cursor']==96*k and isfinite(data['loss']),'T')
    else:
        require(all(not any(parts[n]) for n in ('slots','M','T512','CE','T')),'W0')
    expected=dict(version=3,schema=SCHEMA,binding=binding,operator='right-padded-248x37-f32',score='binding-v2',
                  native_dtype='bf16' if k else None,mode=mode,present=[j<arms for j in range(5)],O=False,
                  roles=['N64-fixed','L64','B32','O32-placeholder','C32','context24'],step=k,draw=k,
                  pre=k-1 if k else None,post=k,training=bool(k),T_length=length)
    require(canonical(h)==canonical(expected),'binding')
    require(not any(parts['reserved']) and not any(parts['copy_edit'][arms*128:])
            and not any(parts['natural_edit'][arms*512:]),'inactive or reserved')
    # Real numerical checks in device.validate; never silently skip on CPU.
    if not dummy:
        from device import validate
        validate(parts,k,data if k else None)
        return parts
    valid=[]
    if k:
        b=parts['T512']
        vals=unpack_from('<32d',b)
        c=unpack_from('<32I',b,256)
        require(c[2:4]==(196608,2047) and c[4] in (0,4) and c[5:7]==(99,1) and not any(c[8:])
                and bytes(b[384:483])==bytes([31])*99 and not any(b[483:]) and c[7]|(1<<11)|(1<<15)==0x7fffffff
                and all(isfinite(x) and (c[7]>>i&1 or x==0) for i,x in enumerate(vals)),'diagnostics')
        counts=[0,0]
        for i,(row,base,word,pair) in enumerate(iter_unpack('<4q',parts['slots'])):
            mask=parts['M'][2048*i:2048*(i+1)]
            n=sum(mask)
            t=(word&4095)-1
            counts[i//48]+=n
            require(max(mask)<=1 and mask[-1]==0 and row==(k-1)*96+i and base==2048*row
                    and word==(t+1)|((n>0)<<12)|((i//48)<<13)|(n<<14)|((n>0)<<26)|(1<<30)
                    and ((not n and t==pair==-1) or (n and 0<=t<2047 and mask[t] and
                    0<=pair>>32<50280 and pair&0xffffffff<50280)),'slot')
            valid.append(bool(n))
        require(tuple(counts)==c[:2] and sum(counts)==data['T_d']['eligible']
                and sum(valid)==data['T_d']['nonempty'],'counts')
        require(all((x&131071)<98304 and x<262144 for x, in iter_unpack('<I',parts['arg'])),'arg')
    for name,f in table.items():
        if f['dtype']!='f32': continue
        for i,(word,) in enumerate(iter_unpack('<I',parts[name])):
            if name=='F' and not valid[i//24576]: require(word==0x7fc00000,'unsupported F')
            elif name=='E' and not valid[i//24576]: require(word&0x7fffffff==0,'unsupported E')
            elif name=='CE' and not parts['M'][i+i//2047]: require(word==0,'ignored CE')
            elif name!='alignment' or word!=0x7fc00000: require(word&0x7f800000!=0x7f800000,'nonfinite')
    return parts

CHUNK=4<<20
def chunks(data):
    return [sha(data[a:a+CHUNK]) for a in range(0,len(data),CHUNK)]

def read_spans(fetch,n,pins,spans):
    """fetch(a,b) is half-open. pins come from an authenticated manifest."""
    require(len(pins)==(n+CHUNK-1)//CHUNK,'chunk index')
    needed=set()
    for a,b in spans:
        require(0<=a<b<=n,'span')
        needed.update(range(a//CHUNK,(b-1)//CHUNK+1))
    cache={}
    for i in sorted(needed):
        if i in cache: continue
        end=i+1
        while end in needed and end<i+8: end+=1
        buf=fetch(i*CHUNK,min(n,end*CHUNK))
        require(len(buf)==min(n,end*CHUNK)-i*CHUNK,'partial read')
        for j in range(i,end):
            piece=buf[(j-i)*CHUNK:(j-i+1)*CHUNK]
            require(sha(piece)==pins[j],'corrupt range')
            cache[j]=piece
    return [b''.join(cache[i] for i in range(a//CHUNK,(b-1)//CHUNK+1))[a%CHUNK:a%CHUNK+b-a] for a,b in spans]

def span(k,name,*indices):
    f=fields(k)[name]
    shape=f['shape']
    require(len(indices)<=len(shape),'rank')
    a,n=offsets(k)[name],f['bytes']
    for i,s in zip(indices,shape):
        require(type(i) is int and 0<=i<s,'index')
        n//=s
        a+=i*n
    return a,a+n

def source(manifest,packed,t):
    """packed is the value at order[96*(k-1)+i], supplied from authenticated order."""
    paths=manifest['paths']
    ends=list(accumulate(manifest['files'][p][0]//4096 for p in paths))
    require(0<=packed<ends[-1] and 0<=t<2048,'address')
    j=bisect_right(ends,packed)
    return j,paths[j],2048*(packed-(ends[j-1] if j else 0))+t
