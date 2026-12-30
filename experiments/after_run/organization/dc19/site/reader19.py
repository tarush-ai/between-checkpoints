"""Read-only v3d field index. Called solely by the signed lookup worker on CUDA."""
import os,json
from format19 import sha,view,tensor
import torch as t
class NoData(Exception):pass
class Reader:
    def __init__(self,idx,access,fields,eligible):
        assert t.cuda.is_available() and t.cuda.device_count()==1
        assert os.environ['DC_TEST_UUID']==os.environ['CUDA_VISIBLE_DEVICES']
        assert json.loads(os.environ['DC_ITEM'])['mode']=='lookup'
        assert idx['fields']==fields and idx['layout'] in ('step','field')
        assert sorted(map(int,idx['steps']))==list(range(idx['first'],idx['last']+1))
        self.fields=fields
        self.idx=idx
        self.access=access
        self.mask=eligible
    def legal(self,k,role,l,u):
        if role not in ('N','L','B','C','key','evidence') or not (0<=l<16 and 0<=u<1536) or not self.mask[l,u]:raise NoData
        if str(k) not in self.idx['steps']:raise NoData
    def field(self,k,name):
        if str(k) not in self.idx['steps'] or name not in self.fields:raise NoData
        file,off,size,pin=self.idx['steps'][str(k)][name]
        assert off>=0 and size==self.fields[name]['bytes']
        b=os.pread(self.access[file][0],size,off)
        assert len(b)==size and sha(b)==pin
        return view(tensor(b),dict(self.fields[name],offset=0))
    def query(self,k,role,site,l,u):
        self.legal(k,role,l,u)
        field,start,count={'N':('N',0,64),'L':('D',0,64),'B':('D',64,32),'C':('C',0,32),
             'key':('key',0,32),'evidence':('evidence',0,16)}[role]
        if not 0<=site<count:raise NoData
        return self.field(k,field).reshape(-1,16,1536)[site+start,l,u]
