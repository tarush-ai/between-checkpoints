"""One in-flight reader on already published discovery records. No extra devices."""
from concurrent.futures import ThreadPoolExecutor
import os,time,json,torch as t,hashlib
from format19 import view
from pathlib import Path
import v3
class Reader:
    def __init__(self,c,mask):
        self.queue=ThreadPoolExecutor(1);self.future=None;self.rows=[]
        self.calls=c['analysis']
        self.mask=mask;self.stream=t.cuda.Stream()
        self.stream.wait_stream(t.cuda.current_stream())
        self.inputs=json.loads(Path('grant.json').read_bytes())['inputs']
    def work(self,k):
        with t.cuda.device(0),t.cuda.stream(self.stream):
            now=time.perf_counter()
            f,pin=self.inputs['source'+str(k)]
            raw=os.pread(f,51394784,0)
            assert hashlib.sha256(raw).hexdigest()==pin
            io=time.perf_counter()
            a=t.frombuffer(bytearray(raw),dtype=t.uint8).cuda()
            z=view(a,v3.fields(k)['N'])[:,self.mask]
            top=z.abs().max(0).indices
            signed=z.gather(0,top[None])
            count=(signed<0).sum()
            self.stream.synchronize()
            return [k,io-now,time.perf_counter()-io,int(count)]
    def start(self,k):
        if (self.calls=='limited' and k%2==0) or self.calls=='full':
            self.drain()
            self.future=self.queue.submit(self.work,k)
    def drain(self):
        if self.future:
            self.rows.append(self.future.result());self.future=None
    def close(self):
        self.drain();self.queue.shutdown()
        return self.rows
