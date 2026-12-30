"""Isolated snapshot comparison, exact full forwards under a depth-one queue."""
import torch as t
from concurrent.futures import ThreadPoolExecutor
from panels23 import Image
from bench21 import tick
import panel22,instrument,historical as h
class Delay:
    def __init__(self,s,c,out,st):
        self.tr=s.tr;self.async_=c['observer']=='test-delay'
        self.panel,n=panel22.material(self.tr)
        self.oracle,m=panel22.material(self.tr)
        assert not m and not n
        self.image=Image(self.tr)
        self.panel.tr=self.image
        self.stream=t.cuda.Stream()
        self.bank=[]
        self.pool=ThreadPoolExecutor(1)
        st.callback(self.pool.shutdown)
        self.future=None;self.out=out;self.times=[];self.answers=[]
        out['panel_digests']=self.answers
        out['snapshot_times']=self.times
        out['mode']='one in flight' if self.async_ else 'serial'
    def before(self,off,b,scope):pass
    def drain(self):
        if self.future is not None:
            k,answer,ms=self.future.result()
            self.image.require(k)
            assert self.bank[-1][0]==k
            self.bank[-1].append(answer)
            self.times[-1].append(ms)
            self.future=None
    def work(self,k,event):
        with t.cuda.device(0),t.cuda.stream(self.stream),t.no_grad():
            self.image.require(k)
            self.stream.wait_event(event)
            a,z=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record()
            answer=self.panel.acquire('P5')
            z.record();z.synchronize()
            self.image.require(k)
            return k,answer,a.elapsed_time(z)
    def after(self,off,b):
        self.drain()
        k=self.tr.global_step
        a=tick();self.image.refresh()
        ev=t.cuda.current_stream().record_event()
        self.times.append([k,tick()-a])
        self.bank.append([k])
        self.future=self.pool.submit(self.work,k,ev)
        if not self.async_:self.drain()
    def close(self):
        self.drain()
        for k,answer in self.bank:
            self.answers.append([k,h.digest(h.ref.envelope(answer))])
        instrument.compare(self.bank[-1][1],self.oracle.acquire('P5'))
        assert self.future is None
