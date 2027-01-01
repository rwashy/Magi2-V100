"""Six-step, same-capacity prefetch for the long per-head execution order."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from io_layout import forecast
from live_share import prefix
def configure(p):
    assert p['extra']==544 and p['initial']==416
    p.update(after_join=True,tail_pages=256,lazy_views=True)

def pick(base,width,extent,index,device,tail_pages):
    # Keep the prefix. Relocate a fixed part of the existing extension to the
    # last head. Between them the demand queue has time to read consecutive runs.
    rest=[k for k in range(base+width,base+2048) if k not in index and k not in device]
    assert len(rest)>=extent>=tail_pages and rest[-tail_pages]==base+2048-tail_pages
    result=rest[:extent-tail_pages]+rest[-tail_pages:]
    assert len(result)==len(set(result))==extent and result==sorted(result)
    return result

class Priority:
    def __init__(self,owner,trace):
        self.owner=owner
        self.log=trace
        self.pool=ThreadPoolExecutor(1,thread_name_prefix='map_ahead')
        self.pending={}
        self.events=[]
    def plan(self,l,i):
        if not 2<=i<=37 or i in l.history:return
        assert 1<=l.rounds<=6
        base=i*4096+l.d*2048
        assert l.staged is not None and len(l.staged)>=768
        # Repetition is the first interval every time, including the amount
        # of speculative I/O. The ordinary multi-step path keeps its history.
        pass_id=1 if self.log.plan.get('series') and self.log.plan.get('p0_modes') else l.rounds
        l.history[i]=forecast(i,base,l.host.index,l.dev.index,pass_id)
        l.lengths[i]=0
        l.extent[i]=len(l.history[i])
        if hasattr(self,'guide'):
            limit=prefix(l.trace,l.rounds,i) if not self.log.plan.get('series') and self.log.plan['io_mode']=='wide' else 128
            l.history[i]=self.guide.shortlist(l.rounds,i,l.d,base,l.history[i],limit)
            self.log.other.setdefault('lookahead',[]).append(dict(step=l.rounds,i=i,d=l.d,protected=limit,keys=len(l.history[i])))
    def after_join(self,lanes,i):
        if i>=37:return
        for l in lanes:
            assert l.layer==i and not l.running
            l.begin_after_join(i+1)
        self.warm(lanes,i+1)
    def ahead(self,i):
        if not (3<=i<=12 or 35<=i<=37):return
        if i in self.owner.population or i in self.pending:return
        # Separate file mapping warm-up from the next lane's DMA prefetch fence.
        # Views are live until the end of the target layer, as before.
        self.pending[i]=self.pool.submit(self.prime,i,[],True)
    def warm(self,lanes,i):
        if i in self.owner.population or i in self.pending:return
        assert i not in self.pending and all(l.running[0]==i for l in lanes)
        # Wait for completed direct lookahead on this target only. Read futures
        # without instrumentation wrappers. The lane consumes its metrics once.
        jobs=[getattr(f,'f',f) for l in lanes for f in l.running[3]]
        self.pending[i]=self.pool.submit(self.prime,i,jobs)
    def prime(self,i,jobs,early=False):
        from touch_views import touch
        from scheduler import remaining,GiB
        for job in jobs:job.result()
        spans=[s.catalog[i][1] for s in self.owner.shelves]
        size=sum(p.nbytes for fields in spans for p in fields)
        begin=self.log.us(perf_counter())
        free=remaining()
        n=ok=0
        if free>10.5*GiB+size:
            for fields in spans:
                length,good=touch(fields)
                n+=length
                ok+=int(good)
            assert n==size
            self.owner.population.add(i)
        return dict(layer=i,step=self.log.step,early=early,start=begin,end=self.log.us(perf_counter()),free=free,bytes=n,ok=ok)
    def ready(self,i):
        if i not in self.pending:return
        t=perf_counter()
        row=self.pending.pop(i).result()
        row.update(wait_s=perf_counter()-t)
        self.events.append(row)
    def close(self):
        self.pool.shutdown()
        if hasattr(self,'guide'):self.log.other['guidance']=self.guide.records
        self.log.other['rolling_views']=self.events
