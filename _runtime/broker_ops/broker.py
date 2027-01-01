"""Bounded, work-conserving NVMe arbiter. No device barrier and no GPU work
inside the read dispatcher. Only per-lane pending counts and readiness matter.
"""
from collections import deque,Counter
from concurrent.futures import Future
from threading import Thread,Condition
from time import perf_counter as now

class Channel:
    def __init__(self,owner,lane,early=False):
        self.owner=owner
        self.lane=lane
        self.early=early
        self.pending=set()
        self.closed=False
    def submit(self,fn,*args):
        with self.owner.cv:
            if self.closed or self.owner.done:raise RuntimeError('closed NVMe channel')
            fut=Future()
            self.pending.add(fut)
            self.owner.put(self,fn,args,fut)
            return fut
    def shutdown(self,wait=True):
        # Keep ctypes pointers, destination buffers, and file handles alive
        # until all Windows requests belonging to this channel have drained.
        with self.owner.cv:
            self.closed=True
            if wait:self.owner.cv.wait_for(lambda:not self.pending)

class Broker:
    def __init__(self,workers=3,fifo=False,balance=True):
        self.cv=Condition()
        self.workers=workers
        self.fifo=fifo
        self.done=False
        self.queues=[deque(),deque()]
        self.inflight=[0,0]
        self.ready=[0,0]
        self.blocked=[False,False]
        self.stats=Counter()
        self.serial=0
        self.last=-1
        self.balance=balance
        self.generation=[None,None]
        self.load=[0,0]
        self.sent=[0,0]
        self.complete=[0,0]
        self.wait=[0.,0.]
        self.log=[]
        self.threads=[Thread(target=self._loop,name='magi-io-%d'%i,daemon=True) for i in range(workers)]
        for th in self.threads:th.start()
    def feed(self,lane,early=False):
        return Channel(self,lane,early)
    def set_load(self,d,generation,cold):
        with self.cv:
            self.generation[d]=generation
            self.load[d]=cold
            self.sent[d]=self.complete[d]=0
    def hint(self,d,waiting,ready):
        with self.cv:
            self.blocked[d]=waiting
            self.ready[d]=min(8,max(0,ready))
    def put(self,c,fn,args,fut):
        d=c.lane
        q=self.queues[d]
        self.serial+=1
        cold=0 if c.early or not self.balance or len(args)<7 else args[5].count(-1)
        q.append((self.serial,now(),c,fn,args,fut,cold,self.generation[d]))
        self.stats['peak_queue']=max(self.stats['peak_queue'],len(self.queues[0])+len(self.queues[1]))
        self.cv.notify()
    def pick(self):
        # Rank the next reader, not the GPU. A lane never waits for its peer.
        q0,q1=self.queues
        if not q0 or not q1:
            self.stats['only_one_eligible']+=1
            return int(not q0)
        self.stats['both_eligible']+=1
        if self.fifo:return int(q0[0][0]>q1[0][0])
        # Work current demand ahead of a speculative next-layer request;
        # age the latter back into eligibility. Spare bandwidth is loaned
        # to the lane with fewer ready and in-flight tiles.
        tick=now()
        if self.balance and self.generation[0]==self.generation[1] and all(self.load):
            if not q0[0][2].early and not q1[0][2].early:
                # Compare normalized cold work and account for unfinished jobs.
                progress=[(.7*self.sent[j]+.3*self.complete[j])/self.load[j] for j in (0,1)]
                if abs(progress[0]-progress[1])>.014:
                    self.stats['rebalanced']+=1
                    return int(progress[0]>progress[1])
        def priority(i):
            f=self.queues[i][0]
            age=tick-f[1]
            return (int(age>.25),int(not f[2].early or age>.065),int(self.blocked[i]),
                    -self.inflight[i]-.40*self.ready[i]+min(age*6.,1.5),-f[0])
        x=int(priority(1)>priority(0))
        if self.blocked[x] and not self.blocked[1-x]:self.stats['urgent']+=1
        if self.queues[x][0][0]>self.queues[1-x][0][0]:self.stats['advanced']+=1
        return x
    def _loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.done or any(self.queues))
                if not any(self.queues):return
                d=self.pick()
                seq,t0,ch,fn,args,fut,cold,generation=self.queues[d].popleft()
                if self.generation[d]==generation:self.sent[d]+=cold
                self.inflight[d]+=1
                self.stats['max_active']=max(self.stats['max_active'],sum(self.inflight))
                self.stats['max_lane_'+str(d)]=max(self.stats['max_lane_'+str(d)],self.inflight[d])
                self.wait[d]+=now()-t0
                self.stats['lookahead' if ch.early else 'demand']+=1
                self.stats['issued_'+str(d)]+=1
                if self.last>=0 and d!=self.last:self.stats['switch']+=1
                self.last=d
            try:
                if fut.set_running_or_notify_cancel():
                    try:fut.set_result(fn(*args))
                    except BaseException as exc:fut.set_exception(exc)
            finally:
                with self.cv:
                    if self.generation[d]==generation:self.complete[d]+=cold
                    self.inflight[d]-=1
                    ch.pending.remove(fut)
                    if ch.closed and not ch.pending:self.cv.notify_all()
                del fn,args,ch,fut
    def close(self):
        with self.cv:
            self.done=True
            self.cv.notify_all()
        for th in self.threads:th.join()
        assert not any(self.inflight) and not any(self.queues)
    def summary(self):
        return dict(workers=self.workers,balance=self.balance,fifo=self.fifo,metrics=dict(self.stats),queue_wait_sum_s=self.wait)
