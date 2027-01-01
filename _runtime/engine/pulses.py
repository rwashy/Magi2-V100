"""Fences flow from expert batches to non-routed rows, never in reverse."""
from queue import SimpleQueue
from lanes import Balanced,FF as VIDEO,TILE,stamp,torch

class Pulsed(Balanced):
    def __init__(self,s,trace):
        super().__init__(s,trace)
        self.queues=[SimpleQueue(),SimpleQueue()]
        self.notes=[None,None]
        # Patch only this child process, before the per-lane DMA objects are created.
        import dma
        original=dma.DMA.run
        def pump(controller,ops,window,features):
            lane=controller.lane
            d=lane.d
            assert self.jobs[d] is None and self.queues[d].empty()
            assert lane.layer==self.record['i'] and window.total>=4
            # A small burst every few expert completions. Leave the last part
            # of the expert stream free so a slow stream can finish its tail.
            n=((VIDEO-self.n if d==0 else self.n)+TILE-1)//TILE
            stride=max(3,(n+max(1,int(.74*window.total))-1)//max(1,int(.74*window.total)))
            batches=(n+stride-1)//stride
            last=max(1,int(.74*window.total))
            plan={1+int(j*(last-1)/max(1,batches-1)):min((j+1)*stride,n) for j in range(batches)}
            assert len(plan)==batches
            if self.joint_rows is not None:
                work=window.p0_work
                assert len(work)==window.total
                plan,last=self.joint.release(d,work,n)
                self.record['pulses'+str(d)]=dict(last=last,release=list(plan),total=len(work),work=sum(work),jobs=n)

            orig=lane.probe.point
            count=0
            def point(tag,stream=None):
                nonlocal count
                fence=orig(tag,stream)
                if tag=='b' and self.jobs[d] is None:
                    self.jobs[d]=self.pool.submit(self.execute,d,fence,n,*self.args)
                if tag=='d':
                    count+=1
                    if count in plan:self.queues[d].put((count,plan[count],fence))
                return fence
            lane.probe.point=point
            try:
                original(controller,ops,window,features)
                assert count==window.total and self.jobs[d] is not None
            finally:
                lane.probe.point=orig
                self.queues[d].put(None)
        dma.DMA.run=pump
    @torch.inference_mode()
    def execute(self,d,upload,n,layer,x,opts,start):
        dev=self.devices[d]
        with torch.cuda.device(d),torch.cuda.stream(dev.stream):
            dev.stream.wait_event(start)
            dev.stream.wait_event(upload)
            t0=stamp()
            if not d:
                dev.adapter(layer)
                x.record_stream(dev.stream)
            dev.load(layer)
            t1=stamp()
            data=self.buffer[:self.n] if d else x[self.n:VIDEO]
            assert (n-1)*TILE<len(data)<=n*TILE
            # Evaluate the blocks crossing the boundary first, then wrap to
            # the local prefix. Every call is still an original graph tile.
            shift=self.local_start//TILE if d and self.overflow else 0
            if shift:dev.stream.wait_event(self.incoming)
            seq=[]
            first=0
            while True:
                item=self.queues[d].get()
                if item is None:break
                count,end,fence=item
                assert first<end<=n
                dev.stream.wait_event(fence)
                a=stamp()
                if shift:
                    start_at=(first+shift)%n
                    end_at=start_at+(end-first)
                    dev.run(data[start_at*TILE:min(end_at,n)*TILE])
                    if end_at>n:dev.run(data[:(end_at-n)*TILE])
                else:dev.run(data[first*TILE:end*TILE])
                b=stamp()
                if shift and end>=n-shift and self.done is None:
                    self.done=self.trace.pipe.link[1].transfer([(self.sendbuf,self.mainbuf)],b,start)
                    self.record['returned_after_tiles']=end
                seq.append((count,first,end,a,b))
                first=end
                if first==n:
                    t2=b
                    if not d:dev.other(layer,x[VIDEO:],opts)
                    t3=stamp()
            assert first==n
            self.notes[d]=seq
            return t0,t1,t2,t3
    def feedback(self,eng,ev):
        super().feedback(eng,ev)
        for d,seq in enumerate(self.notes):
            p=eng.lanes[d].probe
            def us(x):return self.trace.us(p.offset)+round(p.anchor.elapsed_time(x)*1e3)
            self.results[-1][f'lane{d}']['bursts']=[(count,first,end,us(a),us(b)) for count,first,end,a,b in seq]
        self.notes=[None,None]
    def close(self):
        for q in self.queues:q.put(None)
        super().close()
