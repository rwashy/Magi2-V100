"""Execute the same 16-query-head exact flash calls on one or both peer devices.
No context splitting. The full key range, grouped heads, attention sinks and FP32
mass correction belong to each head independently. One device owns each output.
"""
import torch

def stamp():
    t=torch.cuda.Event(enable_timing=True)
    t.record()
    return t

class Flash:
    def __init__(self,fn,remote=32):
        assert remote in (0,16,32)
        self.fn=fn
        self.remote=remote
        self.units=[]
        self.forward=self.reverse=0
        self.link=[torch.cuda.can_device_access_peer(0,1),torch.cuda.can_device_access_peer(1,0)]
    def __call__(self,q,k,v,sinks,valid,**kw):
        assert q.device==k.device==v.device==sinks.device==torch.device('cuda:0')
        assert q.dtype==k.dtype==v.dtype==torch.float16 and q.shape[1:]==(64,128)
        assert k.shape==v.shape==(len(q),8,128) and sinks.shape==(64,)
        assert torch.cuda.current_device()==0 and 0<valid<=len(q)
        remote=self.remote
        t0=stamp()
        if not remote:
            output=self.fn(q,k,v,sinks,valid,**kw)
            t1=stamp()
            self.units.append((t0,t0,t1,t1,None,None))
            return output
        cut=64-remote
        src=(q[:,cut:],k[:,cut//8:],v[:,cut//8:],sinks[cut:])
        self.forward+=sum(x.nbytes for x in src)
        # PyTorch device-to-device copies insert waits on the corresponding
        # streams on both devices. On WDDM without direct peer access they can
        # fall back to a host staging copy. Measure this in the actual run.
        batch=[x.contiguous().to('cuda:1',non_blocking=True) for x in src]
        t1=stamp()
        with torch.cuda.device(1):
            b0=stamp()
            other=self.fn(*batch,valid)
            b1=stamp()
        primary=self.fn(q[:,:cut],k[:,:cut//8],v[:,:cut//8],sinks[:cut],valid)
        t2=stamp()
        # The upstream caller passes reuse_query only after completing RoPE.
        # Both original query views are consumed before their respective writes.
        target=q if kw.get('reuse_query') and q.is_contiguous() else torch.empty_like(q)
        target[:,:cut].copy_(primary)
        self.reverse+=other.nbytes
        target[:,cut:].copy_(other.to('cuda:0',non_blocking=True))
        t3=stamp()
        self.units.append((t0,t1,t2,t3,b0,b1))
        return target
    def summary(self):
        # Called after the normal end-of-sampling device sync. No additional
        # device fence in the production loop.
        data=[]
        for a,b,c,d,u,v in self.units:
            data.append([a.elapsed_time(b),b.elapsed_time(c),c.elapsed_time(d),a.elapsed_time(d),
                         0 if u is None else u.elapsed_time(v)])
        return dict(remote=self.remote,peer=self.link,calls=len(data),forward_bytes=self.forward,
                    reverse_bytes=self.reverse,unit='ms',fields=['send','primary','gather','total','helper'],
                    per_layer=data,seconds=[sum(r[k] for r in data)*.001 for k in range(5)])
