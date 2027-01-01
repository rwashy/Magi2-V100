"""One long-sequence Top-8 reduction workspace shared by eight heads per lane.
All probabilities, expert tile boundaries, token indices and reductions are unchanged.
Transfers may read ahead across heads; the compute stream consumes heads in order.
"""
import torch

class HeadOutput:
    def __init__(self,e,rows,x,borrow=False):
        self.e=e
        self.rows=rows
        self.by_head={row[0]:row for row in rows}
        self.streamed=hasattr(e,'return_streams')
        # acquire() materializes every input head before the first flush.
        # No lane reads its original columns after that point.
        self.output=(x if x.device.index==0 else x.new_empty(8,len(x),512).transpose(0,1)) if self.streamed else torch.empty_like(x)
        if borrow and (x.device.index==0 or getattr(e,"row_borrow",False)):self.output=x
        self.routed=x.new_empty(len(x)*8,512)
        fused=getattr(e,'new_ops',None)
        self.compact=bool(fused and 'expert' in fused.enabled and e.merge8.mode==0)
        if self.compact:
            self.inv=torch.empty(len(x)*8,device=x.device,dtype=torch.int32)
        self.active=-1
        self.state=None
    def flush(self):
        if self.active<0:return
        h=self.active
        prob=self.by_head[h][2]
        n=len(self.output)
        view=self.routed.view(n,8,512)
        if getattr(self.e,'merge8',None) is not None:
            if self.compact:
                dest=self.output[:,h]
                assert dest.stride(1)==1 and dest.stride(0)%4==0 and prob.is_contiguous() and prob.dtype==torch.float
                assert self.filled==self.used
                self.e.new_ops.launch('blend_valid',n*128,self.routed,prob,self.inv,dest,n,dest.stride(0)//4,self.used,1)
                self.e.new_ops.stats[dest.device.index]['heads']+=1
            else:self.e.merge8.reduce(view,prob,self.output[:,h])
            if self.streamed and view.device.index==1:
                dst,src=self.e.return_streams
                src.wait_stream(torch.cuda.current_stream())
                data=self.output[:,h]
                assert data.is_contiguous() and data.nbytes==self.e.incoming[h].nbytes
                with torch.cuda.stream(dst),torch.cuda.stream(src):
                    self.e.incoming[h].copy_(data,non_blocking=True)
            self.state=None
            return
        for j in range(0,n,2048):
            sl=slice(j,j+2048)
            self.output[sl,h].copy_((view[sl].float()*prob[sl,:,None]).sum(1))
        self.state=None
    def __getitem__(self,h):
        if h!=self.active:
            assert h==self.active+1
            self.flush()
            self.active=h
            _,head,_,order,_=self.by_head[h]
            if self.compact:
                assert order.numel()==self.inv.numel() and order.dtype==torch.int64 and order.is_contiguous()
                self.used=sum(self.by_head[h][4])
                self.filled=0
                self.e.new_ops.launch('inverse_order',order.numel(),order,self.inv,order.numel())
            elif self.lane.surgery is not None and self.lane.surgery.enabled(self.lane):
                self.routed.zero_() # avoid reusing any uncomputed FP16 contributor
            self.state=(order//8,self.e.w.rotate(head),self.routed,order)
        return self.state

def stream_heads(e,config):
    from dma import DMA
    @torch.inference_mode()
    def layer(ops,lane,x,gate,bias,offset,i):
        with torch.cuda.device(lane.device):
            if x.device!=lane.device:lane.stats['peer_inputs']+=x.nbytes+gate.nbytes+bias.nbytes
            x,gate,bias=(z.to(lane.device) for z in (x,gate,bias))
            assert i==lane.layer and offset==lane.d*8 and gate.shape==(8,256,512)
            rows,window=lane.acquire(x,gate,bias,offset)
            window.ordered=True
            if lane.pipeline is None:
                lane.pipeline=DMA(e,lane,config['lead'],config['banks'],True)
            assert lane.pipeline.compute==torch.cuda.current_stream(lane.device)
            features=HeadOutput(e,rows,x,getattr(e,'borrow_main',False))
            features.lane=lane
            lane.pipeline.run(ops,window,features)
            assert features.active==7
            features.flush()
            lane.release_head()
            return features.output
    return layer
