"""Keep normalized inputs and merged FFN outputs at their residual owner.
Distribute only 8 expert heads in both directions. No change in token or router order."""
import torch
from geometry import N
from geometry import CUT

def swap(pipe,main,peer,reverse,rec,project=None):
    # First 8 heads on device 0, last 8 on device 1. Before and after experts
    # exchange opposite, disjoint regions. No data depend on moving whole rows.
    assert main.shape==peer.shape==(N,8192) and main.is_contiguous() and peer.is_contiguous()
    a,b=[z.view(N,64,128) for z in (main,peer)]
    pairs=[(a[CUT:,32:],b[CUT:,32:]),(b[:CUT,:32],a[:CUT,:32])]
    if reverse:pairs=[(y,x) for x,y in pairs[::-1]]
    streams=[torch.cuda.current_stream(i) for i in (0,1)]
    ready=[s.record_event() for s in streams]
    before=sum(l.wire_bytes for l in pipe.link)
    done=[pipe.link[i].transfer([pair],ready[i],ready[1-i]) for i,pair in enumerate(pairs)]
    for d,s in enumerate(streams):
        s.wait_event(done[1-d])
        s.wait_stream(pipe.link[d].send)
    moved=sum(l.wire_bytes for l in pipe.link)-before
    assert moved==N*4096*2
    return moved

def pre(s,layer,x,opts,concurrent):
    assert opts.token_chunk==256 and CUT%256==0 and concurrent.local_start<=CUT
    assert x.shape==(N,6144)
    local=concurrent.side_norm
    concurrent.side_norm=None
    assert local.device.index==1 and local.shape==(CUT,6144)
    mat=layer.split_linear
    assert mat.matrix.rotated and mat.num_modality==1 and mat.out_features==8192
    if concurrent.trace.pipe.mode=='M':
        # Projection tiles line up exactly with the original 256-row GEMMs.
        with torch.cuda.device(1):
            peer=local.new_empty((N,8192))
            other=mat.weight_for(0,local.device)
        main=x.new_empty((N,8192))
        weights=(mat.weight_for(0,x.device),other)
        assert all(w.dtype==x.dtype and w.shape==(8192,6144) for w in weights)
        def tile(d,part):
            src=(x[CUT:] if d==0 else local)[part]
            dest=(main[CUT:] if d==0 else peer[:CUT])[part]
            assert part.start%256==0 and (len(src)%256==0 or part.stop>=N-CUT)
            for u,v in zip(src.split(256),dest.split(256),strict=True):
                torch.mm(s.rotate(u),weights[d].T,out=v)
        concurrent.record['dispatch_B']=swap(concurrent.trace.pipe,main,peer,False,concurrent.record,tile)
        concurrent.side_expert=peer
        return main
    # Reproduce the existing projector's rotation and 256-row GEMM calls.
    def project(src,sl):
        d=src.device
        out=src.new_empty((N,8192))
        w=mat.weight_for(0,d)
        assert w.dtype==src.dtype and w.shape==(8192,6144)
        for u,v in zip(src.split(256),out[sl].split(256),strict=True):
            torch.mm(s.rotate(u),w.T,out=v)
        return out
    with torch.cuda.device(1):
        peer=project(local,slice(0,CUT))
    main=project(x[CUT:],slice(CUT,N))
    concurrent.record['dispatch_B']=swap(concurrent.trace.pipe,main,peer,False,concurrent.record)
    concurrent.side_expert=peer
    return main

def post(layer,routed,opts,concurrent):
    peer=concurrent.side_expert
    concurrent.side_expert=None
    concurrent.record['gather_B']=swap(concurrent.trace.pipe,routed,peer,True,concurrent.record)
    with torch.cuda.device(1):
        concurrent.side_output=layer.merge_linear(peer[:CUT],opts.token_chunk)
    return layer.merge_linear(routed[CUT:],opts.token_chunk)
