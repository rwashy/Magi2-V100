"""DMD2 v3 for the local MAGI-2 ConvRot path. No replacement of routed experts."""
from contextlib import contextmanager
from pathlib import Path
import hashlib, inspect, math, textwrap, os
import torch
import torch.nn.functional as F
from safetensors import safe_open

FILE = Path(os.environ['MAGI_AV_LORA'])
SHA = '585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091'
DIMS = {'attention.linear_qkv':(6144,10240), 'attention.linear_proj':(8192,6144),
        'mlp.shared_gate_up_proj':(6144,4096), 'mlp.shared_down_proj':(2048,6144)}
PREFIXES = {f'block.layers.{i}.':i for i in range(2,38)}


class Delta:
    def __init__(self, a, b, scale, device):
        self.a = a.float().half().contiguous().to(device)
        self.b = b.float().half().contiguous().to(device)
        self.scale = scale
        self.rows = self.calls = self.bindings = 0

    def add(self, out, x):
        # The packed base sees rotate(x). LoRA was trained in the original basis.
        # Never use the rotated input here, including after SwiGLU.
        assert x.dtype == out.dtype == self.a.dtype == torch.float16
        z = F.linear(F.linear(x, self.a), self.b)
        if self.scale != 1.0:
            z.mul_(self.scale)
        self.calls += 1
        self.rows += len(x)
        return out.add_(z)


def load(device, strength):
    if not (math.isfinite(strength) and 0 < strength <= 2):
        raise ValueError('Invalid LoRA strength')
    with FILE.open('rb') as f:
        if FILE.stat().st_size != 113280072 or hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Expected the stripped 36-layer g0042 release')
    pairs = {}
    with safe_open(str(FILE),framework='pt',device='cpu') as f:
        meta = f.metadata()
        assert (meta['version'],meta['gen_step'],meta['model']) == ('v3','42','magi2')
        rank, alpha = int(meta['lora_rank']), float(meta['lora_alpha'])
        assert rank == alpha == 32
        assert set(f.keys()) == {p+k+'.lora_'+side for p in PREFIXES for k in DIMS for side in 'AB'}
        for p in PREFIXES:
            for k,(nin,nout) in DIMS.items():
                a,b=(f.get_tensor(p+k+'.lora_'+side) for side in 'AB')
                assert a.dtype == b.dtype == torch.bfloat16
                assert a.shape == (rank,nin) and b.shape == (nout,rank)
                pairs[p+k] = Delta(a,b,strength*alpha/rank,device)
    return pairs, meta


def shared_ffn(s,x,gate,down,sizes,opts,add_to=None,*,rotated=False):
    assert not rotated and add_to is None and list(sizes)==[len(x)]
    left = gate.weight_for(0,x.device)
    right = down.weight_for(0,x.device)
    result = torch.empty_like(x)
    for rows,dst in zip(x.split(opts.token_chunk),result.split(opts.token_chunk)):
        pair = gate.v3.add(F.linear(s.rotate(rows),left),rows)
        h = s.swiglu7(pair,fast=opts.fast_grouped_mm)
        down.v3.add(torch.mm(s.rotate(h),right.T,out=dst),h)
    return result


class Adapter:
    """Attach the 144 pairs only during the current exclusive sampling session."""
    def __init__(self,e,strength):
        self.s = e.s
        self.strength = strength
        self.pairs, self.metadata = load(torch.device('cuda:0'),strength)
        self.attention = e.s._attention_v3

    @contextmanager
    def active(self):
        # Called inside sample(), after executor._run_sample has installed FP16.
        s = self.s
        load0,att0,ffn0 = s._load,s._attention,s._ffn
        def attach(handle,module,prefix,device,*args,**kwargs):
            obj = load0(handle,module,prefix,device,*args,**kwargs)
            if prefix in PREFIXES:
                for k,(nin,nout) in DIMS.items():
                    proj = module.get_submodule(k)
                    assert proj.num_modality == 1 and proj.matrix.rotated
                    assert proj.matrix.fmt == 'convrot_w4a4' and proj.matrix.shape == (nout,nin)
                    proj.v3 = self.pairs[prefix+k]
                    proj.v3.bindings += 1
            return obj
        def att(a,*args,**kwargs):
            fn = self.attention if hasattr(a.linear_qkv,'v3') else att0
            return fn(a,*args,**kwargs)
        def ffn(x,gate,down,*args,**kwargs):
            if hasattr(gate,'v3'):
                return shared_ffn(s,x,gate,down,*args,**kwargs)
            return ffn0(x,gate,down,*args,**kwargs)
        s._load,s._attention,s._ffn = attach,att,ffn
        try:
            yield
        finally:
            s._load,s._attention,s._ffn = load0,att0,ffn0

    def summary(self,steps,tokens):
        pairs = list(self.pairs.values())
        assert len(pairs)==144 and all(p.rows==steps*tokens and p.bindings==steps for p in pairs)
        return dict(modules=len(pairs),rows_per_module=steps*tokens)

    def close(self):
        self.pairs.clear()
