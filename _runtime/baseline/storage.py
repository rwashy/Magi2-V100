"""Synthetic or local-only safetensors source. A Pipeline instance owns exactly one checkpoint."""
from common import *
from pager import Disk,K,C
import math
from collections import Counter
class Memory:
    def __init__(self):self.data={}
    def keys(self):return self.data.keys()
    def get_tensor(self,k):return self.data[k]
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def add(self,model,prefix):
        for key,tensor in model.state_dict().items():
            name=prefix+key
            shape=tuple(tensor.shape)
            if tensor.dtype==torch.float32:
                self.data[name]=torch.ones(shape) if 'norm' in key else torch.randn(shape)*.01
                continue
            key=name.removesuffix('.weight')
            spec=dict(format=FMT,convrot_groupsize=256)
            device='cpu'
            if len(shape)==3:
                device='meta'
                spec['num_experts']=shape[0]
            self.data[key+'.comfy_quant']=torch.tensor(list(json.dumps(spec).encode()),dtype=torch.uint8)
            self.data[key+'.weight']=torch.randint(0,256,(*shape[:-1],shape[-1]//2),dtype=torch.uint8,device=device).view(torch.int8)
            # Synthetic down projections use a smaller output gain across 40 independently random layers.
            gain=.125 if any(term in key for term in ('down_proj','merge_linear','linear_proj')) else 1.
            self.data[key+'.weight_scale']=torch.full(shape[:-1],gain/math.sqrt(shape[-1])/4.6,device=device)
    @property
    def size(self):return sum(t.nbytes for t in self.data.values() if not t.is_meta)

class Source:
    def __init__(self,config,indices,root=None):
        self.cfg=config
        self.real=root is not None
        self.offsets={}
        self.ram=0
        if root is not None:
            self.files=w.inspect_checkpoint(root,40)
            if config!=load_config(str(cfgfile)).arch_config:raise ValueError('official layout required')
            for i in config.moe_config.moe_layers:self.offsets[i]=self.inspect(self.files[i+1],i)
        else:
            self.files=[Memory() for _ in range(41)]
            with torch.device('meta'):
                pre=m.PreAdapter(config);post=m.PostAdapter(config)
            self.files[0].add(pre,'pre_adapter.')
            self.files[0].add(post,'post_adapter.')
            for i in indices:
                with torch.device('meta'):layer=m.TransformerLayer(config,i)
                self.files[i+1].add(layer,f'block.layers.{i}.')
            self.ram=sum(x.size for x in self.files)
    @staticmethod
    def inspect(path,i,expected=4096):
        import struct
        with open(path,'rb') as f:
            length=struct.unpack('<Q',f.read(8))[0]
            if length>16*MiB:raise ValueError('header size')
            h=json.loads(f.read(length))
        starts=[]
        for field,sh,typ in zip(FIELDS,[(4096,256),(4096,),(512,1024),(512,)],['I8','F32','I8','F32']):
            spec=h[field.replace('layers.0.',f'layers.{i}.')]
            lo,hi=spec['data_offsets']
            if (spec['shape']!=[expected,*sh] or spec['dtype']!=typ
                or hi-lo!=expected*math.prod(sh)*(4 if typ=='F32' else 1)
                or lo<0 or hi+8+length>path.stat().st_size):
                raise ValueError('incompatible ConvRot expert layout')
            starts.append(8+length+lo)
        return starts
    def open(self,file,**kw):
        return safe_open(file,**kw) if self.real else file

class RealDisk(Disk):
    def __init__(self,stats,source):
        self.stats=stats; self.source=source
        self.fd=None;self.direct=True
        self.buf=C.create_string_buffer(BATCH*1048576+12288)
        self.align=(C.addressof(self.buf)+4095)&~4095
        self.current=-1
    def fetch(self,first,target):
        i,e=divmod(first,4096)
        assert e+len(target)<=4096
        if self.current!=i:
            self.close()
            self.fd=K.CreateFileW(str(self.source.files[i+1]),0x80000000,3,None,3,0x20000000,None)
            if self.fd==C.c_void_p(-1).value:
                self.fd=None
                raise C.WinError(C.get_last_error())
            self.current=i
        # Parent method validates a small local index. Translate to this batch's actual byte range.
        from pager import SIZES
        self.starts=[x+e*n for x,n in zip(self.source.offsets[i],SIZES)]
        super().fetch(0,target)

class StreamLane(Lane):
    def __init__(self,d,host,dev,source):
        super().__init__(d,host,dev,'fixed',True,True)
        self.real=source.real
        if not self.real:raise ValueError('Real checkpoint required')
        self.disk=RealDisk(self.stats,source)
    def address(self,key):return key
    @torch.inference_mode()
    def fill(self,slot,missing,admit_after):
        if self.sent[slot] is not None:self.sent[slot].synchronize()
        dst=self.hostbuf[slot]
        pending=[]
        for pos,key in missing:
            idx=self.host.find(key)
            if idx is None:pending.append((pos,key))
            else:dst[pos].copy_(self.host.data[idx])
        while pending:
            pos,key=pending.pop(0)
            start=self.address(key)
            keys=[key]
            while pending and pending[0][0]==pos+len(keys) and self.address(pending[0][1])==start+len(keys):
                keys.append(pending.pop(0)[1])
            self.disk.fetch(start,dst[pos:pos+len(keys)])
            for j,k in enumerate(keys):
                if pos+j>=admit_after:self.host.put(k,dst[pos+j])
    def shrink(self,host,dev):
        # Only called at completed layer boundaries. Drop whole slabs to release actual storage.
        torch.cuda.synchronize(self.device)
        for name,target,device in [('host',host,'cpu'),('dev',dev,self.device)]:
            old=getattr(self,name)
            if len(old.data)<=target:continue
            self.stats[name+'_released_pages']+=len(old.data)-target
            self.stats[name+'_discarded']+=len(old.index)
            setattr(self,name,None)
            del old
            setattr(self,name,Slots(target,device,'fixed',self.stats,'ram' if name=='host' else 'gpu'))
        self.gpu_prefix=len(self.dev.data)
    def budget(self,forced=False):
        free,total=torch.cuda.mem_get_info(self.device)
        reserve=int(4*1024**3)
        host=len(self.host.data)
        dev=len(self.dev.data)
        ram=psutil.virtual_memory().available
        if forced or ram<10*1024**3: host=0
        if forced or free<reserve:dev=0
        if host<len(self.host.data) or dev<len(self.dev.data):self.shrink(host,dev)
        if not forced and (ram<3*1024**3 or free<1024**3):raise MemoryError('stopped at admission reserve')
