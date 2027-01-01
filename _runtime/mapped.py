"""Read-only Windows file mappings for non-expert tensors. The expert bank stays on RealDisk."""
import mmap,json,struct,math
def load_dense(path,j,fields,mem,torch):
    types={'U8':torch.uint8,'I8':torch.int8,'F32':torch.float32}
    with open(path,'rb') as f:
        n,=struct.unpack('<Q',f.read(8))
        if not 0<n<16*1024**2:raise ValueError(path)
        entries=json.loads(f.read(n))
        view=mmap.mmap(f.fileno(),length=0,access=mmap.ACCESS_READ)
    mem.readonly_mapping=view
    entries.pop('__metadata__',None)
    touched=0
    for key,entry in entries.items():
        shape=entry['shape']
        dtype=types[entry['dtype']]
        start,end=entry['data_offsets']
        size=math.prod(shape)
        if start<0 or end-start!=dtype.itemsize*size or n+8+end>len(view):
            raise ValueError(key)
        if key in fields:
            value=torch.empty(shape,device='meta',dtype=dtype)
        else:
            # The CPU tensors are immutable inputs. OS-level write protection stays enabled.
            lo,hi=8+n+start,8+n+end
            touched+=sum(memoryview(view)[lo:hi:4096])+view[hi-1]
            value=torch.frombuffer(view,dtype=dtype,count=size,offset=lo).reshape(shape)
        mem.data[key]=value
    if not fields.issubset(mem.data):raise ValueError((j,fields-set(mem.data)))
    return touched
