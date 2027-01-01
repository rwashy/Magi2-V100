"""Keep each upstream temporal window intact. Split individual 3D operators with their true halos."""
import sys,os,mmap,json,time
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(here),str(root/"attention"),str(root/'av'),str(root)]
from geometry import configure
mode="single" if "--single" in sys.argv else "dual"
shape=configure(json.loads((Path(__import__('os').environ['MAGI_AV_TEMP'])/sys.argv[2]/f"{mode}.json").read_text("utf8"))["plan"])
from sequence import V,A,SIZE,sha
import psutil,pynvml as nv
physical=1 if '--gpu1' in sys.argv else 0
os.environ.update(CUDA_VISIBLE_DEVICES=str(physical),CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_CACHE_DISABLE='1')
nv.nvmlInit()
from gpu_guard import guard
def check():
    guard(physical)
def attach(bank):
    import torch
    assert bank[:5]==b'READY'
    v=torch.frombuffer(bank,dtype=torch.float32,count=V,offset=4096).reshape(shape.VSHAPE).clone()
    a=torch.frombuffer(bank,dtype=torch.float32,count=A,offset=4096+4*V).reshape(shape.ASHAPE).clone()
    return v,a
def install(vae,torch):
    old=vae._Conv.forward
    def call(self,x):
        if ((x.device.type!='cuda' or x.nbytes<192*2**20)) or x.size(2)<5:return old(self,x)
        p=self.conv
        k=p.kernel_size[0]
        assert x.shape[0]==1 and p.stride==(1,1,1) and p.dilation==(1,1,1) and p.padding[0]==0 and k in (1,3)
        T=x.size(2)
        out=x.new_empty((1,p.out_channels,T,*x.shape[-2:]))
        for lo in range(0,T,4):
            hi=min(T,lo+4)
            if k==1:z=x[:,:,lo:hi].contiguous()
            else:
                fields=[x[:,:,max(0,lo-1):min(T,hi+1)]]
                if lo==0:fields.insert(0,x[:,:,:1])
                if hi==T:fields.append(x[:,:,-1:])
                z=torch.cat(fields,dim=2) if len(fields)>1 else fields[0].contiguous()
            out[:,:,lo:hi].copy_(p(z))
            del z
        return out
    vae._Conv.forward=call
    return old
def main(tag,name):
    assert tag.isalnum() and name.replace('_','').isalnum()
    t=time.perf_counter()
    out=Path(__import__('os').environ['MAGI_AV_TEMP'])/name
    guard(physical,initial=True)
    with mmap.mmap(-1,SIZE,tagname=tag+'final') as bank:
        import torch,render
        from upstream import turbo_vaed
        v,a=attach(bank)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.83,0)
    r=json.loads((out/f"{mode}.json").read_text('utf8'))
    assert r['checked'] and r['layers']==240 and all(r[k]['hash']==sha(x.numpy().tobytes()) for x,k in [(v,'video'),(a,'audio')])
    install(turbo_vaed,torch)
    name=f"{mode}.mp4"
    side='media.json'
    assert not (out/name).exists()
    with torch.inference_mode():
        print('Decoding final latents on physical GPU',physical,'full VAE windows',flush=True)
        m=render.export_clip(v,a,out/name,check,video_vae=Path(os.environ['MAGI_AV_VIDEO_VAE']),
                             audio_vae=Path(os.environ['MAGI_AV_AUDIO_VAE']),
                             audio_stats=Path(os.environ['MAGI_AV_MODEL'])/'audio_latent_stats.safetensors')
    m={k:m[k] for k in ('frames','native_fps','audio_count','mp4_bytes','mp4')}
    m['physical']=physical
    (out/side).write_text(json.dumps(m,allow_nan=False),encoding='utf8')
if __name__=='__main__':main(*sys.argv[1:3])
