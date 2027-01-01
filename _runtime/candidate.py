"""Offline local checkpoint API. The caller supplies CPU prompt features. CUDA is initialized once."""
from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parent
class Runtime:
    def __init__(self,root,devices=(1,),ram_gib=48,vram_gib=4,*,seed=7891):
        if type(seed) is not int or not 0<=seed<2**53:raise ValueError('Invalid seed')
        self.seed=seed
        self.path=Path(root).absolute()
        if not (self.path/'model.safetensors.index.json').is_file():
            raise FileNotFoundError('Complete local MAGI-2 INT4 checkpoint required; no network loading.')
        self.devices=tuple(devices)
        if self.devices not in ((1,),(0,),(1,0),(0,1)):raise ValueError('Select one V100 or the pair')
        if not (0<=ram_gib<=96 and 0<=vram_gib<=8):raise ValueError('Invalid cache limits')
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
            raise RuntimeError('Create one Runtime in a dedicated process before CUDA initialization')
        os.environ.update(CUDA_VISIBLE_DEVICES=','.join(map(str,self.devices)),CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_CACHE_DISABLE='1')
        sys.path.insert(0,str(HERE))
        import executor as e
        self.e=e
        self.cfg=e.load_config(str(e.cfgfile))
        self.src=e.Source(self.cfg.arch_config,range(40),self.path)
        e.init(self.devices,self.seed);e.load_flash()
        self.ops=e.Ops()
        self.host=int(ram_gib*2**30//e.PAGE)
        self.dev=int(vram_gib*2**30//e.PAGE)
    def infer(self,features,width,height,seconds,fps=12.5,*,first=None,refs=None,interrupt=lambda:None,steps=16):
        e=self.e
        if type(steps) is not int or steps<1:raise ValueError('steps must be a positive integer')
        if features.ndim!=2 or features.shape[1]!=5120 or not len(features):
            raise ValueError('Provide CPU prompt features of shape [T,5120]')
        if features.device.type!='cpu' or not e.torch.isfinite(features).all():raise ValueError('CPU features must be finite')
        if isinstance(refs,e.sm.ReferenceLatents) and refs.audios and not refs.audio_normalized:
            raise ValueError('This latent-only executor requires already normalized audio references.')
        e.guard(self.devices)
        with e.torch.inference_mode():
            return e.run_sample(self.ops,self.cfg,self.src,range(40),features,steps,(width,height,seconds,fps),
                                host=self.host,vram=self.dev,first=first,refs=refs,interrupt=interrupt,seed=self.seed)
    def release(self):
        self.e.arena.release()
def infer(root,features,width,height,seconds,fps=12.5,*,devices=(1,),ram_gib=48,vram_gib=4,interrupt=lambda:None):
    engine=Runtime(root,devices,ram_gib,vram_gib)
    try:return engine.infer(features,width,height,seconds,fps,interrupt=interrupt)
    finally:engine.release()
