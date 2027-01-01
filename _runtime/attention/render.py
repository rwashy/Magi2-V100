"""TurboVAED on the primary GPU, EAR on CPU. Mux and verify in RAM before exporting MP4."""
from fractions import Fraction
import io,hashlib,time
from geometry import WIDTH,HEIGHT,SECONDS,FPS,ASHAPE,VSHAPE
import av,numpy as np
sha=lambda x:hashlib.sha256(x).hexdigest()
def mux(rgb,wave,seconds):
    rate=Fraction(FPS)
    raw_frames=round(seconds*rate)
    assert rgb.shape==(raw_frames,HEIGHT,WIDTH,3)
    n,h,w,c=rgb.shape
    count=round(seconds*44100)
    assert wave.shape[0]==2 and wave.shape[1]>=count
    wave=wave[:,:count].astype(np.float32).copy()
    gain=min(1.,.25/max(1.e-8,float(np.abs(wave).max())))
    wave*=gain
    fade=np.linspace(0,1,441,dtype=np.float32)
    wave[:,:441]*=fade;wave[:,-441:]*=fade[::-1]
    buf=io.BytesIO()
    with av.open(buf,'w',format='mp4') as f:
        vs=f.add_stream('libx264',rate=rate)
        vs.width=w;vs.height=h;vs.pix_fmt='yuv420p'
        vs.codec_context.time_base=1/rate
        vs.time_base=1/rate
        vs.options={'crf':'16','preset':'fast','threads':'4','bf':'0'}
        def submit(packet):
            assert packet.time_base==1/rate and packet.dts==packet.pts
            packet.duration=1
            f.mux(packet)
        au=f.add_stream('aac',rate=44100);au.layout='stereo';au.bit_rate=160000
        for i,im in enumerate(rgb):
            x=av.VideoFrame.from_ndarray(im,format='rgb24')
            x.pts=i;x.time_base=1/rate
            for p in vs.encode(x):submit(p)
        for p in vs.encode():submit(p)
        for j in range(0,count,1024):
            x=av.AudioFrame.from_ndarray(np.ascontiguousarray(wave[:,j:j+1024]),format='fltp',layout='stereo')
            x.sample_rate=44100;x.pts=j;x.time_base=Fraction(1,44100)
            for p in au.encode(x):f.mux(p)
        for p in au.encode():f.mux(p)
    raw=buf.getvalue()
    with av.open(io.BytesIO(raw)) as f:
        st=f.streams.video[0]
        assert (st.width,st.height)==(w,h) and abs(float(st.time_base*st.duration)-seconds)<.0001
        assert abs(f.duration-seconds*1000000)<2000
        frames=list(f.decode(video=0))
        assert len(frames)==n and all(abs(z.time-i/float(rate))<.0001 for i,z in enumerate(frames))
        rgbs=[z.to_ndarray(format='rgb24') for z in frames]
        assert len({sha(z.tobytes()) for z in rgbs})>1
        changes=[float(np.abs(a.astype(np.int16)-b).mean()) for a,b in zip(rgbs,rgbs[1:])]
    with av.open(io.BytesIO(raw)) as f:
        stream=f.streams.audio[0]
        assert stream.rate==44100 and stream.channels==2 and abs(float(stream.time_base*stream.duration)-seconds)<.002
        samples=np.concatenate([a.to_ndarray() for a in f.decode(audio=0)],axis=1)
        assert count-1024<=samples.shape[1]<=count+1024 and np.isfinite(samples).all() and samples.std()>0
    return raw,dict(mp4=sha(raw),mp4_bytes=len(raw),frames=n,frame_mae=changes,video_s=float(seconds),
                    model_frames=raw_frames,model_s=raw_frames/FPS,native_fps=FPS,last_display_ms=1000/FPS,
                    audio_count=count,audio_gain=gain,audio_rms=float(np.mean(samples**2)**.5))
def export_clip(v,a,file,check,*,video_vae,audio_vae,audio_stats,cpu=False):
    seconds=SECONDS
    assert tuple(a.shape)==ASHAPE and tuple(v.shape)==VSHAPE
    import torch
    from upstream import ear_vae,turbo_vaed
    t=time.perf_counter()
    device=torch.device('cpu' if cpu else 'cuda:0')
    def video(device,dt):
        dec=turbo_vaed.load_decoder(video_vae,device,dt)
        frames=[]
        for p in dec.windows(v[None].to(device,dt)):
            check()
            frames.append(p.float().cpu())
        return torch.cat(frames,dim=1)
    backend='cuda_fp16'
    if cpu:raise ValueError('Unbounded 720p CPU fallback disabled')
    x=video(device,torch.float16)
    if not torch.isfinite(x).all():raise FloatingPointError('VAE')
    assert list(x.shape)==[3,4*(v.shape[1]-1)+1,v.shape[-2]*16,v.shape[-1]*16] and torch.isfinite(x).all() and x.std()>0
    check()
    tv=time.perf_counter()-t
    y=ear_vae.decode(audio_vae,audio_stats,a,torch.device('cpu'))
    assert y.shape==(1,2,a.shape[0]*1024) and torch.isfinite(y).all() and y.std()>0
    ta=time.perf_counter()-t-tv
    rgb=((x.permute(1,2,3,0)+1)*127.5).round().clamp(0,255).byte().contiguous().numpy()
    frames=round(seconds*FPS)
    if frames==len(rgb)+1:rgb=np.concatenate([rgb,rgb[-1:]])
    raw,result=mux(rgb[:frames],y[0].numpy(),seconds)
    result.update(video_decode_s=tv,audio_decode_s=ta,decoder=backend,rgb_hash=sha(rgb.tobytes()),
                  decoded_audio_hash=sha(y.numpy().tobytes()),decoded_video_hash=sha(x.numpy().tobytes()))
    file.write_bytes(raw)
    assert sha(file.read_bytes())==result['mp4']
    return result
