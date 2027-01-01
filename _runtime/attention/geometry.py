"""Request geometry. One isolated interpreter per request, configured before engine imports."""
import math
from types import SimpleNamespace

def dimensions(plan):
    w,h,seconds,fps=plan["shape"]
    steps=plan["execute_steps"]
    text=plan["text_count"]
    if not (isinstance(text,int) and 1<=text and 1<=steps<=6):
        raise ValueError("Expected positive text rows and a valid v3 interval count")
    if not (isinstance(w,int) and isinstance(h,int) and min(w,h)>=32 and w%16==h%16==0):
        raise ValueError("MAGI-2 expects spatial dimensions divisible by 16")
    if not (math.isfinite(seconds) and seconds>0 and fps in (12.5,25)):
        raise ValueError("Expected positive seconds at 12.5 or 25 fps")
    # Same rounding as backend.sampler.lengths, rechecked in infer before reading weights.
    frames=seconds*fps
    if abs(frames-round(frames))<1e-6:frames=round(frames)
    extra=int(fps==25)
    t=max(1,math.ceil((frames-1-extra)/4)+1)
    audio=max(1,math.ceil((1+4*(t-1)+extra)/fps*44100/1024))
    frame=(h//16)*(w//16)
    video=t*frame
    n=video+audio+text
    # Reserve at least one QKV graph tile per device. Never wrap int32 CUDA offsets.
    if video<4096 or n>262143:
        raise ValueError(f"Dual long-sequence path needs >=4096 video rows and <=262143 total rows, got {video}/{n}")
    blocks=video//128
    # Partial video blocks get full attention together with the audio and text.
    sparse=128*blocks
    end=video//2048*2048
    cut=video//4096*2048
    tile=256*min(10,video//1024)
    ff=video//256*256
    tiles=math.ceil(ff/tile)
    def share(f):return max(1,min(tiles-1,round(f*ff/tile)))
    base=min(end-2048,math.ceil(share(5/9)*tile/2048)*2048)
    upper=min(end-2048,max(base,math.ceil(share(2/3)*tile/2048)*2048))
    return SimpleNamespace(WIDTH=w,HEIGHT=h,SECONDS=seconds,FPS=fps,STEPS=steps,TEXT=text,
        AUDIO=audio,VIDEO=video,N=n,TAIL=audio+text,ROWS=(n+127)//128,COLS=(n+63)//64,
        V=sparse,B=blocks,K=2*blocks,WORDS=32*((blocks+1023)//1024),FRAME_STRIDE=max(1,round(frame/128)),
        CUT=cut,BASE=base,UPPER=upper,END=end,MAX_SHIFT=min(4096,cut-128,end-cut-128),
        TILE=tile,FF=ff,FFTAIL=n-ff,FFCAP=share(2/3),FFINIT=share(22/45),FFMIN=share(.4),
        VSHAPE=(48,t,h//16,w//16),ASHAPE=(audio,64))

def configure(plan):
    g=dimensions(plan)
    if "N" in globals() and any(globals()[k]!=v for k,v in vars(g).items()):
        raise RuntimeError("Use a fresh inference child for each shape to avoid stale CUDA graphs")
    globals().update(vars(g))
    return g
