"""No network or intermediate tensors on disk. Stream the actual GGUF through layer 61."""
import os,sys,time,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def encode(prompt,interrupt,device='cpu'):
    sys.path[:0]=[str(here/'deps'),str(here)]
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
    from upstream import text
    import torch
    t=time.perf_counter()
    def progress(i,n):pass
    with torch.inference_mode():
        features=text.encode_text(Path(os.environ['MAGI_AV_TEXT_ENCODER']),prompt,torch.device(device),interrupt,
                                  tokenizer_path=Path(os.environ['MAGI_AV_TOKENIZER']),progress=progress).float().contiguous()
    assert torch.isfinite(features).all() and features.shape[1]==5120 and features.abs().max()>0
    info=dict(prompt=prompt,device=device,tokens=len(features),sec=time.perf_counter()-t,rms=features.square().mean().sqrt().item(),
              sha256=hashlib.sha256(features.numpy().tobytes()).hexdigest())

    return features,info
