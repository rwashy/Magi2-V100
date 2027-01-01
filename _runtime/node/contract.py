"""CPU-only bridge to the unchanged v3 runner. Never import its process globals into Comfy."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re

PACKAGE=Path(__file__).resolve().parents[2]
ROOT=PACKAGE/"_runtime"
ENGINE=ROOT/"engine"
if __package__:
    import folder_paths
    folder_paths.add_model_folder_path("magi2_v100",str(Path(folder_paths.models_dir)/"magi2"))
    RUNS=Path(folder_paths.get_temp_directory()).resolve()/"magi2_v100"
else:
    RUNS=Path(os.environ["MAGI_AV_TEMP"]).resolve()


LORA = "585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091"
QUALITY = {"快速 · 15%":15, "均衡 · 30%":30, "精细 · 60%":60, "关闭稀疏 · 全注意力＋原生 Top-8":100}
LEVELS = tuple(QUALITY.values())
DEFAULT_SEED = 7891  # Compatible with API workflows saved before seed was exposed.
MAX_SEED = (1 << 53) - 1  # Exact integer range of the browser's number widget.
# Stable workflow IDs. Resolve physical paths from the host, never from a workflow.
COMPONENTS = {
    "model":"MAGI-2-INT4-ConvRot",
    "text_encoder":"Qwen3.5-27B-Q4_K_M.gguf",
    "lora":"loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors",
    "video_vae":"turbo_vae/model.safetensors",
    "audio_vae":"ear_vae.pyt",
}

def require(test, message):
    if not test:
        raise ValueError(message)

def load(path):
    return json.loads(path.read_text("utf-8-sig"))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_inside(folder, part):
    p = (folder / part).resolve(strict=True)
    require(p.is_relative_to(folder.resolve()) and p.is_file(), "Unexpected file path")
    return p

def check_components(selected):
    require(isinstance(selected,dict) and selected.keys()==COMPONENTS.keys(),"Incomplete MAGI-2 model selection")
    for key,expected in COMPONENTS.items():
        require(type(selected[key]) is str and selected[key]==expected,
                f"Unsupported {key}. The installed MAGI-2 backend requires {expected}")

def check_install(selected=None):
    """Inventory and verify pinned code, not a full weight read or a CUDA readiness claim."""
    selected=COMPONENTS if selected is None else selected
    check_components(selected)
    receipt=PACKAGE/"manifest.json"
    entries=load(receipt)
    for name,value in entries.items():
        data=read_inside(PACKAGE,name).read_bytes()
        # Only source and documentation use canonical LF. Native modules are byte-exact.
        if Path(name).suffix.lower() not in (".dll",".pyd"):
            data=data.replace(b"\r\n",b"\n")
        require(digest(data)==value,"Package file changed: "+name)
    weights=resolve_weights()
    if not __package__:
        os.environ.update(weight_environment(weights))
    files=_shards(weights["model"])
    return dict(shard_count=len(files),shard_bytes=sum(p.stat().st_size for p in files),
                weight_validation="presence and size only",verified_runner_files=len(entries),
                runner_pin=digest(receipt.read_bytes()))


# Each component is a single file or an indivisible directory. Standard
# ComfyUI roots have priority, in the order registered by folder_paths.
_LOCATIONS = {
    "model": ("diffusion_models", COMPONENTS["model"], COMPONENTS["model"]),
    "text_encoder": ("text_encoders", COMPONENTS["text_encoder"], COMPONENTS["text_encoder"]),
    "tokenizer": ("text_encoders", "qwen35-tokenizer", "qwen35-tokenizer"),
    "lora": ("loras", Path(COMPONENTS["lora"]).name, COMPONENTS["lora"]),
    "video_vae": ("vae", "turbo_vae", "turbo_vae"),
    "audio_vae": ("vae", COMPONENTS["audio_vae"], COMPONENTS["audio_vae"]),
}
_FILES = {
    "tokenizer": ("config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja"),
    "video_vae": ("config.json","model.safetensors"),
    "model": ("model.safetensors.index.json","audio_latent_stats.safetensors"),
}

def _shards(folder):
    index=load(read_inside(folder, "model.safetensors.index.json"))
    names=set(index["weight_map"].values())
    require(names=={f"model-{i:05d}-of-00041.safetensors" for i in range(1,42)},
            "Expected the 41 ConvRot shards in one directory")
    return [read_inside(folder, name) for name in sorted(names)]

def _validate(key,path):
    require(path.is_absolute() and path.name==_LOCATIONS[key][1], "Unexpected component path")
    if key in _FILES:
        require(path.is_dir(), "Missing component directory")
        files=[read_inside(path,part) for part in _FILES[key]]
    else:
        require(path.is_file(), "Missing component file")
        files=[path]
    if key=="model":
        files.extend(_shards(path))
    require(all(p.stat().st_size>0 for p in files), "Empty component file")
    return path

def weight_environment(weights):
    # Private per-process values only. Workflows keep stable component IDs.
    return {"MAGI_AV_"+key.upper(): str(weights[key]) for key in _LOCATIONS}

def resolve_weights():
    if not __package__:
        # Child processes may not import ComfyUI. The parent resolved the
        # six paths before launch. Support standalone legacy requests too.
        if any("MAGI_AV_"+key.upper() in os.environ for key in _LOCATIONS):
            return {k:_validate(k,Path(os.environ["MAGI_AV_"+k.upper()])) for k in _LOCATIONS}
        root=Path(os.environ["MAGI_AV_MODELS"]).resolve()
        return {k:_validate(k,root/old) for k,(_,_,old) in _LOCATIONS.items()}

    legacy=folder_paths.get_folder_paths("magi2_v100")
    paths={}
    missing=[]
    for key,(category,leaf,old) in _LOCATIONS.items():
        candidates=[Path(root)/leaf for root in folder_paths.get_folder_paths(category)]
        candidates.extend(Path(root)/old for root in legacy)
        detail=""
        for path in candidates:
            try:
                paths[key]=_validate(key,path.absolute())
                break
            except FileNotFoundError as exc:
                if not detail and path.is_dir() and exc.filename:
                    filename=Path(exc.filename).name
                    if filename in _FILES.get(key,()) or re.fullmatch(r"model-\d{5}-of-00041\.safetensors",filename):
                        detail="/"+filename
                continue
            except (OSError,ValueError,TypeError,KeyError,RuntimeError):
                continue
        else:
            missing.append(category+"/"+leaf+detail)
    require(not missing, "缺少或不完整的 MAGI-2 组件，请检查 " + "、".join(missing))
    return paths

@dataclass(frozen=True)
class Request:
    prompt: str
    width: int
    height: int
    seconds: float
    fps: float
    attention: int
    model: str = COMPONENTS["model"]
    text_encoder: str = COMPONENTS["text_encoder"]
    lora: str = COMPONENTS["lora"]
    video_vae: str = COMPONENTS["video_vae"]
    audio_vae: str = COMPONENTS["audio_vae"]
    mode: str = "dual"
    seed: int = DEFAULT_SEED

    @property
    def components(self):
        return {key:getattr(self,key) for key in COMPONENTS}

    def __post_init__(self):
        require(type(self.seed) is int and 0<=self.seed<=MAX_SEED,"Invalid seed")
        require(self.mode in ("single","dual"),"Expected single or dual mode")
        check_components(self.components)
        require(type(self.prompt) is str and self.prompt.strip() and "\x00" not in self.prompt, "Empty or invalid text")
        # Mirror Path.read_text('utf-8-sig') in the actual preview entry point.
        text = self.prompt.removeprefix("\ufeff").replace("\r\n","\n").replace("\r","\n")
        require(text.strip(), "Empty text")
        object.__setattr__(self, "prompt", text)
        require(all(type(x) is int and x>=32 and not x%16 for x in (self.width,self.height)), "Dimensions must be multiples of 16")
        require(type(self.attention) is int and self.attention in LEVELS, "Select one quality preset")
        require(self.fps in (12.5,25) and type(self.seconds) in (float,int) and self.seconds>0, "Unsupported duration or fps")
        n = Fraction(str(self.seconds)) * Fraction(str(self.fps))
        require(n.denominator==1, "Duration must give a whole frame count")
        # Only a lower bound. The real geometry calculation also counts tokenized text.
        lt = 1 + max(0, (int(n)-1-int(self.fps==25)+3)//4)
        video = lt*(self.width//16)*(self.height//16)
        require(4096<=video<262143 and video*5.17*2048 < 2**31, "Outside the executor range")

    @property
    def sha(self):
        return digest(self.prompt.encode("utf8"))

    @property
    def shape(self):
        return [self.width,self.height,float(self.seconds),float(self.fps)]

    @property
    def dense(self):
        return self.attention==100

    def match(self, plan):
        expected = dict(shape=self.shape, prompt_sha256=self.sha, seeds=[self.seed], lora_sha256=LORA,
                        devices=[0,1], steps=6, execute_steps=6, sampler="euler", strength=1,
                        video_shift=7, audio_shift=3,layout="E",profile="bridge",
                        budget_bp=100*self.attention,cut=100*self.attention)
        if self.dense:
            expected.update(treatment="dense",recipe="full",experiment="control",executor="E",
                            variants="R"*6, fused=[], qgroup=None, study=None, gqa_variant=None,kv_policy=None)
        else:
            expected.update(treatment="fine",recipe="floor",experiment="both",executor="N",
                            variants="H"*6,gqa_variant=4,kv_policy=28,qgroup=["f190"]*6,
                            fused=["expert","ffn","qkv","route"])
        if self.mode=="single":
            require(plan.get("devices") in ([0],[1]),"Expected one physical V100")
            expected.update(profile="single",layout="single",executor="single",devices=plan["devices"],
                            fused=[] if self.dense else ["route"],kv_policy=None,gqa_variant=None)
        mismatch = [k for k,v in expected.items() if plan.get(k)!=v]
        require(not mismatch and not plan.get("series"),"Mismatched request: "+", ".join(mismatch))

def completed(name, request):
    """Only a completed, matching six-step run can become an output video."""
    require(isinstance(name,str) and re.fullmatch("[A-Za-z0-9_]+",name), "Expected a run ID")
    folder=(RUNS/name).resolve(strict=True)
    require(folder.parent==RUNS.resolve(),"Unexpected run directory")
    session=load(read_inside(folder,"session.json"))
    options=session["args"]
    require(options.count("--name")==1 and options[options.index("--name")+1]==name,"Unexpected session identity")
    mode="single" if "--mode" in options and options[options.index("--mode")+1]=="single" else "dual"
    r=load(read_inside(folder,mode+".json"))
    p=r["plan"]
    require(request.mode==mode,"Runtime mode mismatch")
    request.match(p)
    if name.startswith("node_") and re.fullmatch("node_[a-f0-9]{32}",name):
        require(load(read_inside(folder,"components.json"))==request.components,"Model selection mismatch")
    require(r["checked"] and r["interval"]==[0,6] and r["layers"]==240 and r["seed"]==request.seed,
            "Expected a complete v3 generation")
    require(r["steps_done"]==6, "Sampler did not finish cleanly")
    require(p["prompt_sha256"]==request.sha,"Prompt mismatch")
    require(session["prompt_sha"]==request.sha and session["text_sha"]==r["text"]["sha256"],"Text mismatch")
    require(("--dense" in options)==request.dense,"Unexpected attention preset")
    media=load(read_inside(folder,"media.json"))
    video=read_inside(folder,mode+".mp4")
    require(mode!="single" or media["physical"]==p["devices"][0],"Decoder switched GPU")
    require(media["frames"]==round(request.fps*request.seconds) and media["native_fps"]==request.fps
            and media["audio_count"]==round(request.seconds*44100) and media["mp4_bytes"]==video.stat().st_size
            and media["mp4"]==digest(video.read_bytes()), "Invalid media receipt")
    return video,dict(run=name,mode=mode,shape=request.shape,attention_percent=request.attention,frames=media["frames"],
                      seed=request.seed,sha256=media["mp4"],prompt_sha256=request.sha,components=request.components,
                      attention="full" if request.dense else "sparse", routing="native_top8" if request.dense else "H",
                      sample_s=r["seconds"],request_s=session["request_s"],text_cache_hit=session["hit"])
