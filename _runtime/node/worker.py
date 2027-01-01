"""A fresh Python process reads one validated request from the parent. No server or queue."""
import hashlib
import json
import os
from pathlib import Path
import re

import sys

import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from contract import ENGINE,ROOT,RUNS,Request,check_install,LORA,completed,require


def paths():
    sys.path[:0]=[str(d) for d in (ENGINE,ROOT/"attention",ROOT,ROOT/"paging_ops",ROOT/"encoder")]

def dual_plan(req):
    from prompt_length import rows
    from geometry import dimensions
    plan=dict(scale_views=True,io_mode="wide",experiment="control",shape=req.shape,steps=6,
              seeds=[req.seed],queue="split",ram=54,vram=0,mapped_pages=576,strength=1.,
              sampler="euler",video_shift=7,audio_shift=3,lora_sha256=LORA,retire_views=True,
              dispatch="pulse",observe=False,treatment="dense",fused=[],execute_steps=6,compare=None,
              profile="bridge",text_count=rows(req.prompt),executor="E",devices=[0,1],layout="E",
              variants="R"*6,recipe="full",cut=10000,budget_bp=10000,fusion="enabled",
              probe_lower=False,prompt_sha256=req.sha)
    if not req.dense:
        plan.update(experiment="both",treatment="fine",fused=["expert","ffn","qkv","route"],executor="N",
                    study="N"*6,variants="H"*6,qgroup=["f190"]*6,qcarry=False,recipe="floor",
                    budget_bp=req.attention*100,cut=req.attention*100,gqa_variant=4,kv_policy=28)
    plan["geometry"]=vars(dimensions(plan))
    req.match(plan)
    return plan

def run_dual(req,name,argv,plan):
    import controller
    from encode_api import Encoder
    require(Path(controller.__file__).resolve()==ENGINE/"controller.py","Unknown controller")
    require(controller.py==[sys.executable,"-B","-s","-X","utf8","-u"],"Controller changed")
    encoder=Encoder(limit_mib=0)
    row=dict(args=argv)
    def encode():
        raw,hit=encoder.raw(req.prompt)
        head,buf=raw.split(b"\n",1)
        meta=json.loads(head)
        require(meta["tokens"]==plan["text_count"] and meta["prompt"]==req.prompt and
                meta["sha256"]==hashlib.sha256(buf).hexdigest(),"Text feature mismatch")
        row.update(hit=hit,feature_bytes=len(buf),text_sha=meta["sha256"],prompt_sha=req.sha)
        return raw,meta
    start=time.perf_counter()
    try:
        controller.run(encode,plan,["dual"],name,"balanced")
    finally:
        encoder.clear()
    row.update(request_s=time.perf_counter()-start,cache_bytes=0,entry_count=0)
    if plan["execute_steps"]==6:
        (RUNS/name/"session.json").write_text(json.dumps(row,ensure_ascii=False,indent=2),"utf8")
    return row

def main():
    require(__debug__ and len(sys.argv)==2,"Invalid worker call")
    name=sys.argv[1]
    require(re.fullmatch(r"node_[a-f0-9]{32}",name),"Invalid request identifier")
    req=Request(**json.loads(sys.stdin.buffer.read().decode("utf8")))
    paths()
    check_install(req.components)
    from gpu_guard import bind_parent
    bind_parent()
    require(not (RUNS/name).exists(),"Run already exists")
    if req.mode=="dual":
        import pynvml as nv
        nv.nvmlInit()
        require(nv.nvmlDeviceGetCount()>=2,"双卡模式需要两张可用的 V100，请选择单卡模式。")
        import controller
        controller.admission("dual")
    argv=["--name",name,"--mode",req.mode]+(["--dense"] if req.dense else [])
    if req.mode=="single":
        from single import run
        run(req,name,argv)
    else:
        run_dual(req,name,argv,dual_plan(req))
    (RUNS/name/"components.json").write_text(json.dumps(req.components,indent=2),"utf8")
    _,report=completed(name,req)
    print("MAGI2_FINISHED",report["run"],report["sha256"],flush=True)

if __name__=="__main__":
    main()
