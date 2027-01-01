"""Start no new work on occupied devices. Keep the feature exchange off disk."""
import sys,time,json,mmap,struct,uuid,ctypes,subprocess,psutil,hashlib
from pathlib import Path
from gpu_guard import guard
here=Path(__file__).resolve().parent
py=[sys.executable,"-B","-s","-X","utf8","-u"]

def admission(mode):
    for physical in ((1,) if mode=="single" else (1,0)):
        guard(physical,initial=True)

def run(encode,plan,modes,sub,policy):
    assert __debug__ and modes==["dual"] and plan["execute_steps"]==6
    from math import prod
    out=Path(__import__("os").environ["MAGI_AV_TEMP"])/sub
    admission("dual")
    out.mkdir(parents=True,exist_ok=False)
    tag="MAGI2status"+uuid.uuid4().hex
    size=4096+4*sum(prod(plan["geometry"][k]) for k in ("VSHAPE","ASHAPE"))
    cmd=[*py,str(here/"infer.py"),"dual",tag,json.dumps(plan),sub,policy]
    with mmap.mmap(-1,size,tagname=tag+"final") as final, mmap.mmap(-1,128,tagname=tag) as progress:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,cwd=here.parent) as child:
            with child.stdin:
                raw,meta=encode()
                child.stdin.write(raw)
                del raw
            prior=0
            while child.poll() is None:
                done=struct.unpack_from("=I",progress)[0]
                if done>prior:
                    print("dual layers",min(done,240),flush=True)
                    prior=done
                time.sleep(.2)
            if child.returncode:raise RuntimeError("Dual-card inference failed")
        report=json.loads((out/"dual.json").read_text("utf8"))
        assert report["checked"] and report["text"]["sha256"]==meta["sha256"]
        assert report["layers"]==240 and report["interval"]==[0,6] and report["schedule"]==6
        assert final[:5]==b"READY"
        cmd=[*py,str(here/"bounded.py"),tag,sub,"--primary-output"]
        for extra in ([],["--gpu1"]):
            if subprocess.run(cmd+extra,cwd=here.parent).returncode==0:break
            time.sleep(3)
        else:raise RuntimeError("VAE decode failed")
        media=json.loads((out/"media.json").read_text("utf8"))
        assert media["mp4"]==hashlib.sha256((out/"dual.mp4").read_bytes()).hexdigest()
