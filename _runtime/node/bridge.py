"""One ComfyUI execution owns one short-lived Windows process tree, never a queue."""
from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from uuid import uuid4

from .contract import ROOT,require,completed,resolve_weights,weight_environment,RUNS

WORKER=Path(__file__).resolve().with_name("worker.py")

def _job():
    import win32job
    job=win32job.CreateJobObject(None,"MAGI2_"+uuid4().hex)
    level=win32job.JobObjectExtendedLimitInformation
    opts=win32job.QueryInformationJobObject(job,level)
    opts["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job,level,opts)
    return job

def _spawn(cmd,payload,progress,check,env):
    import win32api,win32job,win32con
    # Child blocks on stdin until it is assigned. No inference can start before assignment.
    job=_job()
    recent=deque(maxlen=12)
    lines=deque(maxlen=64)
    key=None
    process=None
    reader=None
    attached=False
    def read():
        with process.stdout:
            for raw in process.stdout:
                lines.append(raw.decode("utf8",errors="replace").rstrip())
    def drain():
        nonlocal key
        while lines:
            line=lines.popleft()
            if line.startswith("MAGI2_FINISHED "):
                key=line
            if line.startswith(("single ","dual ")):
                match=re.search(r"\blayers (\d+)",line)
                if match:
                    n=min(240,int(match[1]))
                    progress(n)
            if line.startswith("Decoding final"):progress(241)
            if line and not line.startswith(("single ","dual ")):
                recent.append(line[-400:])
    try:
        check()
        process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 cwd=ROOT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        access=win32con.PROCESS_SET_QUOTA|win32con.PROCESS_TERMINATE
        handle=win32api.OpenProcess(access,False,process.pid)
        try:
            win32job.AssignProcessToJobObject(job,handle)
            attached=True
        finally:
            handle.Close()
        reader=threading.Thread(target=read,daemon=True)
        reader.start()
        with process.stdin:
            process.stdin.write(payload)
        while process.poll() is None:
            check()
            drain()
            try:process.wait(timeout=.25)
            except subprocess.TimeoutExpired:pass
        reader.join(5)
        drain()
        if process.returncode or key is None:
            reason='生成失败，请检查权重、依赖和可用资源。'
            diagnostics=' '.join(recent).lower()
            for terms,message in (
                (('out of memory','memoryerror','commit reserve','host reserve'),'可用内存或显存不足，请释放资源或缩小生成尺寸。'),
                (('bfpack requires',),'文本编码需要支持 AVX2 和 F16C 的 CPU。'),
                (('busy','occupied','yield to other task','compute task'),'所需 GPU 正忙，请等待当前任务结束。'),
                (('modulenotfounderror','importerror','dll load failed','qwen3_5config'),'请按 README 核对 Python、PyTorch 及独立文本依赖 text-requirements.txt。'),
                (('filenotfounderror','checkpoint','empty dependency'),'模型文件不完整，请检查模型目录和分片。'),
                (('package file changed',),'节点文件与清单不符，请完整安装同一版本。'),
                (('双卡模式需要',),'未检测到两张可用 V100，请选择单卡。'),
                (('outside the executor','total rows','sequence length'),'序列长度超出限制，请调整尺寸或时长。'),
                (('vae decode failed',),'解码失败，请检查解码器权重与空闲显存。')):
                if any(t in diagnostics for t in terms):
                    reason=message
                    break
            raise RuntimeError("MAGI-2 · "+reason) from None
        return key
    finally:
        job.Close()
        if process:
            if not attached and process.poll() is None:
                process.terminate()
            process.stdin.close()
            process.wait(timeout=15)
            if reader:reader.join(5)
            else:process.stdout.close()

def call(req,progress=lambda i:None,check=lambda:None):
    name="node_"+uuid4().hex
    args=[sys.executable,"-B","-s","-X","utf8","-u",str(WORKER),name]
    RUNS.mkdir(parents=True,exist_ok=True)
    env={**os.environ,**weight_environment(resolve_weights()),"MAGI_AV_TEMP":str(RUNS),"HF_HUB_OFFLINE":"1",
         "TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false"}
    for key in ("PYTHONPATH","PYTHONHOME","MAGI_AV_MODELS"):
        env.pop(key,None)
    try:
        return _generate(args,req,progress,check,env,name)
    finally:
        # Remove only this request's own transfer receipts. VideoFromFile still needs the MP4.
        folder=RUNS/name
        if folder.is_dir() and not folder.is_symlink() and not folder.is_junction():
            for leaf in ("media.json","session.json","components.json",req.mode+".json"):
                try:(folder/leaf).unlink(missing_ok=True)
                except OSError:pass
            try:folder.rmdir()
            except OSError:pass

def _generate(args,req,progress,check,env,name):
    key=_spawn(args,json.dumps(asdict(req),ensure_ascii=False).encode("utf8"),progress,check,env)
    tag,run,sha=key.split()
    require(tag=="MAGI2_FINISHED" and run==name,"Unexpected job identity")
    path,report=completed(name,req)
    require(report["components"]==req.components,"Worker model selection mismatch")
    require(report["sha256"]==sha,"Final video changed")
    return path,report
