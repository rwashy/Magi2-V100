"""Process-local, bounded text cache. Uses only the offline MAGI-2 environment."""
from pathlib import Path
import hashlib,sys,subprocess,json,threading,os
from collections import OrderedDict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def signature():
    tok=Path(os.environ['MAGI_AV_TOKENIZER'])
    files=[Path(os.environ['MAGI_AV_TEXT_ENCODER']),*sorted(tok.glob('*')),
           HERE/'fastfeed.py',HERE/'bfpack.dll',ROOT/'av/condition.py',
           ROOT/'av/upstream/text.py',ROOT/'av/upstream/qwen_gguf.py']
    result=[]
    for p in files:
        st=p.stat()
        result.append((str(p),st.st_ino,st.st_size,st.st_mtime_ns))
    return tuple(result)

class Encoder:
    def __init__(self,limit_mib=16):
        if not 0<=limit_mib<=256:raise ValueError('limit_mib')
        self.limit=int(limit_mib*2**20)
        self.cache=OrderedDict()
        self.version=None
        self.lock=threading.Lock()

    def clear(self):
        with self.lock:
            self.cache.clear()
            self.version=None

    def raw(self,prompt):
        if not isinstance(prompt,str):raise TypeError('Text only')
        with self.lock:
            version=signature()
            if self.version!=version:
                self.cache.clear()
                self.version=version
            if prompt in self.cache:
                self.cache.move_to_end(prompt)
                return self.cache[prompt],True
            cmd=[sys.executable,'-B','-s','-X','utf8','-u',str(HERE/'fastfeed.py'),'--prompt-stdin']
            data=subprocess.run(cmd,input=prompt.encode('utf8'),stdout=subprocess.PIPE,cwd=ROOT,check=True).stdout
            head,buf=data.split(b'\n',1)
            meta=json.loads(head)
            if meta['prompt']!=prompt or meta['tokens']<=0 or len(buf)!=meta['tokens']*5120*4:
                raise ValueError('Unexpected Qwen output')
            if hashlib.sha256(buf).hexdigest()!=meta['sha256'] or signature()!=version:
                raise ValueError('Input changed or feature digest mismatch')
            if len(data)<=self.limit:
                self.cache[prompt]=data
                while sum(map(len,self.cache.values()))>self.limit:self.cache.popitem(last=False)
            return data,False

    def encode(self,prompt):
        data,hit=self.raw(prompt)
        import torch
        header,buf=data.split(b'\n',1)
        tensor=torch.frombuffer(bytearray(buf),dtype=torch.float32).view(-1,5120)
        meta=json.loads(header)
        return tensor,dict(meta,cache_hit=hit)
