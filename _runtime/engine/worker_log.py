"""Defer ordinary Python worker console output until after the measured region.
Process I/O accounting remains strict. Live progress uses the parent process.
"""
from contextlib import contextmanager,redirect_stdout,redirect_stderr
from io import RawIOBase, TextIOWrapper
from threading import Lock
import psutil,sys

class Limit(RawIOBase):
    def __init__(self,limit):
        self.data=bytearray()
        self.limit=limit
        self.dropped=0
        self.lock=Lock()
    def writable(self):
        return True
    def write(self,data):
        with self.lock:
            n=min(self.limit-len(self.data),len(data))
            self.data.extend(data[:n])
            self.dropped+=len(data)-n
            return len(data)

@contextmanager
def sampled(trace):
    # No tempfile or spool rollover. Handle both Python print and .buffer.write.
    saved=trace.observer
    out,err=Limit(65536),Limit(65536)
    writer=lambda sink:TextIOWrapper(sink,encoding='utf8',errors='backslashreplace',write_through=True)
    stdout,stderr=writer(out),writer(err)
    proc=psutil.Process()
    log=trace.other['worker_console']=dict(checks=[])
    base=proc.io_counters()
    def check(step):
        now=proc.io_counters()
        count=now.write_count-base.write_count
        size=now.write_bytes-base.write_bytes
        log['checks'].append([step,count,size])
        if count or size:
            raise RuntimeError('Worker I/O guard',step,count,size)
    def observed(i,*args,**kwargs):
        result=saved(i,*args,**kwargs)
        check(i+1)
        return result
    trace.observer=observed
    try:
        with redirect_stdout(stdout),redirect_stderr(stderr):
            yield
            check('end')
    finally:
        trace.observer=saved
        for name,stream,sink in [('stdout',sys.stdout,out),('stderr',sys.stderr,err)]:
            log[name]=dict(kept=len(sink.data),dropped=sink.dropped)
            if sink.data:
                stream.write(sink.data.decode('utf8','replace').replace('\r\n','\n'))
                if sink.dropped:stream.write('\n[additional worker log bytes omitted: %d]\n'%sink.dropped)
                stream.flush()
