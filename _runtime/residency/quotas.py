"""Pure CPU budget logic. Inputs are aggregate delays from a completed run, never expert IDs."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import csv,math
P=Path(__file__).resolve().parent
base=P.parent/'broker_ops'
PAGE=1591296
GiB=2**30
layers=tuple(range(2,38))
middle=set(range(13,35))
outer=set(layers)-middle
def prior():
    # Fresh execution. No measured latencies or expert histories are assumed.
    return dict.fromkeys(layers,0.)

def resident_pages(limit,available,lanes,virtual,reserved):
    # External allocations can reduce both physical and commit headroom.
    affordable=max(0,(available-26*GiB)//(lanes*PAGE))
    pages=min(limit-virtual,affordable)
    if pages<reserved+len(layers)*32:
        raise MemoryError("Not enough free RAM for concurrent read buffers")
    return pages

def allocate(total,weights):
    assert min(weights.values())>=0
    n=sum(weights.values())
    q={i:weights[i]*total/n for i in layers}
    a={i:math.floor(q[i]) for i in layers}
    for i in sorted(layers,key=lambda i:q[i]-a[i],reverse=True)[:total-sum(a.values())]:a[i]+=1
    assert sum(a.values())==total
    return a
def design(n,expanded):
    # The central layers get shorter file views, so favor their CPU storage.
    # Every prefetch slice and anonymous slot is disjoint from the mapped area.
    cpu=allocate(n,{i:8 if i in middle else 3 for i in layers})
    m={i:192 if i in middle else 0 for i in layers}
    if expanded:
        for j,i in enumerate(sorted(outer)):
            m[i]=(j+1)*4992//len(outer)-j*4992//len(outer)
    return cpu,dict.fromkeys(layers,0),m

def blocks(layout,d):
    a,g,m=layout
    for i in layers:
        offset=0 if i in middle else m[i]
        for kind,start,n in [('map',512 if i in middle else 768,m[i]),('gpu',2048-g[i],g[i]),('cpu',768+offset,a[i])]:
            if n:yield kind,i,list(range(2048*d+start,2048*d+start+n))

def pressure(log,last):
    # Timed after both lanes completed the step, before observing any new routes.
    from intervals import intersect,merge,sec
    lanes=log.layers[-72:]
    assert len(lanes)==72 and all(v['step']==last for v in lanes)
    pair=defaultdict(dict)
    for lane in lanes:
        e=lane['events']
        pair[lane['layer']][lane['lane']]=merge(zip(e['w'],e['r']))
    return {i:sec(intersect(pair[i][0],pair[i][1])) for i in layers}

def transfers(scores,turn,initial,load=None):
    # Plan identical layer pairs for the two GPUs. Move intact short runs
    # and avoid paying a refill on the final pass or chasing a single outlier.
    if turn not in (2,3,4,5):return []
    rank={i:scores[i] for i in layers}
    if load:
        avg=max(mean(load.values()),.001)
        for i in layers:rank[i]+=.04*(load[i]/avg-1)
    order=sorted(layers,key=rank.get)
    pairs=[]
    cap=6 if turn<=3 else 4
    cutoff=.18 if turn<=3 else .24
    for j in range(cap):
        lo,hi=order[j],order[-1-j]
        if rank[hi]-rank[lo]<cutoff:break
        kind='gpu' if (turn+j)%3==0 else 'cpu'
        if initial[kind=='gpu'][lo]<48:kind='cpu'
        pairs.append((kind,lo,hi,32))
    return pairs

