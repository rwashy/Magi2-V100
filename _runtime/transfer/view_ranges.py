"""Reserve additional read-only expert views without displacing a single existing key."""
from quotas import blocks,layers,outer,prior
from functools import lru_cache

@lru_cache(None)
def add_by_layer(amount):
    assert amount in (0,32)
    # Spread additional windows over the middle layers without a saved trace.
    inner=sorted(set(layers)-outer)
    count=len(layers)-2*len(outer)
    work={inner[i*len(inner)//count] for i in range(count)}
    extras={i:2*amount if i in outer else amount if i in work else 0 for i in layers}
    assert sum(extras.values())==amount*36
    return extras

def extend(layout,amount):
    a,g,m=layout
    assert amount in (0,32)
    more=add_by_layer(amount)
    return a,g,{i:m[i]+more[i] for i in layers}

def ranges(layout,d,amount):
    if not amount:yield from blocks(layout,d);return
    a,g,m=layout
    extra=add_by_layer(amount)
    ref=(a,g,{i:m[i]-extra[i] for i in layers})
    for k,i,ids in blocks(ref,d):
        if k=='map':
            if i in outer:ids=list(range(ids[0]-extra[i],ids[0]))+ids
            else:ids+=list(range(ids[-1]+1,ids[-1]+1+extra[i]))
            assert len(ids)==m[i] and ids[0]%2048>=512 and ids[-1]//2048==d
        yield k,i,ids
