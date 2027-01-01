"""Constant-budget placement and read planning. No model, prompt, or captured routes."""
policy='split'
def select(name):
    global policy
    assert name in ('split','wide')
    policy=name

def book(layout,d,amount):
    if policy=='split':
        yield from ranges(layout,d,amount)
    else:
        from view_ranges import ranges as original
        yield from original(layout,d,amount)

def boundary(i):
    return i<=12 or i>=35

def rebalance(a):
    if policy!='split':return a
    # Move an equal number of permanent slots per boundary layer.
    b=dict(a)
    mid=sorted(i for i in b if not boundary(i))
    debit=160*(len(a)-len(mid))
    for i in b:
        if boundary(i):b[i]+=160
    for j,i in enumerate(mid):
        b[i]-=(j+1)*debit//len(mid)-j*debit//len(mid)
    assert sum(a.values())==sum(b.values()) and min(b.values())>0
    return b

def ranges(layout,d,amount):
    a,g,m=layout
    assert not sum(g.values()) and amount==32
    for i in sorted(a):
        n=a[i]//2
        seen=set()
        for kind,center,count in [('map',1024,m[i]),('cpu',512,n),('cpu',1536,a[i]-n)]:
            start=center-count//2
            assert start>=224 and start+count<=1792
            ids=list(range(start+2048*d,start+2048*d+count))
            assert seen.isdisjoint(ids)
            seen.update(ids)
            yield kind,i,ids
        assert len(seen)==a[i]+m[i]

def forecast(i,base,index,device,step=1):
    rest=[k for k in range(base,base+2048) if k not in index and k not in device]
    if policy=='wide':
        # First interval has no reliable feedback. Keep the original amount and
        # two long runs. On later steps fill the reclaimed capacity starting
        # after the last resident interval, not at the first head boundary.
        n=768 if i==2 or step>1 else 608 if boundary(i) else 640
        head=384 if n==768 else n-256
        mid=n-head-256
        ix=next(j for j,k in enumerate(rest) if k>=base+1472)
        q=rest[:head]+rest[ix:ix+mid]+rest[-256:]
        assert len(q)==n and q==sorted(set(q))
        return q
    size=768 if i==2 else 608 if boundary(i) else 640
    gap=len(rest)-size
    assert gap>0
    cursor=0
    selected=[]
    for j,n in enumerate([192,96,96,96,size-480]):
        start=cursor+j*gap//4
        selected.extend(rest[start:start+n])
        cursor+=n
    assert len(selected)==size and selected==sorted(set(selected))
    return selected

def skip(prev,counts,base,keys):
    if policy=='wide':
        return [k for k in keys if (192 if prev<2 else 128)<=k-base<1984 and not counts[k-base]]
    # Suppress predicted holes, keeping both run endpoints ready. A cold
    # unrelated prior must agree on consecutive holes to split a read.
    holes={k for k in keys if 32<=k-base<2016 and not counts[k-base]}
    return [k for k in keys if k in holes and (prev or k-1 in holes or k+1 in holes)]
