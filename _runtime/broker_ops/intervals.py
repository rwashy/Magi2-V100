"""Only interval arithmetic, integer microseconds on a common monotonic timebase."""
from itertools import chain
from collections import defaultdict

def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        assert b>=a,(a,b)
        if b==a:continue
        if not out or a>out[-1][1]:out.append((a,b))
        elif out[-1][1]<b:out[-1]=(out[-1][0],b)
    return out

def intersect(a,b):
    i=j=0
    out=[]
    while i<len(a) and j<len(b):
        l=max(a[i][0],b[j][0]);r=min(a[i][1],b[j][1])
        if r>l:out.append((l,r))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return out

def sec(intv):
    return sum(b-a for a,b in intv)/1e6

def expand(spans,delta):
    return merge((a-delta,b+delta) for a,b in spans if b-a+delta*2>0)

def union(*spans):
    return merge(chain.from_iterable(spans))

def split(lane):
    events=lane['events']
    def gpu(e1,e2):
        a,b=events.get(e1,[]),events.get(e2,[])
        assert len(a)==len(b)
        return merge(zip(a,b))
    def waits(tags):
        return merge((t,u) for t,u,q in lane['host'] if q in tags)
    assert len(events['w'])==len(events['r'])==len(events['d'])
    assert len(events['a'])==len(events['b'])==len(events['r'])
    assert not events.get('u') or len(events['u'])==len(events['r'])
    return dict(host=waits((0,1,2)),cold=waits((1,)),early=waits((2,)),copy=waits((0,)),
                gap=gpu('w','r'),work=gpu('r','d'),dma=gpu('a','b'),expand=gpu('u','v'))

def stats(timeline):
    logs=timeline['lanes']
    assert len(logs)==2*len(timeline['joins'])
    bykey={(z['step'],z['layer'],z['lane']):z for z in logs}
    assert len(bykey)==len(logs)
    intervals=[defaultdict(list),defaultdict(list)]
    per=[]
    sync={(a,b):y-x for a,b,x,y in timeline['layer_sync']}
    for j in timeline['joins']:
        step,layer=j['step'],j['layer']
        ls=[bykey[step,layer,i] for i in (0,1)]
        ab=[split(z) for z in ls]
        gaps=[(q['bracket_us']+1)//2 for q in ls]
        left,right=j['finish']
        z=dict(step=step,layer=layer,region='middle' if 13<=layer<=34 else 'outer',
               bracket_primary_us=gaps[0]*2,bracket_helper_us=gaps[1]*2,
               pre_sync_s=(j['pre_sync']-j['enter'])/1e6,
               submit_to_join_s=(j['drained']-j['submit'])/1e6,
               end_skew_s=abs(right-left)/1e6,helper_minus_main_s=(right-left)/1e6,
               join_sync_s=(j['drained']-j['both'])/1e6,
               collect_s=(j['gathered']-j['logged'])/1e6,
               after_layer_sync_s=sync[step,layer]/1e6,
               instrumentation_s=(j['logged']-j['drained']+j['submit']-j['pre_sync'])/1e6,
               gpu_event_overhang_s=max(0,max(r['events']['d'][-1] for r in ls)-j['drained'])/1e6)
        for k in ab[0]:
            a,b=[d[k] for d in ab]
            intervals[0][k].extend(a)
            intervals[1][k].extend(b)
            z['primary_'+k+'_s']=sec(a);z['helper_'+k+'_s']=sec(b)
            z['both_'+k+'_s']=sec(intersect(a,b))
            z['either_'+k+'_s']=sec(union(a,b))
        for direction,title in [(-1,'low'),(1,'high')]:
            w=[expand(v['gap'],direction*g) for v,g in zip(ab,gaps)]
            z['anchor_'+title+'_s']=sec(intersect(*w))
        for who,r in zip(('primary','helper'),ls):
            z[who+'_tiles']=len(r['events']['r'])
            z[who+'_overtake']=r['info'].get('bypasses',0)
            z[who+'_merged']=r['info'].get('merged',0)
        z['gpu_end_skew_s']=abs(ls[0]['events']['d'][-1]-ls[1]['events']['d'][-1])/1e6
        per.append(z)
    def summed(k):return sum(r[k] for r in per)
    summary={k:summed(k) for k in per[0] if k.endswith(('_s','_tiles','_overtake','_merged'))}
    summary['all_layer_sync_s']=sum(sync.values())/1e6
    summary['max_anchor_us']=max(z['bracket_us'] for z in logs)
    summary['helper_later']=sum(r['helper_minus_main_s']>0 for r in per)
    summary['pair_block_share_pct']=100*summary['both_host_s']/max(1e-9,summary['either_host_s'])
    summary['gpu_wait_share_pct']=100*summary['both_gap_s']/max(1e-9,summary['either_gap_s'])
    summary['read_calls']=sum(z[5] for z in timeline['read'])
    summary['read_GB']=sum(z[6] for z in timeline['read'])/1e9
    s=[]
    for i in (0,1):
        lane={k:merge(v) for k,v in intervals[i].items()}
        lane['read']=merge((a,b) for a,b,d,_,kind,_,_,miss in timeline['read'] if d==i and miss)
        s.append(lane)
    work=union(*(lane['work'] for lane in s))
    for k in ['read','dma','expand']:
        whole=union(*(lane[k] for lane in s))
        summary['union_'+k+'_s']=sec(whole)
        summary['overlap_work_'+k+'_s']=sec(intersect(whole,work))
        summary['other_overlap_'+k+'_s']=sec(union(*(intersect(s[i][k],s[1-i]['work']) for i in [0,1])))
    summary['overlap_read_dma_work_s']=sec(intersect(intersect(work,union(*(t['read'] for t in s))),
                                                       union(*(t['dma'] for t in s))))
    return summary,per
