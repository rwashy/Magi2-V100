"""Very sparse video exact attention. Independent head/row lengths, same full key domain for the approximation."""
from geometry import COLS,ROWS,STEPS
import torch
from functools import lru_cache
from geometry import V,B,K,FRAME_STRIDE
D=128;S=D**-.5
SHIFTS=(9,6,3,-3,-6,-9)
def _profile(i,step,bp):
    if bp in (3000,6000):
        # Preserve the exact 15% depth, step, head and row policy. Add a
        # uniform amount to the centers, then let make() re-rank live data.
        center,gap,band=_profile(i,step,1500)
        delta,rest=divmod((bp-1500)*900,10000)
        assert rest==0 and center+delta+15*gap//2+band<900
        return center+delta,gap,band
    if bp==312.5:
        # Half of 6.25%, exactly 1125 over the layer grid before early-step adjustment.
        b=68 if i in (0,1,39) else 67 if i==38 else 28 if i<6 or i>=34 else 20 if 14<=i<=21 else 25 if 26<=i<=33 else 22+i%2
        med=b+(5,3,1,-1,-3,-5)[step-1]
        return med,0,max(2,med//8)
    if bp==150:
        # 1080 / (40*900), leave at least five exact blocks on every query.
        b=30 if i in (0,39) else 28 if i in (1,38) else 14 if i<6 or i>=34 else 10 if 14<=i<=25 else 12
        return b+int(step<=3)-int(step>3),0,1
    # 2250 across 40 layers at 6.25% = 56.25 rows of 128 keys out of 900.
    b=136 if i in (0,39) else 135 if i in (1,38) else 56 if i<6 or i>=34 else 45
    if 26<=i<=33:b+=5
    if 14<=i<=21:b-=5
    assert 0<=i<40 and step in range(1,7) and bp in (625,1250,1500,1875,2500,3750,4375)
    mult=min(4,bp//625)
    # Pass the extra percentage above 25% to all layers, with exact remainder handling.
    extra,rem=divmod((bp-mult*625)*36,10*40)
    b=b*mult+extra+int((i*13)%40<rem//10)
    shift=0 if bp==1500 else SHIFTS[step-1]*min(mult,2)
    med=b+shift
    gap=2*min(mult,3)
    band=min(max(4,med//8),28)
    assert med-15*gap//2-band>=5 and med+15*gap//2+band<900
    return med,gap,band

# The historic sparse policy uses a normalized grid of 900 units.
# Scale its cumulative row mass, preserving sums and avoiding per-layer rounding drift.
@lru_cache(None)
def budget(i,step,bp):
    ref,gap,band=_profile(i,step,bp)
    prior=sum(_profile(j,step,bp)[0] for j in range(i))
    med=round((prior+ref)*B/900)-round(prior*B/900)
    med=max(1,min(B-1,med))
    room=min(med-1,B-1-med)
    band=min(room,round(band*B/900))
    gap=2*min(round(gap*B/1800),(room-band)//15)
    return med,gap,band
@lru_cache(None)
def nearby(device):
    j=torch.arange(B,device=device)
    distance=(j[:,None]-j[None,:]).abs()
    # Local diagonal and adjacent flattened blocks, plus approximately one frame before and after.
    return (distance<=1)|(distance==FRAME_STRIDE)
def order(x):return x.argsort(dim=-1,stable=True).argsort(dim=-1,stable=True)
def make(score,krisk,layer,step,bp):
    med,gap,band=budget(layer,step,bp)
    span=gap*15//2
    if bp in (150,312.5):
        width=7 if bp==312.5 else 3
        if min(med-1,B-1-med)>=band+width:span=width
    peak=med+span+band
    # Risk is the measured within-key-block variance, standardized per KV head.
    # This adjustment only affects ordering. Never modify Q*K logits, rotary coordinates or attention sinks.
    weight=(krisk-krisk.mean(-1,keepdim=True))/krisk.std(-1,keepdim=True,unbiased=False).clamp_min_(1.e-6)
    scale=score.std(-1,keepdim=True,unbiased=False)
    rank=score+scale.mul_(.15)*weight.repeat_interleave(8,dim=0)[:,None,:]
    ranked=rank.masked_fill_(nearby(score.device),torch.inf).topk(peak,dim=2,sorted=True).indices
    del rank
    prob=score.softmax(dim=-1).gather(2,ranked)
    # Allocate in proportion to the marginal mass in the movable band, not total attention weight.
    gain=prob[:,:,med-band:med+band].sum(-1).mean(-1)
    centers=(med-span+(gap*order(gain) if gap or not span else 2*(order(gain)//(2 if bp==312.5 else 4)))).int()
    prefix=prob.cumsum(-1)
    def cdf(shift):return prefix.gather(-1,(centers.long()+shift-1)[:,None,None].expand(-1,B,1)).squeeze(-1)
    value=cdf(band)-cdf(-band)
    widths=centers[:,None]+(2*order(value)-(B-1)).sign().int()*band
    del prefix,prob
    valid=torch.arange(peak,device=score.device)[None,None,:]<widths[:,:,None]
    idx=ranked.int().masked_fill_(~valid,-1).sort(-1).values
    del valid,ranked
    ids=torch.arange(COLS,device=score.device,dtype=torch.int32).expand(16,ROWS,COLS).contiguous()
    start=K-2*peak
    ids[:,:B,start:K:2]=idx*2
    ids[:,:B,start+1:K:2]=idx*2+1
    ids[:,:B,0]=K-2*widths
    mask=torch.zeros((16,B,(B+1)),device=score.device,dtype=torch.bool)
    mask.scatter_(2,idx.long()+1,True)
    mask=mask[:,:,1:]
    counts=mask.sum(-1,dtype=torch.int32)
    details=torch.stack((counts.sum(-1,dtype=torch.int32),counts.amin(-1),counts.amax(-1),
                         (counts!=widths).sum(-1,dtype=torch.int32)),-1)
    return ids,centers,gain,mask,details

def select_dynamic(q,k,layer,recipe,step,cut,records):
    assert recipe=='floor'
    qm=q[:V].view(B,128,16,128).mean(1,dtype=torch.float32).transpose(0,1)
    kt=k[:V].view(B,128,2,128)
    km=kt.mean(1,dtype=torch.float32).transpose(0,1)
    k2=torch.linalg.vector_norm(kt,dim=1,dtype=torch.float32).square_().mul_(1/128).transpose(0,1)
    risk=k2.sub_(km.square()).clamp_min_(0).mean(-1)
    score=torch.bmm(qm.reshape(2,(8*B),128),km.transpose(1,2)).reshape(16,B,B).mul_(S)
    ids,centers,gain,mask,details=make(score,risk,layer,step,cut)
    records.append(details)
    return ids,centers,gain,(qm,km,score,mask)
def verify_detail(data,recipe,cut,records):
    assert recipe=='floor' and len(data)==len(records)==STEPS*160
    slots=0
    for row,record in zip(data,records):
        med,gap,band=budget(row['layer'],row['step'],cut)
        assert sum(row['heads'])==16*med
        tot=record.tolist()
        row['region_totals']=tot
        for center,(actual,low,high,mismatch) in zip(row['heads'],tot):
            assert actual==center*B and low==center-band and high==center+band and not mismatch
            slots+=actual
    assert slots==sum(budget(i,s,cut)[0]*64*B for s in range(1,STEPS+1) for i in range(40))
    if STEPS==6 and B%900==0:assert slots*10000==cut*6*40*64*B*B

