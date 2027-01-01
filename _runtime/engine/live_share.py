"""Causal control shared by all attention budgets. No model or GPU imports."""
from statistics import median

def clip(x,a,b):
    return max(a,min(b,x))

def cost(lane):
    # Wall per FFN tile including contention while the expert stream is live.
    return median((b-a)/1000/(j-i) for _,i,j,a,b in lane['bursts'] if j>i)

class Share:
    def __init__(self,ff,tile,capacity):
        self.low=max(1,round(.20*ff/tile))
        self.high=capacity
        assert self.low<=self.high and self.high*tile<ff
        self.error=0.
        self.step=None
        self.slope=None
        self.rate=None
    def decide(self,row,step,mhz):
        n=row['tiles']
        # End time is max(last routed expert, last shared FFN) on each lane.
        # Include remote-join stalls. A positive error means GPU 0 ran longer.
        diff=row['finish_delta_ms']-1.5*row['join_ms']
        per=[cost(row['lane'+str(d)]) for d in (0,1)]
        service=max(1.,sum(per))
        self.slope=service if self.slope is None else .75*self.slope+.25*clip(service,.6*self.slope,1.6*self.slope)
        if self.step!=step:
            self.error=0.
            self.step=step
        err=clip(diff/self.slope,-3.25,3.25)
        self.error=.62*self.error+.38*err
        # Transient clock changes can bias a borderline decision, never drive
        # a move by themselves. Sustained differences are already in diff.
        drift=0.
        if mhz and min(mhz)>0:
            rate=clip(mhz[1]/mhz[0],.65,1.35)
            if self.rate is not None:
                drift=clip(2*(rate-self.rate),-.18,.18)
                if drift*self.error<0:drift=0.
            self.rate=rate if self.rate is None else .8*self.rate+.2*rate
        control=self.error+drift
        dist=0 if abs(control)<.40 else min(2,max(1,round(abs(control))))
        wanted=n+(dist if control>0 else -dist)
        nxt=clip(wanted,self.low,self.high)
        detail=dict(step=step,lower=self.low,upper=self.high,sm_mhz=mhz,tile_ms=per,
                    slope_ms=self.slope,delta_ms=diff,error_tiles=self.error,clock_bias=drift,
                    unbounded=wanted,chosen=nxt)
        if nxt!=n:self.error*=.54
        elif nxt!=wanted:self.error*=.35
        return detail

def prefix(rows,step,i):
    # Keep the first and last runs eager. Relax the protected prefix by at
    # most two read tiles only with two successive low-stall, wasteful passes.
    # The actual expert mask is never an input to this scheduler for this pass.
    if step<3:return 128
    prev=[r for r in rows if r['layer']==i and step-2<=r['step']<step]
    if len(prev)!=2 or {x['step'] for x in prev}!={step-2,step-1}:return 128
    if max(r['wait_disk_s']+r['early_wait_s'] for r in prev)>.002:return 128
    waste=min(r['predicted']-r['predicted_used'] for r in prev)
    return 128-32*min(2,max(0,waste)//16)
