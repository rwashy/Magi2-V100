"""P0 controls only independent work. All timings are ms, indices are actual row counts."""
from statistics import median
from math import ceil
def clip(v,lo,hi):return min(hi,max(lo,v))
def pulse_plan(work,n,until,burst=3):
    # Cumulative routed token counts including a per-weight cost. Each FFN
    # burst is released by a real expert completion, never a host sleep.
    m=len(work)
    end=clip(round(m*until),1,m)
    stride=max(burst,ceil(n/end))
    count=ceil(n/stride)
    assert 1<=count<=end and all(x>0 for x in work)
    plan={}
    goal=sum(work)*until
    acc=0
    i=0
    for j in range(count):
        target=goal*j/max(1,count-1)
        while i<end-(count-j) and acc+work[i]<target:
            acc+=work[i];i+=1
        plan[i+1]=min(n,(j+1)*stride)
        acc+=work[i];i+=1
    assert len(plan)==count and list(plan.values())[-1]==n
    return plan

class Joint:
    def __init__(self,cut,ff,tile,cap):
        assert not cut%256 and not ff%256 and not tile%256
        self.cut=cut
        self.tile=tile
        self.ff=ff
        self.hi=min(ff-256,cap*tile,cut+2*tile)
        self.lo=max(256,cut-2*tile)
        self.reset()
    def reset(self):
        self.rows=self.cut
        self.pressure=0.
        self.last=0
        self.streak=0
        self.ratio=[1.,1.]
        self.link=5.0
        self.hot=[0.,0.]
        self.turns=0
    def finish(self,row,clocks,transfer_ms):
        a,b=row['lane0'],row['lane1']
        def cost(l):
            # Include both the concurrently submitted graph and competition
            # with routed work. Fractional boundary tiles are kept separate.
            return median((end-start)*.001/(k-j) for _,j,k,start,end in l['bursts'])
        c0,c1=cost(a),cost(b)
        slack=[(l['expert_end']-l['end'])*.001 for l in (a,b)]
        expert=row['primary_minus_helper_ms']
        actual=row['finish_delta_ms']-1.5*row['join_ms']
        diff=clip(.65*actual+.35*expert,-120.,120.)
        if clocks and min(clocks)>0:
            self.ratio=[clip(max(clocks)/v,1.,1.33) for v in clocks]
        self.pressure=.68*self.pressure+.32*diff
        sign=1 if self.pressure>0 else -1
        self.streak=self.streak+1 if self.last==sign else 1
        self.last=sign
        now=row['helper_rows']
        assert now==self.rows and self.lo<=now<=self.hi and now%256==0
        distance=abs(now-self.cut)/self.tile
        if distance>.25 and transfer_ms>0:
            self.link=.80*self.link+.20*clip(transfer_ms/distance,1.,15.)
        # Project makespan around the current partition, then charge only
        # incremental exposure for boundary traffic, not full stream service.
        scale=max(5.,.5*(c0+c1))
        def risk(k):
            delta=(k-now)/self.tile
            # Relative ends against their midpoint. The slower lane matters.
            longest=max(self.pressure*.5-delta*c0,-self.pressure*.5+delta*c1)
            penalty=(self.link+.21*scale)*abs(k-self.cut)/self.tile
            return longest+penalty+abs(delta)*.20*scale
        choices=[now]
        if self.streak>=2 or abs(self.pressure)<.75*scale:
            choices.extend([clip(now+s*self.tile,self.lo,self.hi) for s in (-1,1)])
        if abs(now-self.cut)<=self.tile:choices.append(self.cut)
        want=min(choices,key=risk)
        if risk(now)-risk(want)<max(3.,.18*scale):want=now
        if self.rows!=want:
            self.pressure*=.55
            self.turns+=1
        self.rows=want
        # Bias contention management toward the later expert queue. Each
        # device retains exclusive weight ownership and its own CUDA stream.
        self.hot=[clip(self.pressure/max(1,scale*2),-1.,1.),clip(-self.pressure/max(1,scale*2),-1.,1.)]
        return dict(step=row['step_id'],owner_rows=self.cut,chosen_rows=want,chosen=ceil(want/self.tile),
                    lower=ceil(self.lo/self.tile),upper=ceil(self.hi/self.tile),tile_ms=[c0,c1],sm_mhz=clocks,
                    delta_ms=diff,filtered_ms=self.pressure,slack_ms=slack,traffic_per_tile_ms=self.link,
                    observed_link_ms=transfer_ms,choices=[[z,risk(z)] for z in sorted(set(choices))])
    def release(self,d,work,n):
        # Free the end of a long expert queue of competing FFN launches.
        # Hot side gets shorter bursts. No reduction changes or head sorting.
        value=self.hot[d]
        last=clip(.74-.07*value,.65,.82)
        return pulse_plan(work,n,last,2 if value>.55 else 3),last
def active(trace):
    m=trace.plan.get('p0_modes')
    return bool(m and trace.step and m[trace.step-1]=='B')
