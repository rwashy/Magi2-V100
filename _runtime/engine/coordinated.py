"""Keep the original graph, pulse fences, and numerical reduction order."""
from pulses import Pulsed
from geometry import FF,TILE,CUT,FFINIT
from governor import Joint,active
from math import ceil
from live_share import Share
import pynvml as nv

class Shared(Pulsed):
    def __init__(self,s,trace):
        super().__init__(s,trace)
        self.control=Share(FF,TILE,self.capacity)
        self.cards=[nv.nvmlDeviceGetHandleByIndex(i) for i in trace.plan['devices']]
        trace.other['scheduler']='live-v1'
        self.joint=Joint(CUT,FF,TILE,self.capacity)
        self.joint_rows=None
        self.round=0
        if 'B' in trace.plan.get('p0_modes',''):
            for d,dev in enumerate(self.devices):
                residue=(CUT if d else FF-CUT)%TILE
                if residue:dev.compile_boundary(residue)
            trace.other['partial_graph_rows']=[(FF-CUT)%TILE,CUT%TILE]
    def normalize(self,*a,**kw):
        if self.round!=self.trace.step:
            if self.round==0 or self.trace.plan.get('series'):
                self.control=Share(FF,TILE,self.capacity)
                self.joint.reset()
                self.target=FFINIT
            self.round=self.trace.step
            self.trace.other.setdefault('p0_steps',[]).append('B' if active(self.trace) else 'A')
        self.joint_rows=self.joint.rows if active(self.trace) else None
        if self.joint_rows is not None:
            self.target=ceil(self.joint_rows/TILE)
        for dev in self.devices:dev.boundary_active=self.joint_rows is not None
        super().normalize(*a,**kw)
        self.record['step_id']=self.trace.step
        self.record['policy']='B' if self.joint_rows is not None else 'A'
    def feedback(self,eng,ev):
        super().feedback(eng,ev)
        if not self.decoupled or (self.trace.plan.get('series') and not self.trace.plan.get('p0_modes')):return
        row=self.results[-1]
        try:
            clocks=[nv.nvmlDeviceGetClockInfo(c,nv.NVML_CLOCK_SM) for c in self.cards]
        except nv.NVMLError:
            clocks=None
        # Only the NEXT work partition changes. Reuse all completion stamps
        # after Pulsed.feedback recorded them at the original layer fence.
        if self.joint_rows is not None:
            exposure=sum(ev.spans[k][0].elapsed_time(ev.spans[k][1]) for k in ('mlp_to_main','mlp_to_helper') if k in ev.spans)
            decision=self.joint.finish(row,clocks,exposure)
        else:
            decision=self.control.decide(row,self.trace.step,clocks)
        self.target=decision['chosen']
        row.update(scheduler=decision,legacy_next_on_observed=row['next_tiles'],next_tiles=self.target)
