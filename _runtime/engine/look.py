"""Cold-start speculative read order. Misses use the demand reader."""
from pathlib import Path
import json
from io_layout import skip
class Guide:
    def __init__(self):
        self.records=[]
        self.pending={}
        self.previous={}
    def shortlist(self,s,i,d,base,keys,limit=128):
        prev,counts=self.previous.get((i,d),(0,(1,)*2048))
        assert prev<s and (i,d) not in self.pending
        # Keep the last two transfer tiles ready regardless of the prediction.
        # Fill the front with requests in increasing on-disk order. A miss
        # anywhere is served by the original demand reader and never pruned.
        omit=skip(prev,counts,base,keys)
        assert limit in (64,96,128)
        if limit<128 and prev==s-1:
            # Prefer whole holes. Do not fragment a read to skip one page.
            gaps={k for k in keys if limit<=k-base<128 and not counts[k-base]}
            omit.extend(k for k in sorted(gaps) if k-1 in gaps or k+1 in gaps)
        blocked=set(omit)
        kept=[k for k in keys if k not in blocked]
        assert len(kept)>0 and kept==sorted(set(kept))
        self.pending[i,d]=(s,base,omit,kept)
        return kept
    def feedback(self,s,i,d,rows):
        step,base,omit,kept=self.pending.pop((i,d))
        assert s==step
        counts=tuple(n for r in rows for n in r)
        self.records.append(dict(step=s,i=i,d=d,withheld=len(omit),saved=sum(not counts[k-base] for k in omit),
                                 fallback=sum(counts[k-base]>0 for k in omit),
                                 waste=sum(not counts[k-base] for k in kept),scheduled=len(kept)))
        self.previous[i,d]=(s,counts)
