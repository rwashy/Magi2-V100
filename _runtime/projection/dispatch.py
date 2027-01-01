"""Route the large, irregular workloads through the existing bounded cuBLAS loop.
Each weight still uses the same <=2048-row GEMMs. Only rotation and dispatch are
shared by more chunks. Limit the gate projection temporary to 384 MiB.
"""
class LongProjection:
    def __init__(self,original):
        self.base=original
    def __call__(self,ops,raw,rows,counts,stats,force_loop=False):
        n=len(rows)
        if (not force_loop and 5200<n<=49152 and rows.is_contiguous()
            and 0<len(raw)<=8 and max(counts)>2048 and min(counts)>0):
            stats['long_groups']+=1
            stats['long_tokens']+=n
            return self.base.ragged(ops,raw,rows,counts,stats)
        return self.base(ops,raw,rows,counts,stats,force_loop)
