import numpy as np
def demand_cost(counts):
    """Active groups and excess padded token work, in rough row equivalents."""
    out=[]
    for c in counts.reshape(8,256):
        nc=c[c>0]
        padded=np.pad(nc,(0,(-len(nc))%8)).reshape(-1,8)
        peak=((padded.max(axis=1)+7)//8*8)*8
        real=padded.sum(axis=1)
        cost=np.where((peak<=1.6*real)&(peak<=16384),peak,real+48*8)
        out.append(float(cost.sum()+len(nc)*64))
    return np.asarray(out)

