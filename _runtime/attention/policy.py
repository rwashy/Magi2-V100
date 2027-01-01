"""Full-grid 75% schedules, independent of reference activations and expert IDs."""
BOUNDARY=(0,1,38,39)
def previous(layer):
    return 900 if layer in BOUNDARY else 706 if layer<6 or layer>=34 else 634

# Full sweeps through both physical GPUs use the same group sum.
def _profile(layer,mode):
    if mode in ('comp','warm','adapt','fixed'):return previous(layer),12
    if mode in ('early','earlyfine'):
        # Reverse the transfer: exact prefix, narrower per-head spread.
        if layer<12 or layer>=38:return 900,0
        if layer<=15:return 720,12
        if layer<=19:return 624,12
        if layer<=25:return 520,12
        if layer<=34:return 450,12
        return 618,12
    assert 0<=layer<40 and mode in ('focus','fine')
    if layer in BOUNDARY:return 900,0
    if layer<=5:return 706,22
    if layer<=15:return 554,34
    if layer<=19:return 600,30
    if layer<=22:return 646,28
    if layer<=25:return 680,26
    if layer<=28:return 742,20
    if layer<=31:return 735,20
    if layer<=34:return 703,24
    return 706,22
def layout(layer,mode):
    from geometry import B
    ref,gap=_profile(layer,mode)
    if ref==900:return B,0
    mid=max(1,min(B-1,round(B*ref/900)))
    return mid,2*min(round(B*gap/1800), (min(mid,B-mid)-1)//15)
