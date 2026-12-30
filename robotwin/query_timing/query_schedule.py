"""The only treatment change is the admission criterion for query three."""
def decide(which, used, step, stalled, cap, raw):
    assert which in ('first','reserve') and 0<=used<=2
    if raw is None:return None
    assert raw in ('grid','stall') and 100<=step<=cap-100
    assert step%50==0 and (raw=='grid')==(step%100==0)
    assert stalled or raw=='grid'
    if which=='reserve' and used==2 and not stalled and step<((cap-100)//100)*100:
        return None
    return raw

def offset(b):
    assert type(b)==int and 0<=b<10
    return 100000*(b+2)
