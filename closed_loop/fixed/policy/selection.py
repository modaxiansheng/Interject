"""Decide whether to interrupt using two independent matched calibration cohorts.
A neutral visual input is the history-only control. A reset never changes the instruction.
"""
def select(stall, overdue, support, recovery, answer):
    a,b=(gain-loss for gain,loss in support)
    replicated=min(a,b)>0
    plausible=max(a,b)>0 and min(a,b)>=0
    if not plausible:
        return False
    if stall:
        # If only one cohort improved, demand an unopposed history or visual evidence.
        clean=all(loss==0 for gain,loss in support)
        return replicated or answer=='reset' or (clean and answer!='keep')
    if not overdue:
        return False
    good,n=recovery
    prob=(good+1)/(n+2)
    if n>=20 and prob>=.25:
        return False
    if n>=20 and prob<=.10 and replicated:
        return answer!='keep'
    return answer=='reset'
