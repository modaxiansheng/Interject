"""Use only observations, fixed task statistics and optional visual evidence."""
def select(stall,overdue,net,history,answer):
    if stall:
        return answer!='keep' or net>=3
    if not overdue:
        return False
    recovered,n=history
    # A uniform prior shrinks the unaided recovery estimate for small cells.
    rate=(recovered+1)/(n+2)
    if n>=20 and rate<=.10:
        return True
    if n>=20 and rate>=.25:
        return False
    return answer=='reset'
