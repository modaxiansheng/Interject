"""CPU-only checks of query placement, flag timing and budget exhaustion."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'robotwin'/'query_timing'))
from controller import QueryController
from query_schedule import offset

def check():
    assert [offset(i) for i in range(10)]==list(range(200000,1200000,100000))
    n=0
    for h in [400,500,700,1500,1700]:
        ticks=list(range(100,h-99,50))
        for end in range(len(ticks)+1):
            observed=ticks[:end]
            for stall in [0,*observed]:
                variants=[]
                for mode in ('first','reserve'):
                    ctrl=QueryController(mode,h)
                    assert ctrl.observe(50,0,0,False) is None
                    for t in observed:
                        ctrl.observe(t,0.1 if t==stall else 2,0,False)
                    last=300 if mode=='first' else h-100
                    expected=stall if stall<=last else 0
                    assert ctrl.reset==expected
                    assert ctrl.queries==[j for j in observed if j in (100,200,last,expected) and (not expected or j<=expected)]
                    variants.append(ctrl)
                a,b=variants
                assert len(a.queries)-len(b.queries) in (0,1)
                assert (a.reset!=b.reset)==(stall>300)
                if h==400:assert (a.reset,a.queries)==(b.reset,b.queries)
                n+=1
    assert n==1069
    c=QueryController('reserve',700)
    c.observe(50,0,0,False)
    assert not c.observe(100,1.5,0,False).stall
    assert not c.observe(150,0,0,True).stall
    assert c.observe(200,1.49,0,False).retry
    assert c.observe(250,0,0,False) is None
    print(n,'motion histories and boundary checks passed')
if __name__=='__main__':check()
