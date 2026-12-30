"""Aggregate query histories. Each code represents a number of complete episodes."""
from pathlib import Path
import json
def run(hist):
    ans={}
    for key,h in hist.items():
        no=0;n=q=first=later=both=reg=0
        for code,num in h.items():
            assert type(num) is int and num>0
            n+=num
            if code=='-':
                no+=num;continue
            assert 1<=len(code)<=3 and set(code)<=set('bgsBGS') and code[:-1].islower()==bool(code[:-1])
            q+=num*len(code)
            if key!='fixed_retry':
                assert all(c=='g' for c in code[:-1]) and code[-1] in 'BSg'
            else:assert code[-1]!='S'
            if code[-1].isupper():
                first+=num*(len(code)==1);later+=num*(len(code)>1)
                both+=num*(code[-1]=='B');reg+=num*(code[-1]=='G')
        ans[key]=dict(episodes=n,queries=q,no_query=no,retried=first+later,first=first,later=later,at_grid_and_stall=both,at_grid_only=reg)
    return ans
if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    for p in d.glob('trace_*_bins.json'):
        p.with_name(p.name.replace('_bins','_results')).write_text(json.dumps(run(json.loads(p.read_text())),indent=1))
