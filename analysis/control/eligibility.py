"""Summarize the fixed expert eligibility screen. No policy outcomes enter the screen."""
from pathlib import Path
import json
def run(groups):
    assert set(groups)=={'clean','rand'}
    def analyze(table):
        assert all(len(row)==5 and row[0]==100 and all(type(i) is int and i>=0 for i in row) for row in table)
        ok,f,exception,unstable,error=map(sum,zip(*table))
        total=sum(map(sum,table))
        assert total==ok+f+exception+unstable+error
        return dict(checks=total,selected=ok,excluded=total-ok,expert_failed=f+exception,
                    of_which_planner_exception=exception,unstable=unstable,other_error=error)
    assert len(groups['clean'])==len(groups['rand'])==10
    return {k:analyze(v) for k,v in list(groups.items())+[('all',groups['clean']+groups['rand'])]}
if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'evidence'
    (p/'eligibility_results.json').write_text(json.dumps(run(json.loads((p/'eligibility_bins.json').read_text())),indent=1))
