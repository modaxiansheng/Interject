"""Retry coverage accounting. All 16 cells describe matched starts, including silent episodes."""
from pathlib import Path
import json

def account(tables,trace,pairs):
    assert set(tables)==set(trace)
    result={}
    for k,tab in tables.items():
        assert len(tab)==4 and all(len(v)==4 and all(type(x) is int and x>=0 for x in v) for v in tab)
        a=[sum(row) for row in tab]
        q=trace[k]
        assert a==[q['no_query'],q['episodes']-q['no_query']-q['retried'],q['first'],q['later']]
        assert [sum(col) for col in zip(*pairs['fresh_to_'+k])]==[tab[t][y]+tab[t+1][y] for t in (0,2) for y in range(4)]
        baseline=[ff+fs for ff,fs,sf,ss in tab]
        rule=[ff+sf for ff,fs,sf,ss in tab]
        up=[v[1] for v in tab];down=[v[2] for v in tab]
        assert sum(baseline)-sum(rule)==sum(up)-sum(down)
        result[k]=dict(episodes=a,fresh_failures=baseline,rule_failures=rule,up=up,down=down,
                       fresh_failures_reached=sum(baseline[2:]),fresh_failures_unreached=sum(baseline[:2]),
                       rule_failures_after_retry=sum(rule[2:]),rule_failures_without_retry=sum(rule[:2]),
                       silent_up=sum(up[:2]),silent_down=sum(down[:2]))
    return result

if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'evidence'
    for f in d.glob('reach_*_bins.json'):
        b=f.name.split('_')[1]
        read=lambda name:json.loads((d/name).read_text())
        out=account(read(f.name),read('trace_'+b+'_results.json'),read('paired_'+b+'_bins.json'))
        f.with_name(f.name.replace('_bins','_results')).write_text(json.dumps(out,indent=1))
