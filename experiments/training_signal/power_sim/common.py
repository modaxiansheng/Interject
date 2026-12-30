"""Loads the real states of the first design (mk_data.py) as arrays: episode x checkpoint x action; action 0 = continue."""
import json, os, csv, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); K=7
ROOT=os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(H))); RUNS=os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT,"runs"); WORK=os.path.join(RUNS,"training_signal")
rd=lambda s:[json.loads(l) for l in open(WORK+"/first_design/data/states_%s.jsonl"%s)]
def load():
    by={}
    for s in ("train","val","test_unseen"):
        for x in rd(s): by.setdefault(x["meta"]["id"],[]).append((s,x))
    ids=sorted(by); T=max(len(v) for v in by.values()); n=len(ids)
    O=np.zeros((n,T,K,2)); X2=np.zeros((n,T,K)); N2=np.zeros((n,T,K)); m=np.zeros((n,T,K),bool); arm=np.full((n,T,K),-1); task=[]; ok=[]; sp=[]; info=[[None]*T for _ in ids]
    A=["cont","retry","rephrase","subgoal","vpregrasp"]
    for e,i in enumerate(ids):
        q=sorted((x for _,x in by[i]),key=lambda x:x["meta"]["ck"]); sp.append(by[i][0][0]); task.append(q[0]["meta"]["task_key"]); ok.append(bool(q[0]["meta"]["official_success"]))
        for t,x in enumerate(q):
            info[e][t]=x
            for k,a in enumerate(x["actions"]):
                O[e,t,k]=a["o2"]; m[e,t,k]=1; N2[e,t,k]=a["n_all"]-2; X2[e,t,k]=round(a["p_all"]*a["n_all"])-sum(a["o2"]); arm[e,t,k]=A.index(a["arm"]) if a["arm"] in A else 4
    ts=sorted(set(task)); task=np.array([ts.index(t) for t in task])
    return dict(ids=ids,O=O,X2=X2,N2=N2,m=m,arm=arm,task=task,ok=np.array(ok),sp=np.array(sp),ts=ts,info=info)
def weights(ok,base):
    return np.where(ok,base/max(ok.sum(),1),(1-base)/max((~ok).sum(),1))
