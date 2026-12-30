"""When does an intervention pay?  Gain where continue would fail, cost where it would succeed, and the precision a trigger needs to break even.  Statistics on stored branches only.
Usage: python experiments/when_to_interrupt/gain_cost.py [--bench LP|RC] [--dump states.json]          default: LP
Input:  LP (LIBERO-PRO)  $INTERJECT_DATA/{gen_vis2,gen_visr}/out_*.jsonl          RC (RoboCasa365)  $INTERJECT_DATA/robocasa365/gen_vpg/out_*.jsonl
Only repeats 0 and 1 of every action are used; several candidate texts of one action are averaged; a vpregrasp that was not executed is no action.  Weights as in effects.py.
Units: percentage points of success, with a 95% interval from 2000 bootstrap draws of the tasks.  Printed for all checkpoints, stall / grid triggers and (LP) the 32 training and 8 held-out tasks:
  if fails / if succeeds   action - continue where one continue run failed / succeeded, measured with the OTHER run of both, so that the condition and the measurement use different runs
  break-even               c / (c + g), g = gain if fails, c = loss if succeeds: the smallest share of true failures among the interruptions at which this action does not lose (100% if g <= 0)
  foresight+fixed          gain per checkpoint if every failure were known in advance and this one action were always used there
  best cross / best naive  gain of the best action, chosen on one repeat and measured on the other / chosen and measured on the same two repeats (too high)
  share where some action beats continue in one run; repeat gain: what remains of that advantage in the other run
LP only, at the end: rules that do not look at the state (one action per key, for example per trigger), each learned without the task on which it is measured, and how often they choose each action."""
import argparse,json,glob,collections,os,random
ap=argparse.ArgumentParser(description="Gain where the policy fails, cost where it succeeds, break-even precision."); ap.add_argument("--bench",choices=("LP","RC"),default="LP"); ap.add_argument("--dump",help="also write the states used here to this json file")
o=ap.parse_args(); LP=o.bench=="LP"
D=os.environ.get("INTERJECT_DATA") or os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"data")
HO={'10:0','10:4','goal:2','goal:6','object:0','object:4','spatial:3','spatial:7'}
R={}
for f in sorted(glob.glob(D+('/gen_vis[2r]/out_*.jsonl' if LP else '/robocasa365/gen_vpg/out_*.jsonl'))):
    for l in open(f):
        if l.endswith('\n'):
            r=json.loads(l)
            if not r.get('error'): R.setdefault(r['id'],r)
X=[r for r in R.values() if r.get('branches')]; ok=lambda r:bool(r['trunk_success_in_cap'])
ns=sum(map(ok,X)); W={True:.5888/ns,False:.4112/(len(X)-ns)} if LP else {True:1/.34,False:1.}
S=[]
for r in X:
    by=collections.defaultdict(dict)
    for x in r['branches']:
        if x.get('j') in (0,1) and not x.get('skipped') and (x['arm']!='vpregrasp' or (x.get('vpg') or {}).get('executed') is True):
            by[(x['ck'],x['arm'],x['ci'])][x['j']]=int(bool(x['success_in_cap']))
    for c in r['checkpoints']:
        a={k[1:]:(v[0],v[1]) for k,v in by.items() if k[0]==c['step'] and len(v)==2}
        if ('cont',0) in a:
            m=collections.defaultdict(list)
            for k,v in a.items(): m[k[0]].append(v)
            m={k:tuple(sum(v[i] for v in L)/len(L) for i in (0,1)) for k,L in m.items()}
            S.append(dict(t=r['suite'].split('_')[1]+':'+str(r['task']) if LP else r['task_name'],w=W[ok(r)],trig=c['trigger'],step=c['step'],a=a,m=m,suite=r['suite']))
print('states',len(S),'tasks',len({s['t'] for s in S}))
ARMS=('retry','rephrase','subgoal','vpregrasp') if LP else ('retry','rephrase','subgoal')      # RC: too few executed pregrasps
def boot(Q,num,den=None,n=2000):
    T=collections.defaultdict(lambda:[0.,0.])
    for s in Q: T[s['t']][0]+=s['w']*num(s); T[s['t']][1]+=s['w']*(1 if den is None else den(s))
    ts=sorted(T); rng=random.Random(0); b=[]
    for _ in range(n):
        q=rng.choices(ts,k=len(ts)); d=sum(T[t][1] for t in q)
        if d>0: b.append(sum(T[t][0] for t in q)/d)
    b.sort(); return sum(T[t][0] for t in ts)/sum(T[t][1] for t in ts),b[int(.025*len(b))],b[int(.975*len(b))]
f=lambda z:'%+.1f [%+.1f, %+.1f]'%tuple(100*x for x in z)
def cond(s,arm,fail):   # condition on continue run i, evaluate with the other run of both
    c=s['m']['cont']; v=s['m'].get(arm)
    return (0,0) if v is None else (sum((v[1-i]-c[1-i]) for i in (0,1) if (c[i]==0)==fail)/2,sum(1 for i in (0,1) if (c[i]==0)==fail)/2)
for nm,sel in (('all',lambda s:1),('stall',lambda s:s['trig']=='stall'),('grid',lambda s:s['trig']!='stall'),('train32',lambda s:s['t'] not in HO),('heldout',lambda s:s['t'] in HO))[:5 if LP else 3]:
    Q=[s for s in S if sel(s)]; print('##',nm,len(Q))
    for a in ARMS:
        L=[s for s in Q if a in s['m']]
        g=boot(L,lambda s:cond(s,a,True)[0],lambda s:cond(s,a,True)[1]); c=boot(L,lambda s:cond(s,a,False)[0],lambda s:cond(s,a,False)[1])
        # break-even precision and its bootstrap
        T=collections.defaultdict(lambda:[0.]*4)
        for s in L:
            for k,z in enumerate(cond(s,a,True)+cond(s,a,False)): T[s['t']][k]+=s['w']*z
        be=lambda q:(lambda v:(lambda g,c:c/(c+g) if g>0 and c>0 else (1. if g<=0 else 0.))(v[0]/v[1],-v[2]/v[3]))([sum(T[t][k] for t in q) for k in range(4)])
        ts=sorted(T); rng=random.Random(1); b=sorted(be(rng.choices(ts,k=len(ts))) for _ in range(2000))
        v=boot(Q,lambda s:cond(s,a,True)[0])   # perfect failure foresight + this fixed action, per checkpoint
        print('  %-9s if fails %s | if succeeds %s | break-even %.0f%% [%.0f, %.0f] | foresight+fixed %s'%(a,f(g),f(c),100*be(ts),100*b[50],100*b[1949],f(v)))
    def best(s,ks=None):
        A={k:v for k,v in s['a'].items() if ks is None or k[0] in ks}; c=A[('cont',0)]; G=0
        for i in (0,1):
            m=max(v[i] for v in A.values()); top=[v for v in A.values() if v[i]==m]
            G+=0 if c[i]==m else sum(v[1-i] for v in top)/len(top)-c[1-i]
        return G/2
    def naive(s): return max((v[0]+v[1])/2 for v in s['a'].values())-sum(s['a'][('cont',0)])/2
    print('   best cross',f(boot(Q,best)),'| best naive',f(boot(Q,naive)),'| cont fail rate %.1f'%(100*boot(Q,lambda s:1-sum(s['m']['cont'])/2)[0]))
    def frac(s): # selected alternative (run i) and share of states selected; success of selected in other run
        return sum(max(v[i] for v in s['a'].values())>s['a'][('cont',0)][i] for i in (0,1))/2
    print('   share where some action beats continue in one run %.1f%%; repeat gain given selected %s'%(100*boot(Q,frac)[0],f(boot(Q,best,frac))))
# leave-one-task-out rules without the task, all states
keys={'global':lambda s:0,'trigger':lambda s:s['trig'],'suite kind (perturbation)':lambda s:s['suite'].split('_')[-1],'perturbation x trigger':lambda s:(s['suite'].split('_')[-1],s['trig']),'step60':lambda s:s['step']==60,'suite family x pert':lambda s:s['suite']}
val=lambda s,a:0 if a=='cont' or a not in s['m'] else (sum(s['m'][a])-sum(s['m']['cont']))/2
for nm,Q in (('all40',S),('train32',[s for s in S if s['t'] not in HO])) if LP else ():
    for kn,k in keys.items():
        tab=collections.defaultdict(lambda:collections.defaultdict(float)); tt=collections.defaultdict(lambda:collections.defaultdict(float))
        for s in Q:
            for a in ARMS: tab[k(s)][a]+=s['w']*val(s,a); tt[(s['t'],k(s))][a]+=s['w']*val(s,a)
        def dec(s):
            d={a:tab[k(s)][a]-tt[(s['t'],k(s))][a] for a in ARMS}; a=max(d,key=d.get); return a if d[a]>1e-12 else 'cont'
        print(nm,kn,f(boot(Q,lambda s:val(s,dec(s)))),dict(collections.Counter(dec(s) for s in Q)))
if o.dump: json.dump([dict(t=s['t'],w=s['w'],trig=s['trig'],a=[[k[0],k[1],v[0],v[1]] for k,v in s['a'].items()]) for s in S],open(o.dump,'w'))
