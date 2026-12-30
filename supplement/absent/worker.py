import hashlib, json, os, re, sys
R = os.path.dirname(os.path.abspath(__file__)); P = os.environ.get("LP_ROOT") or os.path.dirname(os.path.dirname(R)); V = os.path.join(P, "uni_v1", "vpg_cl_c1224")
CL_SHA = "c9301e23d2e08206b125915228990a54381d37f5a857dd30d49b0f544b00acab"; ARM = os.environ["LP_ARM"]; VERSION = "ij_vision29"; ACTIONS = ("retry", "pregrasp"); CONT = {"action": "continue"}
KNOBS = {"ck": 60, "timing": "adaptive", "min_left": 80, "max_queries": 3, "max_interventions": 1, "predz": 0.08}          # the pilot's values
LOCALISER = {"model": "Qwen3.5-4B", "prompt_version": "vpg_prompt_v1"}                                                     # the pilot's localiser
KEY = re.compile(r"libero_(10|goal|object|spatial)_(lan|object|swap|task)\|\d")


def fsha(p):
    with open(p, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def load_table(path):
    def once(kv):
        if len({k for k, _ in kv}) != len(kv): raise SystemExit("REFUSE: a key appears twice in the table")
        return dict(kv)
    try:
        with open(path) as f: T = json.load(f, object_pairs_hook=once)
    except (OSError, ValueError) as e: raise SystemExit("REFUSE: table %r: %r" % (path, e))
    if not isinstance(T, dict): raise SystemExit("REFUSE: the table is not an object")
    for k, v in T.items():
        if not KEY.fullmatch(k) or not isinstance(v, dict) or v.get("action") not in ACTIONS or set(v) - {"action", "effect", "rollouts"}: raise SystemExit("REFUSE: bad table entry %r: %r" % (k, v))
    return T


def needs_localiser(k, entry): return k == 0 and entry == "pregrasp"


def decide(k, entry, vpg):
    """k = 0, 1, 2: number of the query in the episode; entry = "retry" | "pregrasp" | None; vpg = localiser record.  Returns (action, outcome or None for a later query)."""
    if k: return dict(CONT), None
    if entry is None: return dict(CONT), "no_entry"
    if entry == "retry": return {"action": "retry"}, "retry"
    if entry != "pregrasp" or not isinstance(vpg, dict) or "listed" not in vpg or vpg.get("why") == "loc_server_error": raise RuntimeError("no usable localiser record for entry %r" % entry)
    return ({"action": "pregrasp", "object": vpg["phrase"]}, "pregrasp") if vpg["listed"] is True else (dict(CONT), "no_target")


def visual(files,prompt,long=False):
    import socket,json
    with socket.create_connection(('127.0.0.1',47861),timeout=360) as c:
        c.sendall(json.dumps({'files':files,'prompt':prompt,'long':long}).encode()+b'\n')
        r=json.loads(c.makefile('rb').readline())
        if 'error' in r:raise RuntimeError(r)
        return dict(r,prompt=prompt)

def install():
    """Import cl_vpg and put the table in the place of proposer + supervisor.  Returns (cl_vpg module, state of the running episode)."""
    f = os.path.join(V, "cl_vpg.py")
    if not os.path.exists(f) or fsha(f) != CL_SHA: raise SystemExit("REFUSE: uni_v1/vpg_cl_c1224/cl_vpg.py is not the pilot's file")
    if not os.environ.get("TABLE_FILE"): raise SystemExit("REFUSE: TABLE_FILE is not set")
    T = load_table(os.environ["TABLE_FILE"]); TS = fsha(os.path.join(R,'task.json') if ARM=='taskonly' else os.environ['TABLE_FILE']); ME = fsha(os.path.abspath(__file__)); sys.path.insert(0, V)
    import cl_vpg as CL
    SC, VC = CL.SC, CL.VC; EP = {}
    _rec, _flat, _check, _loc, _server = CL.make_rec, VC.flat_identity, CL.check_args, VC.vpg_candidate, SC.ask_server

    class Rec(dict):
        """Result record; when cl_vpg fills in the interventions, name their source and add the summary fields."""
        def update(self, *x, **kw):
            dict.update(self, *x, **kw)
            if "interventions" not in kw: return
            for i in self["interventions"]: i["source"] = ARM
            d = next((i for i in self["interventions"] if i.get("executed") not in (None, "continue")), None)
            dict.update(self, intervention_step=d and d["step"], intervention_action=d and d["decision"], table_outcome=None if self.get("program_error") else EP["out"] or "no_query")

    priors=json.load(open(os.path.join(R,'hist.json')))
    from pathlib import Path
    import shutil
    folder=Path(os.environ["BANK"])
    task_table=json.load(open(os.path.join(R,'task.json')))
    pairs=json.loads((folder/'windows.json').read_text()) if ARM in ('actual','shuffle','absent') else {}
    def make_rec(a, r, cond, weights, sup_info):
        EP.clear(); EP.update(k=0,hist=priors["%s|%d"%(r["suite"],int(r["task"]))], shift=r["suite"].endswith(("_task","_swap")), entry=(T.get("%s|%d" % (r["suite"], int(r["task"]))) or {}).get("action"), out=None, vpg=None)
        EP['uid']=r['id']
        if ARM=='taskonly':
            EP['entry']=(task_table.get(r['suite'].rsplit('_',1)[0]+'|'+str(int(r['task']))) or {}).get('action')
            EP['hist']=None
        rec = Rec(_rec(a, r, cond, weights, sup_info))
        dict.update(rec, arm=ARM, table_code_sha256=ME, table_sha256=TS, table_entry=EP["entry"], camera_only_inputs=VC.CAMERA_ONLY if ARM in ("actual","shuffle") or EP["entry"] == "pregrasp" else ["step counters / step cap", "end-effector position history (query times)"],
                    supervisor=dict({k: getattr(a, k) for k in KNOBS}, policy=ARM, language_model="Qwen3.5-4B visual gate" if ARM in ("actual","shuffle") else "optional localiser", vpg_port=a.vpg_port))
        return rec

    orig_timer=CL.QueryTimer.check
    def timer(self,*args,**kwargs):
        qt=orig_timer(self,*args,**kwargs)
        if qt:EP["stalled"]=bool(qt["stalled"])
        return qt
    CL.QueryTimer.check=timer

    def candidates(a,instr,ob,orc,seed):
        k=EP["k"];stall=EP['stalled'];entry=EP['entry'];hist=EP['hist']
        p=ob['progress'];closed=ob['gripper']['closed']
        risk=hist is not None and hist['y']<=2; v=None; pick=None; cue=''
        uid=EP['uid']
        EP['saved']=None;EP['matched']=False;EP['donor']=None
        if ARM=='reference':
            dest=folder/'bank'/hashlib.sha256(uid.encode()).hexdigest()
            dest.mkdir(exist_ok=True,parents=True)
            row=dict(step=int(p['step']))
            for n,key in [('ext','main'),('wrist','wrist')]:
                src=a._imgs[key];target=dest/(str(k)+'_'+n+'.png')
                shutil.copyfile(src,target)
                row[n]=[str(target),fsha(src)]
            EP['saved']=row
        elif ARM in ('lookup','taskonly'):
            pick=entry if k==0 else None
        elif ARM in ('actual','shuffle','absent'):
            if entry=='pregrasp' and hist['q']>0 and k==0 and EP['shift']:
                pick=entry
            elif (k==0 and risk) or (stall and hist['y']<=4) or (k>0 and risk and p['step']>=hist['end']):
                positive=entry=='pregrasp' and EP['shift']
                label='uncertain'
                w=pairs[uid].get(str(k))
                EP['matched']=bool(w)
                if ARM!='absent' and w:
                    if ARM=='actual':
                        imgs=([EP['last']] if k else [])+[a._imgs['main'],a._imgs['wrist']]
                        EP['donor']=uid
                    else:
                        assert w['donor']!=uid
                        EP['donor']=w['donor']
                        imgs=[fn for fn,h in w['files']]
                        assert all(fsha(fn)==h for fn,h in w['files'])
                    assert len(imgs)==2+int(k>0)
                    stem=('Robot goal: '+json.dumps(instr)+'. '+('Previous external, current external and current wrist views. ' if k else 'Current external and wrist views. ')+
                        'Last command: '+('closed' if closed else 'open')+'. Follow the object described in the instruction, even when a distractor sits in its usual place. ')
                    good='The hand is grasping the requested object or making useful contact with it, or has reached the goal.'
                    bad='The hand is empty, is reaching towards the wrong object, or has missed the requested object.'
                    def query(x,y):return visual(imgs,stem+'Which account is better supported? A. '+x+' B. '+y+' Reply A or B only.')
                    f=query(good,bad);g=query(bad,good)
                    votes=f['choice']+g['choice'];label={'AB':'keep','BA':'miss'}.get(votes,'uncertain')
                    v=dict(choice=label,votes=votes,seconds=f['seconds']+g['seconds'],images=len(imgs))
                    v['input_sha']=[fsha(fn) for fn in imgs]
                if not (label=='keep' and closed) and (risk or positive or label=='miss'):
                    pick='pregrasp'
        else:raise RuntimeError(ARM)
        EP.update(pick=pick,visual=v,vpg=None,cue=cue,last=a._imgs['main'])
        return ({}, [], {"requested": "none", "n_fallback": 0}), []
    def localiser(*x, **kw):
        if EP['pick']!='pregrasp':return {"why":"not called","phrase":None,"target":None,"listed":False},[]
        EP["vpg"], errs = _loc(*x, **kw)
        return EP["vpg"],errs
    def ask(a,q,want_sha=None):
        k=EP['k'];EP['k']+=1;v=EP['visual']
        if EP['pick']=='subgoal':act,out={'action':'subgoal','instruction':EP['cue']},'subgoal'
        else:
            act,out=decide(0,EP['pick'],EP['vpg'])
            if out=='no_target' and EP['cue']:
                act,out={'action':'subgoal','instruction':EP['cue']},'subgoal'
        EP['out']=out
        return {'action':act,'raw':dict(saved=EP['saved'],matched=EP['matched'],donor=EP['donor'],query_index=k,prior=EP['entry'],pick=EP['pick'],visual=v,outcome=out,hist=EP['hist']),
                'gate':VERSION,'score_mode':'label' if v else 'none','vis_mode':'image' if v else 'none','n_images':v['images']if v else 0}, []

    def ask_server(port, q, timeout=120.0):
        """The only door to a server.  -1 is the place of the supervisor's port."""
        if port == -1 and q.get("mode") == "ping": return {"ok": True, "table": TS, "adapter": None, "adapter_sha256": "none", "server_id": "none"}
        if port == -1 or q.get("mode") not in ("ping", "locate"): raise RuntimeError("the table arm must not ask %r" % q.get("mode"))
        return _server(port, q, timeout=timeout)

    def check_args(a):
        if a.policy != "supervisor" or a.sup_port or a.cand_port: raise SystemExit("REFUSE: the table arm takes --policy supervisor (the query loop) and only the localiser port")
        a.sup_port = -1; _check(a); bad = {k: getattr(a, k) for k, v in KNOBS.items() if getattr(a, k) != v}
        if bad: raise SystemExit("REFUSE: not the pilot's settings: %s" % bad)

    def identity(a, wsha, si, li):
        loc = {k: li.get(k) for k in LOCALISER}
        if loc != LOCALISER: raise SystemExit("REFUSE: another localiser: %s" % loc)
        return {"variant": "ij_vision29", "policy": ARM, "jobs_sha256": a.jobs_sha256, "vla_weights_sha256": wsha, "env_code": VC.code_sha(VC.ENV_FILES), "loc_code": VC.code_sha(VC.SUP_FILES), "localiser": loc,
                "knobs": dict({k: getattr(a, k) for k in KNOBS}, render_guard=os.environ.get("VCL_RENDER_GUARD", "1")), "table": {"sha256": TS, "code_sha256": ME, "version": VERSION}}

    CL.make_rec, CL.candidates_with_retry, CL.ask_supervisor, CL.check_args = make_rec, candidates, ask, check_args
    CL.adapter_sha256 = lambda ad: "none"; CL.cond_name = lambda a, sup_info=None: ARM; SC.ask_server = ask_server
    VC.vpg_candidate, VC.build_identity, VC.check_server = localiser, identity, lambda a, i: None
    VC.flat_identity = lambda d: dict(_flat(d), table_sha256=TS, table_code_sha256=ME)                                      # resume refuses another table or another wrapper
    print("TABLE_ARM table %s entries %d code %s" % (TS, len(T), ME), flush=True); return CL, EP


def selftest():
    import tempfile
    ok = {"listed": True, "phrase": "Red  mug", "target": {"xy": [0, 0]}}; no = {"listed": False, "phrase": "red mug", "target": None, "why": "no_box"}
    for k, e, v, want in ((0, None, None, (CONT, "no_entry")), (0, "retry", None, ({"action": "retry"}, "retry")), (0, "pregrasp", ok, ({"action": "pregrasp", "object": "Red  mug"}, "pregrasp")), (0, "pregrasp", no, (CONT, "no_target")),
                          (1, "retry", None, (CONT, None)), (1, "pregrasp", ok, (CONT, None)), (2, "pregrasp", None, (CONT, None))): assert decide(k, e, v) == want, (k, e, v)
    assert [needs_localiser(k, e) for k in (0, 1, 2) for e in ("pregrasp", "retry", None)] == [True] + [False] * 8
    for e, v in (("pregrasp", None), ("pregrasp", {"why": "loc_server_error", "listed": False}), ("rephrase", ok)):
        try: decide(0, e, v); raise SystemExit("should raise")
        except RuntimeError: pass
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.json"); K = '{"libero_10_lan|3": {"action": %s}}'
        for s, good in (("{}", 1), (K % '"retry", "effect": 0.1, "rollouts": 2', 1), (K % '"pregrasp"', 1), (K % '"rephrase"', 0), ('{"libero_10|3": {"action": "retry"}}', 0), ("[]", 0), ("{", 0), (K % '"retry", "x": 1', 0),
                        ('{"libero_10_lan|3": {"action": "retry"}, "libero_10_lan|3": {"action": "pregrasp"}}', 0)):
            with open(f, "w") as h: h.write(s)
            try: load_table(f); r = 1
            except SystemExit: r = 0
            assert r == good, s
    print("table_cl selftest PASS")


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "selftest": selftest()
    elif c == "run": install()[0].main()
    else: raise SystemExit(__doc__)
