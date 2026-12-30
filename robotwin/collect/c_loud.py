"""Makes every service failure of a generator / closed-loop process fatal, separates GPU / renderer faults from genuine results, checks the card in use,
optional throughput counter. Only transport and error handling are wrapped; prompts, candidates, seeds and actions are untouched.
 * candidate / supervisor / localisation server: 3 failed tries -> SERVER_DEAD, exit 42.
 * policy server: ANY exception of the client's call() (also in prepare_case / trial_end, whose errors the official helpers swallow) or of
   Policy.__init__/begin/act/update/end -> exit 42. Nothing is written for the trunk / episode in progress, so a restart redoes it.
 * InfraError = GPU / renderer / memory fault. It is never turned into "this seed fails the expert check", "no plan" or "policy failed": the generator writes an error row
   (retried at the next start), the closed loop stops the worker (retried by the node)."""
import importlib, os, re, subprocess, sys, threading, time
NG = int(os.environ.get("C_NGPU", "8")); CARDS = tuple(str(i) for i in range(NG)); EXIT = 42
INFRA = re.compile(r"cuda|cudnn|cublas|nvml|\bgpu\b|out of (host |device )?memory|OutOf\w*Memory|MemoryError|bad_alloc|cannot allocate|vulkan|\bvk::|Error(DeviceLost|OutOf|Initialization|Unknown)|device.?lost|"
                   r"render|oidn|optix|\bEGL\b|Too many open files|No space left|Broken pipe|Connection(Reset|Refused|Aborted)|EOFError|InfraError", re.I)
PLAN = {"exc": 0, "infra": None, "last": None}      # planner exceptions that the simulator code swallows (it reports them as "no plan")
COUNT = {"expert_retry": 0, "expert_infra": 0, "planner_exceptions": 0}


class InfraError(RuntimeError): pass
class SupStepError(RuntimeError): pass


def is_infra(e): return isinstance(e, InfraError) or bool(INFRA.search(e if isinstance(e, str) else repr(e)))


def die(what):
    print("SERVER_DEAD %s %s -> exit %d" % (time.strftime("%F %T"), str(what)[:400], EXIT), flush=True); sys.stderr.flush(); os._exit(EXIT)


def loud_ask(fn, name):
    def ask(port, payload, timeout=600.0):
        last = None
        for i in range(3):
            try: r = fn(port, payload, timeout=max(600.0, timeout or 0))
            except (OSError, ValueError) as e: last = repr(e)
            else:
                if not isinstance(r, dict): last = "reply is not an object: %r" % (r,)
                elif not r.get("error"): return r
                else: last = "error reply: %s" % r["error"]
            time.sleep(3)
        die("%s port %s mode %s: %s" % (name, port, payload.get("mode"), last))
    return ask


# ---------------------------------------------------------------- GPU / renderer faults
def gpu_low(min_mib=int(os.environ.get("C_GPU_MIN_FREE_MIB", "1500"))):
    """True if nvidia-smi fails or this worker's card has almost no free memory (a swallowed planner exception is then a GPU fault, not a planning result)."""
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True, timeout=60)
        return o.returncode != 0 or int(o.stdout.split()[0]) < min_mib
    except Exception: return True  # noqa: BLE001


def watch_planner(cls):
    """Robot.left/right_plan_path / _plan_multi_path: note exceptions that the planner (often a child process) only returns: {"error": text} or, for a batch, a plain list of "Failure"."""
    n = 0
    for m in [m for m in dir(cls) if re.match(r"^(left|right)_plan_(multi_)?path$", m)]:
        def mk(f):
            def g(self, *a, **k):
                try: r = f(self, *a, **k)
                except Exception as e:  # noqa: BLE001
                    PLAN["exc"] += 1; PLAN["last"] = repr(e)[:200]
                    if is_infra(e): PLAN["infra"] = repr(e)[:200]
                    raise
                if isinstance(r, dict):
                    err = r.get("error")
                    if err is not None or (isinstance(r.get("status"), list) and all(s == "Failure" for s in r["status"])):
                        PLAN["exc"] += 1; PLAN["last"] = str(err)[:200] if err is not None else "batch planner exception (text swallowed)"
                        if is_infra(PLAN["last"]) or gpu_low(): PLAN["infra"] = PLAN["last"]
                return r
            return g
        setattr(cls, m, mk(getattr(cls, m))); n += 1
    return n


def guarded(fn):
    """Run a scripted motion / feasibility check; a GPU fault inside it (swallowed by the called code) is raised instead of becoming 'no plan'."""
    def g(*a, **k):
        PLAN["infra"] = None; r = fn(*a, **k); COUNT["planner_exceptions"] += PLAN["exc"]; PLAN["exc"] = 0
        errs = [PLAN["infra"]] + [x.get("error") for x in ([r] if isinstance(r, dict) else [(y or {}).get("prim") or {} for y in r if isinstance(y, dict)] if isinstance(r, tuple) else [])]
        for e in errs:
            if e and is_infra(str(e)): raise InfraError("InfraError in %s: %s" % (fn.__name__, e))
        return r
    return g


def loud_expert(old):
    """expert_check: (ok, info, why). unstable / expert_failed are results. expert_error: a GPU / renderer fault raises InfraError (never stored as 'skipped'); any other
    exception is tried once more here and is a result only if the same exception comes back. expert_failed with a planner exception inside is also tried once more."""
    def check(self, seed):
        last = None
        for i in range(2):
            PLAN.update(exc=0, infra=None, last=None); ok, info, why = old(self, seed); exc = PLAN["exc"]; COUNT["planner_exceptions"] += exc
            text = str(why or "")
            if PLAN["infra"] or (text.startswith("expert_error") and is_infra(text[len("expert_error"):])):
                COUNT["expert_infra"] += 1; print("EXPERT_INFRA seed", seed, text, PLAN["infra"], COUNT, flush=True)
                raise InfraError("InfraError in expert check: %s | %s" % (text, PLAN["infra"]))
            if ok or not (text.startswith("expert_error") or (text == "expert_failed" and exc)): return ok, info, why
            key = re.sub(r"0x[0-9a-f]+", "0x", text)
            if last == key: return ok, info, why + (" [planner_exceptions=%d]" % exc if exc else "")
            if last is not None: raise InfraError("InfraError in expert check: two different errors for one seed: %s | %s" % (last, key))
            last = key; COUNT["expert_retry"] += 1; print("EXPERT_RETRY seed", seed, text, "planner exceptions", exc, PLAN["last"], flush=True)
    return check


# ---------------------------------------------------------------- closed loop
def sup_step(fn):
    """Any exception inside a supervisor step stops the worker; it is never an episode that 'continued' or 'failed'."""
    def g(*a, **k):
        try: return fn(*a, **k)
        except InfraError: raise
        except Exception as e: raise SupStepError("supervisor step: %r" % (e,)) from e  # noqa: BLE001
    return g


def must_raise(e): return isinstance(e, (InfraError, SupStepError)) or is_infra(e)


def install(RC, RS, VA):
    RC.ask_server = loud_ask(RC.ask_server, "candidate/supervisor server"); VA.ask = loud_ask(VA.ask, "localisation server")
    for m in ("__init__", "begin", "act", "update", "end"):
        def mk(f, m):
            def g(self, *a, **k):
                try: r = f(self, *a, **k)
                except Exception as e:  # noqa: BLE001
                    die("policy server port %s in %s: %r" % (getattr(self, "port", None) or (a[0] if a else None), m, e))
                if m == "__init__" and getattr(self, "c", None) is not None:
                    call0 = self.c.call; port = self.port
                    cf = getattr(getattr(self.c, "_client", None), "config", None)      # connected once: a local server that cannot be reached again for 3 minutes is dead (default 15 min)
                    if cf is not None: object.__setattr__(cf, "max_connect_seconds", min(float(cf.max_connect_seconds), float(os.environ.get("C_WS_RECONNECT_S", "180"))))

                    def call(func_name=None, obs=None, **kw):
                        try: return call0(func_name=func_name, obs=obs, **kw)
                        except Exception as e:  # noqa: BLE001
                            die("policy server port %s call %s: %r" % (port, func_name, e))
                    self.c.call = call
                return r
            return g
        setattr(RS.Policy, m, mk(getattr(RS.Policy, m), m))
    if hasattr(RS, "RTEnv"):
        RS.RTEnv.expert_check = loud_expert(RS.RTEnv.expert_check)
        n = watch_planner(importlib.import_module("envs.robot.robot").Robot)
        if n != 4: raise SystemExit("REFUSE: planner watch found %d of 4 planner methods" % n)
        for o, names in ((VA, ("decide", "prim_vpregrasp")), (RS, ("apply_intervention",))):
            for x in names: setattr(o, x, guarded(getattr(o, x)))

    def own_gpu_check(expect, stage):      # same rule as rt_sim.own_gpu_check with the cards of this job
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], capture_output=True, text=True, timeout=60).stdout; me = str(os.getpid())
        ent = [(int(f[0]), f[2]) for f in (l.split() for l in out.splitlines()) if len(f) >= 3 and f[1] == me]
        print("gpu use by this worker (%s): %s expect compute on %s" % (stage, ent, expect), flush=True)
        if any("C" in t and c != int(expect) for c, t in ent): raise SystemExit("WRONG_GPU: %s" % ent)
        return ent
    RS.own_gpu_check = own_gpu_check
    pf = os.environ.get("C_PERF_FILE")
    if pf:
        N = [0]; old = RS._StepCounter.__call__

        def call(self, *a, **k): N[0] += 1; return old(self, *a, **k)
        RS._StepCounter.__call__ = call

        def loop():
            while True:
                with open(pf, "a") as f: f.write("%.1f %d\n" % (time.time(), N[0]))
                time.sleep(5)
        threading.Thread(target=loop, daemon=True).start()
