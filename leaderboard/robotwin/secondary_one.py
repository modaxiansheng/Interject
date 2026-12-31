"""Run the pinned rollout code. Only one documented camera-timeout key may use the guard."""
from pathlib import Path as P
import sys,os,signal,faulthandler,json
if not __debug__:raise RuntimeError('Assertions required')
extra=sys.argv[3:];sys.argv=sys.argv[:3]
import rollouts as r
assert r.phase=='rank' and r.arm=='interject'
if extra:
    assert len(extra)==2
    i,num=map(int,extra)
    assert [i,num] in r.tasks
    check=json.loads((r.RUN/('probe_ok_'+os.environ['RUN_LABEL']+'.json')).read_bytes())
    assert check['manifest']==r.pin and check['matches']==4
    assert [i,num]==[66,42]
    import secondary_guard as rt_guard
    shader,standard=rt_guard.install()
    assert [shader,standard]==check['shader']
    r.tasks=[[i,num]]
    print('GUARDED_INPUT',i,num,shader,standard,flush=True)
else:
    print('STANDARD_INPUTS',flush=True)
faulthandler.register(signal.SIGUSR1,all_threads=True,chain=False)
print('STACK_READY',flush=True)
r.main()

