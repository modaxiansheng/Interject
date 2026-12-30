"""Exercise a 30-episode synthetic unit, its resume guards and the portable raw exporter.

No assets or model needed. These fixtures are constructed in a temporary directory
and never enter the published results.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
rt = root / 'robotwin'
query = rt / 'query_timing'
sys.path.insert(0, str(query))
from controller import QueryController


def write_records(path, items):
    path.write_text(''.join(json.dumps(item) + '\n' for item in items))


def test_launcher():
    with tempfile.TemporaryDirectory(prefix='query_test_') as tmp:
        d = Path(tmp)
        env = dict(os.environ, RT_RUNS=tmp, RT_WORK=tmp, INTERJECT_RUNS=tmp,
                   INTERJECT_DATA=tmp, INTERJECT_ROOT=str(root), PY_SUP=sys.executable,
                   RT_POLICY_NAME='lingbot-vla-4b-posttrain-robotwin', PY_NODE=sys.executable,
                   PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        env.pop('CL_RES_TSV', None)
        os.environ.update(env)
        import q_node as node
        cmd = ['bash', str(query / 'run.sh')]
        assert '600 units, 6000 episodes, 2000 paired starts' in subprocess.check_output(
            cmd+['--plan'], env=env, text=True)
        task = 'put_object_cabinet'
        args = ['--task', task, '--condition', 'clean', '--block', '0']
        assert '3 units, 30 episodes, 10 paired starts' in subprocess.check_output(
            cmd+['--plan']+args, env=env, text=True)
        base = d/'query_timing'
        w = node.Clock(0, base, task, 'clean', 0)
        assert len(w.units) == 3 and sum(map(w.ready, w.units)) == 1
        cache = base/'cache'/f'plain.0.clean.{task}.jsonl'
        write_records(cache, [dict(key=f'{task}|demo_clean|{200000+i}',ok=True) for i in range(10)])
        hashes = {k:sha256((rt/'closed_loop'/k).read_bytes()).hexdigest()[:16]
                  for k in ('cl_vpg_rt.py','gate_vpg.py')}
        for arm in ('plain', 'first', 'reserve'):
            u = (arm, 0, 'clean', task)
            assert w.ready(u)
            identity = w.ident[arm, 0]
            if arm != 'plain':
                assert identity['plain_ident'] == w.ident['plain',0]['ident_sha']
            rows, trace = [], []
            for i,flag in enumerate([0,100,150,200,250,300,350,400,550,600]):
                seed = 200000+i
                ticks, calls, resets = [], [], []
                detector = None if arm == 'plain' else QueryController(arm,700)
                for j in range(50,601,50):
                    hit = j == flag
                    e = detector.observe(j, 0.0 if hit else 2.0, 0.0, False) if detector else None
                    if j<100:
                        continue
                    ticks.append([j,int(hit),int(bool(e and e.query)), '0123456789abcdef'])
                    if e and e.query:
                        choice = dict(action='retry' if hit else 'continue')
                        if hit:
                            resets.append(dict(arm='retry',step=j,prim=dict(charged_steps=5)))
                        calls.append(dict(task=task,config='clean',seed=seed,step=j,
                                          trigger='grid' if j%100==0 else 'stall', stalled=hit,
                                          scores=dict(rule='stall_retry_det',query=len(calls)),
                                          action=choice,raw_action=choice,
                                          intervention=resets[0] if hit else None,
                                          menu=[json.dumps(dict(action=a)) for a in ('continue','retry')]))
                    if detector and not detector.monitoring:
                        break
                audit = dict(seed=seed,group=arm,block=0,eligible=ticks,used=len(calls),stalls=len(resets))
                rows.append(dict(task=task,config='clean',label=arm,idx=i,seed=seed,st_seed=200000,
                                 ident_sha=identity['ident_sha'],identity=identity,arm=identity['arm'],
                                 paired=arm!='plain',sup_arms=None if arm=='plain' else 'cont,retry',
                                 n_calls=14,n_target=10,split='test_unseen',smoke=False,render='chunk',
                                 steps=700,cap=700,n_queries=len(calls),n_interv=len(resets),
                                 max_queries=3,max_interv=1,queries=calls,interventions=resets,
                                 prim_charged=len(resets)*5,clock_audit=audit,instruction='fixture',
                                 digest='example',success=False,t_policy=1,t_rollout=1,rollout_error=False,
                                 code_sha=hashes,render_guard=dict(name='nan_origin_miss',
                                 shader_sha='565c8989a8e28716',official_shader_sha='19f4f8cdd31ce35f')))
                trace.extend(calls)
            path = Path(w.out(u))
            write_records(path,rows)
            write_records(path.with_suffix('.queries.jsonl'),trace)
            state, report = w.finish(u,0,'WORKER_END',False)
            assert state == 'done'
            (base/'done'/f'{w.name(u)}.json').write_text(json.dumps(dict(report,unit=u)))
            assert w.done(u)
        parsed = json.loads(subprocess.check_output(cmd+['--check']+args,env=env))
        assert len(parsed['starts']) == 10 and len(parsed['expert']) == 1
        z = parsed['starts'][6]
        assert z['first']['reset'] == 0 and z['reserve']['reset'] == 350
        assert z['first']['queries'] == [100,200,300] and z['reserve']['queries'] == [100,200,350]
        # The completion marker must no longer validate after a row changes.
        path.write_text(path.read_text()+' \n')
        assert subprocess.run(cmd+['--check']+args,env=env,capture_output=True).returncode
        print('Synthetic launcher, schedule, pairing and corruption tests passed.')


if __name__ == '__main__':
    test_launcher()
