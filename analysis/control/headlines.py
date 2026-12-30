"""Render key estimates from numerical outputs following successful verification."""
from pathlib import Path
import json
p=Path(__file__).resolve().parents[1]
def rows():
    data=lambda name:json.loads((p/'evidence'/(name+'_results.json')).read_text())
    def iv(x,w=1):
        a,b,c=x[:3]
        assert b<=a<=c
        return f'{w*a:+.2f} [{w*b:.2f}, {w*c:.2f}]'
    def row(*items):return '| '+' | '.join(str(v) for v in items)+' |'
    benches=dict(LP='LIBERO-PRO',RC='RoboCasa365',RT='RoboTwin 2.0')
    yield '# Interject numerical results'
    yield ''
    yield 'Changes are in percentage points with 95% task intervals unless a column is a count or rate. Each benchmark is evaluated separately. Results below are computed from the released aggregates.'
    yield ''
    yield '## Credit for a reset at a restored checkpoint'
    yield ''
    yield 'One continuation selects likely failures. Compare the reset against a second continuation under the same deadline. Break-even precision assumes the measured conditional gains and costs remain fixed. The shift is the adjusted precision minus the raw precision.'
    yield ''
    yield row('Benchmark','Checkpoints','Raw recovery','Recovery on continuing','Net gain','Precision shift')
    yield '|---|---:|---:|---:|---:|---:|'
    for b,t in benches.items():
        x=(data('replay_rt') if b=='RT' else data('reuse')[b])['retry']
        assert abs(x['raw_g'][0]-x['artifact_gain'][0]-x['g'][0])<.00002
        yield row(t,x['n'],f"{x['raw_g'][0]:.2f}%",f"{x['artifact_gain'][0]:.2f}%",iv(x['g']),iv(x['change']))
    yield ''
    yield 'For this table all intervals use 20,000 paired task resamples. The initial full-action estimates used 2,000 draws. For the RoboCasa365 reset, the original interval is '+str(data('original_rates')['RC']['retry']['gain'][1:])+'. See original_rates_results.json for all seven rows.'
    yield ''
    yield '## Picking a required correction at the first offline opportunity'
    yield ''
    yield 'The first two comparisons change how actions are ranked. The last holds the original sequence-based choice fixed and changes the reference to continuing.'
    yield ''
    yield row('Benchmark','Log ratio vs. base','Both per token','Log ratio vs. continuing')
    yield '|---|---:|---:|---:|'
    for b,t in benches.items():
        x=data('choice')[b+'_image']
        l=data('length')[b+'_image']['effects']
        yield row(t,iv(x['paired']['ratio_minus_base']),iv(l['nr_minus_nb']),iv(x['effects']['ratio']))
    yield ''
    yield '## Fixed supervisor on fresh LIBERO-PRO starts'
    yield ''
    yield row('Tasks','Starts','Plain','Qwen','Up','Down','Change')
    yield '|---|---:|---:|---:|---:|---:|---:|'
    v=data('transfer')
    for g,x in [('known','Familiar'),('new','Held out')]:
        n,a,b,u,d,net=data('dispatch')[g]['changes']['all']
        vals=v[g+'_sup_minus_plain']
        assert u-d==b-a==net and abs(vals[0]-100*net/n)<1e-8
        yield row(x,n,a,b,u,d,iv(vals))
    yield ''
    yield 'Familiar minus held-out change (Welch interval over tasks) is '+iv(v['D'])+'. The advantage over a task-variant lookup on familiar tasks is '+iv(v['known_sup_minus_table'])+'.'
    yield ''
    g=data('familiarity')['G']
    yield 'A separate test holds 186 offline rollouts fixed. The advantage of including the evaluated task in training is '+iv([g['value'],*g['task_interval']],100)+'.'
    yield ''
    yield '## Two distinct training comparisons'
    yield ''
    yield '- Adding a simulator object list to the original prompt, on 32 development tasks, changes offline success by '+iv(data('object')['all']['difference'],100)+'.'
    yield '- At equal simulation budget, comparing training recipe B with A across five folds changes offline success by '+iv(data('signal')['main']['diffs']['BR-AR']['gain@tau*'],100)+'.'
    yield ''
    yield '## First-stall rule against a fresh ordinary run'
    yield ''
    yield 'These are full episodes. A program attempts one reset at the first check with the stall flag. The separately calibrated image supervisors always continue, making their reference the new plain run. The fixed supervisor in the previous section uses different calibration.'
    yield ''
    yield row('Benchmark','Starts','Plain','Stall','Resets','Up','Down','Change')
    yield '|---|---:|---:|---:|---:|---:|---:|'
    for k,b in enumerate(benches):
        if not (p/'evidence'/('paired_'+b+'_results.json')).is_file():continue
        q=data('paired_'+b)
        z=q['fresh_to_'+['stall_retry','stall_retry_any','stall'][k]]
        a=z['all']
        assert q['comparisons']['same_as_plain']==['sup','base_logp']
        yield row(benches[b],a['N'],a['base'],a['arm'],z['changed_policy']['N'],a['gained'],a['lost'],iv(z['effect_pp']))
    yield ''
    yield 'On LIBERO-PRO the change for the first-stall rule against resetting at step 60 is '+iv(data('paired_LP')['comparisons']['stall_minus_fixed']['pp'])+'. This contrast changes both timing and frequency.'
    yield ''
    yield '## When the three checks run out'
    yield ''
    yield 'Post hoc. These fresh plain runs failed and the paired rule never reset. Counts in the four middle columns distinguish how many checks the rule actually logged. The final two columns consider starts with three checks.'
    yield ''
    yield row('Benchmark','Unreached','0','1','2','3','Third by midpoint','Reached episode limit')
    yield '|---|---:|---:|---:|---:|---:|---:|---:|'
    for b,t in benches.items():
        x=data('budget_'+b)
        z=x['unreached']
        arm=dict(LP='stall_retry',RC='stall_retry_any',RT='stall')[b]
        assert z['starts']==data('reach_'+b)[arm]['fresh_failures_unreached']
        assert x['checks']==data('trace_'+b)[arm]['queries']
        yield row(t,z['starts'],*z['checks'],z['third_by_midpoint'],z['full_after_third'])
    x=data('budget_RT')
    t=x['bottle']
    yield ''
    yield f"On the bottle task all {t['missed']} unreached starts run to the limit. Their final check leaves {t['unexamined_steps']:,} steps without a further check."
    yield ''
    yield f"On RoboTwin the last held-out check is at step {x['last']}. The table below describes **different tasks** used to develop the method. It cannot predict what moving a check would do. The time split uses the same absolute step across tasks. Each weight share is within a flag category."
    yield ''
    yield row('Development flag','Steps','Tasks','Checkpoints','Weight','Reset minus continue (points)')
    yield '|---|---|---:|---:|---:|---:|'
    for name,z in x['branches'].items():
        for k,portion in z.items():
            window=('up to ' if k=='through_last' else 'after ')+str(x['last'])
            yield row(name,window,portion['tasks'],portion['checks'],f"{portion['weight_pct']:.1f}%",f"{portion['difference']:+.2f}")
    yield ''
    yield '## Reserving one query on the same RoboTwin development trajectories'
    yield ''
    u=data('window')
    v=u['counts']
    early=u['early']
    extra=u['extra']
    yield f"Of {v['rollouts']:,} plain rollouts, {v['flags']} have a candidate with a stall. The first three candidates reach {early['trajectories']} of these first stalls. Reserving the last query reaches {extra['trajectories']} more, using the same cap of three. The latter design keeps screening motion after passing two candidates. On these paths, eligible motion screens rise from {v['ordinary_screens']:,} to {v['reserve_screens']:,} while formal checks fall from {v['ordinary_queries']:,} to {v['reserve_queries']:,}. These counts describe a replay of the schedule."
    yield ''
    yield row('First flag','Rollouts','Sampled','Tasks sampled','Continue','Reset','Task signs (+/=/-)')
    yield '|---|---:|---:|---:|---:|---:|---:|'
    for name,t in [('Within original budget',early),('Newly covered',extra)]:
        ci,ri,n=t['branch_counts']
        yield row(name,t['trajectories'],t['with_branches'],t['matched_tasks'],f"{ci}/{n}",f"{ri}/{n}",'/'.join(map(str,t['task_signs'])))
    yield ''
    yield 'Both actions use two branch trials at each sampled first flag. These are unweighted counts. The two repeats share a state. This exploratory replay informed the separate fresh-start study below.'
    if (p/'evidence/independent_results.json').exists():
        u=data('independent')
        a=u['all']
        yield ''
        yield '## Independent test of reserving a query on fresh starts'
        yield ''
        yield 'These are 2,000 new matched starts on the same ten RoboTwin tasks, with three full executions per start. The previous rollouts were used to design the schedules. All 2,000 new starts count in each contrast.'
        yield ''
        yield row('Comparison','Up','Down','Unchanged','Difference in success (points)')
        yield '|---|---:|---:|---:|---:|'
        for k,t in [('reserve_minus_first','Reserve minus First-three (primary)'),('first_minus_plain','First-three minus Plain'),('reserve_minus_plain','Reserve minus Plain')]:
            z=a[k]
            yield row(t,z['up'],z['down'],z['ties'],iv(z['interval']))
        yield ''
        x=a['reserve_minus_first']
        yield f"The primary interval is a paired Student interval on 9 degrees of freedom. The exact task sign-swap gives p = {x['p_swap']:.5g}. An episode-level exact McNemar test gives p = {x['p_episode']:.5g} if pairs are independent."
        yield ''
        yield row('Program','Successes','Resets','Queries','Eligible motion tests','Plain failures reached')
        yield '|---|---:|---:|---:|---:|---:|'
        for k,name in [('first','First-three'),('reserve','Reserve')]:
            z=a['clocks'][k]
            yield row(name,z['success'],z['attempts'],z['queries'],z['screens'],z['reached'])
        yield ''
        yield 'The following groups use the first eligible flag on each passive plain trajectory, recorded without intervention. Each contribution has the full denominator.'
        yield ''
        yield row('Passive first flag','Starts','Reserve wins','Reserve losses','Contribution (points)')
        yield '|---|---:|---:|---:|---:|'
        for k,name in [('early','Through step 300'),('late','Later'),('no_flag','Absent')]:
            z=u['phase'][k]
            w=z['reserve_minus_first']
            yield row(name,w['n'],w['up'],w['down'],f"{z['net_contribution']:+.2f}")
        if (p/'evidence/path_clock_results.json').exists():
            v=data('path_clock')
            yield ''
            yield f"On passive paths the deployed scheduler and a direct formula agree in all {v['distinct_prefixes']:,} possible combinations of horizon, prefix length and first stall. Reserve saves a query on {v['paired']['save_one']} of the 2,000 recorded paths and adds {v['paired']['added_resets']} resets. Relative to these predictions, {v['paired']['any_history_difference']} starts have a different query, reset or screen count in an actual rerun."
        raw=json.loads((p/'evidence/independent_bins.json').read_text())
        yield ''
        yield '### Which decisions changed?'
        yield ''
        yield 'Post hoc breakdown of the reset at the first stall on RoboTwin. Counts show the same paired outcomes, separated by whether the reset decision changed. Each row contains 200 starts.'
        yield ''
        yield row('Task','Extra resets','Gains there','Losses there','Other gains','Other losses')
        yield '|---|---:|---:|---:|---:|---:|'
        for i,t in enumerate(raw['tasks']):
            a=[s for s in raw['starts'] if s['task']==i]
            assert len(a)==200
            changes=[(s['reserve']['reset']!=s['first']['reset'],s['reserve']['y']-s['first']['y'])for s in a]
            assert all(s['first']['reset']==0 and s['reserve']['reset']>300 for s in a if s['first']['reset']!=s['reserve']['reset'])
            split=[sum(int(m)for m,v in changes)]+[changes.count(k)for k in [(True,1),(True,-1),(False,1),(False,-1)]]
            assert split[1]+split[3]==u['task'][t]['reserve_minus_first']['up'] and split[2]+split[4]==u['task'][t]['reserve_minus_first']['down']
            yield row(t,*split)
if __name__=='__main__':
    text='\n'.join(rows())+'\n'
    (p/'RESULTS.md').write_text(text)
    print('Key estimates written to RESULTS.md')
