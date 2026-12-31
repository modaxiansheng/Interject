"""Interject. Frozen task-agnostic monitor; only local observation and command history."""
import json

def motion_event(step,last,delta48,delta96,base48,base96,switches):
    if step<96 or step-last<96:return None
    if max(delta48,base48)<1.5 and max(delta96,base96)<3.0:return 'still'
    if switches>=2 and delta96<4.0 and base96<2.0:return 'repeat'
    return None

def guard(s):
    if s['step']<96 or s['step']-s['last']<96:return None
    # Preserve queries when there is a potentially occupied grasp.
    if s['closed'] and s['width']>.012:return None
    k=motion_event(**{a:s[a] for a in ('step','last','delta48','delta96','base48','base96','switches')})
    if k:return k
    if s['base96']>=3.:return None
    if s['empty_history']>=3 and max(s['delta48'],s['delta96'])<6.:return 'pinch'
    if s['switches']>=3 and s['delta96']<9.:return 'cycle'
    return None

def questions(goal):
    stem=('A robot is executing this instruction: '+json.dumps(goal)+
          '. Images 1 and 2 show the same scene about 96 control steps apart. '
          'Image 3 is the current wrist view. Look at the fingers and the object named in the instruction. '
          'Which account of the CURRENT attempt best fits all three images? ')
    good='Still productive or unclear. Includes holding something, placing, touching a control, carrying or finishing.'
    bad='Clear missed contact. Both fingers are empty and the robot is stuck at or away from the intended object.'
    return [stem+'A. '+a+' B. '+b+' Answer with just A or B.' for a,b in ((good,bad),(bad,good))]

def reason(event,votes,width,closed,signals,prior):
    if event not in ('still','repeat','pinch','cycle'):return 'ineligible'
    if closed and width>.012:return 'grasp'
    if votes==('B','A'):return 'visual_miss'
    if votes==('A','B'):return 'visual_veto'
    # Two consecutive stationary windows, empty closures, and two indecisive votes.
    if event in ('pinch','still') and closed and width<.006 and signals.get('empty_history',0)>=6 and prior:
        p=prior[-1]
        if (signals['step']-p['step']==96 and p['event'] in ('pinch','still') and p['closed']
            and p['width']<.006 and p['reason']=='abstain' and votes in [('A','A'),('B','B')]
            and tuple(p['votes']) in [('A','A'),('B','B')]):
            return 'persistent_empty'
    return 'abstain'

def decide(event,votes,width,closed,signals=None,prior=()):
    k=reason(event,votes,width,closed,signals or {},prior)
    return 'retry' if k in ('visual_miss','persistent_empty') else 'continue'
