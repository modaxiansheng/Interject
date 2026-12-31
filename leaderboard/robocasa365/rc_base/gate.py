"""Interject for the Human300 learning track. No external task or cross-episode state."""
import json

def motion_event(step,last,delta48,delta96,base48,base96,switches):
    if step<96 or step-last<96: return None
    if max(delta48,base48)<1.5 and max(delta96,base96)<3.0: return 'still'
    if switches>=2 and delta96<4.0 and base96<2.0: return 'repeat'
    return None

def questions(goal):
    stem=('A robot is executing this instruction: '+json.dumps(goal)+
          '. Images 1 and 2 show the same scene about 96 control steps apart. '
          'Image 3 is the current wrist view. Look at the fingers and the object named in the instruction. '
          'Which account of the CURRENT attempt best fits all three images? ')
    good='Still productive or unclear. Includes holding something, placing, touching a control, carrying or finishing.'
    bad='Clear missed contact. Both fingers are empty and the robot is stuck at or away from the intended object.'
    return [stem+'A. '+one+' B. '+two+' Answer with just A or B.' for one,two in ((good,bad),(bad,good))]

def decide(event,votes,width,closed):
    # The controller cannot release a possible occupied grasp.
    if event not in ('still','repeat') or votes!=('B','A'):return 'continue'
    if closed and width>0.012:return 'continue'
    return 'retry'

def guard(signals):
    return motion_event(**signals)

