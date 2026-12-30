"""RoboCasa decision functions. Terminal outcomes enter only the fixed calibration table."""
import json,math
def keys(t,o):
 p=o['progress'];g=o['gripper'];phase=int(4*p['step']/p['cap'])
 return [t, 'grip:%d/%d'%(g['closed'],phase), 'switch:%d'%min(4,p['n_gripper_switch']),'gap:%d/%d'%(g['closed'],int(g['width']*100)//2)]
def calibrate(rows):
 from collections import defaultdict
 h=defaultdict(list);u=defaultdict(list)
 for t,c,seed,s,y,x,q in rows:
  if y and not q:u[t].append(s)
  if not q:continue
  for k in keys(t,q):h[k].append(y-x)
 return dict(hist={k:[sum(v),len(v)]for k,v in h.items()},time={t:sorted(v)[math.ceil(len(v)*.75)-1]for t,v in u.items()if len(v)>=5})
def score(t,o,ref):
 def value(k,ridge):
  y,n=ref['hist'].get(k,[0,0]);return y/(n+ridge)
 k=keys(t,o)
 return round(value(k[0],25)+.6*value(k[1],40)+.3*value(k[2],40)+.3*value(k[3],40),6)
def decide(st,late,risk,v):
 if st and risk>=.04:return 'retry'
 if v=='keep':return 'continue'
 if st and risk>=.007 and v!='keep':return 'retry'
 if v=='miss' and st and risk>=-.015:return 'retry'
 if v=='miss' and (st or late):return 'subgoal'
 return 'continue'
def questions(instr):
 stem='Kitchen robot. Goal: '+json.dumps(instr)+'. First two images: the same external camera earlier and now. Last: current wrist camera. '
 a='Productive contact: the hand is manipulating the right object, or has already made useful progress and is still moving it.'
 b='A miss: the hand is empty off target, trapped, or repeating the same failed motion without moving its target.'
 def prompt(i,j):return stem+'Track the target relative to the fingers. Which description fits now? A. '+i+' B. '+j+' Respond with A or B only.'
 return [prompt(a,b),prompt(b,a),stem+'Give the robot only the next needed manipulation. Keep the original goal. Name its object and destination if visible. One short imperative, under twelve words.']
def votes(f,g):return {('A','B'):'keep',('B','A'):'miss'}.get((f,g),'uncertain')
