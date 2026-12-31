"""Interject on a single RGB/proprioceptive episode, without labels or history from other trials."""
import io,json,base64,socket,os,hashlib,time
from collections import deque
import numpy as np
from PIL import Image
VIEWS=('cam_head','cam_left_wrist','cam_right_wrist')
KEYS=('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')
def sha(buf):return hashlib.sha256(buf).hexdigest()
def act(images,q,task,prompt,noise):
    b=io.BytesIO();np.savez(b,joints=q,**dict(zip(VIEWS,images)))
    data=b.getvalue()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)as c:
        c.settimeout(600);c.connect(os.environ['EVO_SOCK'])
        c.sendall(json.dumps(dict(size=len(data),seed=int(noise),task=task,prompt=prompt)).encode()+b'\n'+data)
        reply=json.loads(c.makefile('rb').readline(65536))
    if 'error' in reply:raise RuntimeError(reply['error'])
    a=np.asarray(reply['actions'],np.float32)
    assert a.shape==(37,14) and np.isfinite(a).all()
    return a,reply['seconds']
def encode(im):
    b=io.BytesIO();p=Image.fromarray(im);p.thumbnail((384,384));p.save(b,format='PNG',compress_level=1)
    return base64.b64encode(b.getvalue()).decode()
def call(ims,prompt,long=False):
    with socket.create_connection(('127.0.0.1',47861),timeout=480)as c:
        c.sendall(json.dumps(dict(prompt=prompt,images=ims,long=long)).encode()+b'\n')
        x=json.loads(c.makefile('rb').readline(8192))
    if 'error' in x:raise RuntimeError(x['error'])
    return x
def choose(images,prompt):
    import re
    ims=[encode(x)for x in images]
    stem='Two robot arms are solving '+json.dumps(prompt)+'. Images show the workspace earlier, now and a current close-up. '
    good='Progress, relevant contact, already carrying an item, or unclear. Do not intervene.'
    miss='A clearly missed grasp. Neither hand is holding anything and a short retreat would help.'
    stuck='The robot is stalled or confused about what to do next. Restate a single unfinished subgoal.'
    responses=[]
    for sentences in [(good,miss,stuck),(stuck,good,miss)]:
        msg=stem+'Choose the description that fits best. '+' '.join(k+'. '+v for k,v in zip('ABC',sentences))+' Answer A, B or C only.'
        responses.append(call(ims,msg))
    votes=tuple(v['choice']for v in responses)
    choice={('B','C'):'backtrack',('C','A'):'cue'}.get(votes,'preserve')
    cue=''
    if choice!='preserve':
        r=call(ims,stem+'Give the next short physical robot command in plain English. Keep the original object names, roles, left/right references and goal. No extra objects. Output one command under twelve words.',True)
        responses.append(r)
        text=r['text'].split('\n')[0].strip(' ".')
        if 2<=len(text.split())<=16 and re.fullmatch("[a-zA-Z0-9 .,()'/-]+",text):cue=text
        if not cue and choice=='cue':choice='preserve'
    return dict(votes=votes,choice=choice,cue=cue,seconds=[x['seconds']for x in responses],images=[sha(f.encode())for f in ims])
def motion(m1,m2,changes):
    if max(m1)<.015 and max(m2)<.035:return 'arrest'
    if max(changes)>=3 and max(m2)<.075:return 'repeated'
    return None
def rewind(history):
    # Replay only the open-hand suffix of the measured path. Never issue a motion planner call.
    past=[]
    for v in list(history)[-2::-1]:
        if min(v[[6,13]])<=.80:break
        past.append(v.copy())
        if len(past)>=32:break
    if len(past)<10:return []
    if max(np.max(np.abs(v-history[-1]))for v in past)<.025:return []
    return past
def run(get_obs,advance,instruction,task,uid,budget,arm,smoke=False,intermediate=None):
    assert arm in ('interject','plain')
    hist=deque(maxlen=75);frames=deque(maxlen=3);poses=deque(maxlen=3);moves=deque(maxlen=75)
    n=0;steps=0;ok=False;last=-1000;intervened=False;cue='';expiry=0;checks=[];latency=0.;t0=time.monotonic()
    digest=hashlib.sha256();initial=None
    def step(a,boundary):
        nonlocal steps,ok
        assert not ok and steps<budget and a.shape==(14,)and np.isfinite(a).all()
        digest.update(a.astype('<f4').tobytes())
        ok=bool(advance(a));steps+=1;moves.append(a[[6,13]]>.5)
        if ok or steps>=budget:return None
        if boundary or intermediate is None:
            obs=get_obs()
        else:
            obs=(None,intermediate(),None)
        hist.append(np.asarray(obs[1],np.float32).copy())
        return obs
    obs=get_obs()
    hist.append(obs[1].copy())
    while obs is not None:
        cameras,q,xyz=obs
        if initial is None:
            initial=sha(q.tobytes()+cameras[0].tobytes())
            if min(im.std()for im in cameras)<.05:raise RuntimeError('empty camera')
        frames.append(cameras[0]);poses.append(xyz.copy())
        if arm=='interject' and not intervened and len(poses)==3 and steps-last>=74 and steps+74<=budget and len(checks)<3:
            m1=np.linalg.norm(poses[-1]-poses[-2],axis=1);m2=np.linalg.norm(poses[-1]-poses[0],axis=1)
            changes=np.abs(np.diff(np.asarray(moves,dtype=int),axis=0)).sum(axis=0)
            event=motion(m1,m2,changes)
            if not event and smoke and not checks:event='probe'
            if event:
                side=int(np.argmax(m1+0.05*changes))
                r=choose([frames[0],frames[-1],cameras[1+side]],instruction)
                r.update(step=steps,event=event,prefix=digest.hexdigest(),width=q[[6,13]].tolist(),motion_37=m1.tolist(),motion_74=m2.tolist(),wrist=side)
                checks.append(r);last=steps
                if event=='probe':r['choice']='preserve'
                back=[]
                if r['choice']=='backtrack':
                    if min(q[[6,13]])>.80:back=rewind(hist)
                    if not back:r['choice']='cue' if r['cue']else 'preserve'
                if r['choice']!='preserve':
                    intervened=True
                    for j,a in enumerate(back):
                        obs=step(a,j+1==len(back))
                        if obs is None:break
                    r['recovery_steps']=steps-last
                    if obs is None:break
                    cameras,q,xyz=obs
                    cue=r['cue'];expiry=steps+74
        seed=int(sha(('evo01/'+uid+'/'+str(n)).encode())[:8],16)
        actions,dt=act(cameras,q,task,cue if cue and steps<expiry else instruction,seed)
        n+=1;latency+=dt
        for j,a in enumerate(actions):
            obs=step(a,j+1==len(actions))
            if obs is None:break
    assert 0<steps<=budget and (ok or steps==budget)
    return dict(steps=steps,steps_cap=budget,success=ok,n_calls=n,intervened=intervened,checks=checks,action_sha=digest.hexdigest(),
        first_sha=initial,policy_s=round(latency,4),rollout_s=round(time.monotonic()-t0,4))
