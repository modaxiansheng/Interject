"""Online LIBERO-PRO controller. No task ID, success, simulator state, object metadata or episode table."""
from collections import deque
import io,json,base64,socket,hashlib,math,re
import numpy as np
def views(raw):
    # Pi05 / LIBERO camera convention, exactly one 180-degree rotation.
    return tuple(np.ascontiguousarray(raw[k][::-1,::-1]) for k in ('agentview_image','robot0_eye_in_hand_image'))
def position(raw):return np.array(raw['robot0_eef_pos'],dtype=np.float64,copy=True)
def width(raw):return float(np.abs(raw['robot0_gripper_qpos']).sum())
def state(raw):
    q=np.array(raw['robot0_eef_quat'],copy=True)
    w=max(-1.,min(1.,float(q[3])))
    d=math.sqrt(1-w*w)
    aa=q[:3]*(2*math.acos(w))/d if d>0 else np.zeros(3)
    return np.concatenate([position(raw),aa,raw['robot0_gripper_qpos']]).astype(np.float32)
def send_q(imgs,prompt,long=False):
    with socket.create_connection(('127.0.0.1',47861),timeout=300)as f:
        f.sendall(json.dumps(dict(images=imgs,prompt=prompt,long=long)).encode()+b'\n')
        r=json.loads(f.makefile('rb').readline(8192))
    if 'error' in r:raise RuntimeError(r['error'][:260])
    return r
def encode(x):
    from PIL import Image
    buf=io.BytesIO();Image.fromarray(x).save(buf,format='PNG',compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()
def decision(v):
    if tuple(v)==('B','C'):return 'cue'
    if tuple(v)==('C','A'):return 'recover'
    return 'preserve'
def diagnose(goal,ims):
    imgs=[encode(im)for im in ims]
    prefix=('A robot is following '+json.dumps(goal)+'. The first two images are earlier and current front views. '
            'The last image is the current wrist view. Decide from what you can see now. ')
    good='Making progress, completing contact, carrying an object or uncertain. Leave it alone.'
    miss='The fingers missed the grasp or are stuck at the wrong place and hold nothing. Withdraw before another try.'
    confused='The hand is unoccupied and searching without getting closer to the target. Restate the next subgoal.'
    # The third option is moved as well to avoid accepting a fixed label.
    votes=[];durations=[]
    for options in ((good,confused,miss),(miss,good,confused)):
        msg=prefix+' '.join(k+'. '+v for k,v in zip('ABC',options))+' Answer only A, B, or C.'
        r=send_q(imgs,msg);votes.append(r['choice']);durations.append(r['seconds'])
    action=decision(votes);cue=''
    if action!='preserve':
        r=send_q(imgs,prefix+'Give just the next short robot command as an imperative in English. Preserve the identities, spatial relations, and directions in the original instruction. Use at most twelve words. No commentary.',True)
        durations.append(r['seconds'])
        x=r['text'].split('\n')[0].strip(' ".')
        if 2<=len(x.split())<=16 and re.fullmatch("[a-zA-Z0-9 ,.'()/-]+",x):cue=x
        if action=='cue' and not cue:action='preserve'
    return dict(votes=votes,choice=action,seconds=durations,cue=cue,image_sha=[hashlib.sha256(i.encode()).hexdigest()for i in imgs])
def signal(hist,closed,w,switches,steps,cap,last):
    if steps<45 or cap-steps<55 or steps-last<45:return None
    if closed and w>.012:return None
    d30=float(np.linalg.norm(hist[-1]-hist[-31]));d45=float(np.linalg.norm(hist[-1]-hist[-46]))
    if d30<.015 and d45<.035:return 'arrest'
    if closed and w<.006 and d30<.035 and d45<.05:return 'empty'
    if switches>=3 and d45<.06:return 'repeated_contact'
    return None
def action_stream(raw,goal,cap,policy,infer,advance,smoke=False):
    assert policy in ('interject','plain')
    home=position(raw);hist=deque([home],maxlen=46);front=deque([views(raw)[0]],maxlen=10)
    switches=deque([0],maxlen=46)
    closed=False;steps=0;calls=0;last=-10000;done=False;intervened=False;checks=[];cue='';until=0
    digest=hashlib.sha256();perf=[];first=hashlib.sha256(views(raw)[0].tobytes()).hexdigest()
    def step(a):
        nonlocal raw,steps,done,closed
        assert not done and steps<cap
        a=np.asarray(a,np.float32)
        assert a.shape==(7,) and np.isfinite(a).all()
        digest.update(a.astype('<f4').tobytes())
        switches.append(switches[-1]+int((a[6]>0)!=closed));closed=bool(a[6]>0)
        raw,done=advance(a);steps+=1;hist.append(position(raw))
        return done or steps>=cap
    def recovery():
        a=np.zeros(7,np.float32);a[6]=-1.
        for _ in range(6):
            if step(a):return
        up=hist[-1].copy();up[2]=max(up[2],home[2])
        for target,budget in ((up,40),(home,60)):
            d=[]
            for _ in range(budget):
                err=target-hist[-1];mag=float(np.linalg.norm(err));d.append(mag)
                if mag<.015 or (len(d)>=15 and d[-15]-mag<.003):break
                a[:3]=np.clip(err/.0115,-1,1)
                if step(a):return
    nqueries=0
    while not done and steps<cap:
        main,wrist=views(raw)
        assert main.shape==wrist.shape==(256,256,3) and main.dtype==np.uint8
        if steps:front.append(main)
        if policy=='interject' and not intervened and nqueries<3:
            event=signal(hist,closed,width(raw),switches[-1]-switches[0],steps,cap,last)
            if smoke and not event and steps==45 and not checks:event='probe'
            if event:
                a=diagnose(goal,[front[0],main,wrist])
                if event=='probe':a['choice']='preserve'
                a.update(step=steps,event=event,closed=closed,width=width(raw),prefix=digest.hexdigest())
                checks.append(a)
                if event!='probe':last=steps;nqueries+=1
                if a['choice']!='preserve':
                    intervened=True
                    if a['choice']=='recover':
                        recovery();a['recovery_steps']=steps-last
                        if done or steps>=cap:break
                        main,wrist=views(raw)
                    cue=a['cue'];until=steps+45
        chunk,dt=infer(main,wrist,state(raw),cue if cue and steps<until else goal,calls)
        perf.append(dt);calls+=1
        assert chunk.shape==(5,7) and np.isfinite(chunk).all(),chunk.shape
        for a in chunk:
            if step(a):break
    assert 0<steps<=cap and (done or steps==cap)
    return dict(steps=steps,n_calls=calls,success=bool(done),intervened=intervened,checks=checks,
          action_sha=digest.hexdigest(),first_frame_sha=first,batch_hist=[sum(int(x[0]==k)for x in perf)for k in range(1,9)],
          predict_wall_s=round(sum(x[1]for x in perf),4),predict_amortized_s=round(sum(x[1]/x[0]for x in perf),4))
