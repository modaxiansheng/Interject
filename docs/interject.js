'use strict';
(() => {
  const get=id=>document.getElementById(id);
  const data=JSON.parse(get('counts').textContent);
  const press=(kind,active)=>document.querySelectorAll('[data-'+kind+']').forEach(button=>{
    button.setAttribute('aria-pressed',String(button.dataset[kind]===active));
  });
  const clips=data.clips;
  let state='a', move='continue';
  function selectReplay(){
    const trial=clips[state];
    const frame=(action)=>data.images?.[state+'_'+action] || 'assets/'+state+'_'+action+'.jpg';
    get('before').src=frame('state');
    get('before').alt='Saved state for '+trial.title;
    get('after').src=frame(move);
    get('task-prompt').textContent=trial.title;
    const success=trial.frame[move]===1;
    get('ending').textContent=success?'Succeeded':'Failed';
    get('ending').classList.toggle('failed',!success);
    const account = {
      a: {
        continue: 'The gripper is already at the handle. The policy finishes the placement.',
        retry: 'After the arm resets, the gold pot remains on the counter.',
        rephrase: 'With a reworded instruction, the robot places the pot on the stove.',
        subgoal: 'The robot follows the shorter instruction and finishes the placement.',
        pregrasp: 'Moving back above the pot interrupts the approach. The pot stays on the counter.'
      },
      b: {
        continue: 'The stove is on, but the pot stays on the counter.',
        retry: 'The arm brings the pot to the stove edge without completing the task.',
        rephrase: 'The wording changes, but the pot stays on the counter.',
        subgoal: 'The arm stays near the stove while the pot remains on the counter.',
        pregrasp: 'The gripper moves from the dial to the pot. The robot completes the placement.'
      }
    };
    get('trial-caption').textContent=account[state][move];
    get('after').alt=account[state][move];
    press('state',state);press('move',move);
  }
  document.querySelectorAll('[data-state]').forEach(b=>b.onclick=()=>{state=b.dataset.state;selectReplay()});
  document.querySelectorAll('[data-move]').forEach(b=>b.onclick=()=>{move=b.dataset.move;selectReplay()});
  selectReplay();

  // The demo uses one illustrative 700-step horizon. The table below uses real task limits.
  function schedule(flag){
    const steps=[];
    for(let j=100;j<=600;j+=50){
      const hit=j===flag;
      if(!hit&&j%100)continue;
      if(!hit&&steps.length===2&&j<600)continue;
      steps.push(j);
      if(hit||steps.length===3)break;
    }
    return steps;
  }
  const showFlag=()=>{
    const flag=Number(get('flag').value);
    const title=flag>600?'No stall':flag<=300?'Early stall':'Late stall';
    get('flag-label').textContent=title;
    get('flag').setAttribute('aria-valuetext',title);
    const slots=schedule(flag);
    const checks=[];
    for(let j=100;j<=Math.min(flag,600);j+=50)checks.push(j);
    const markers=(steps,isCheck)=>steps.map(step=>{
      const el=document.createElement('em');
      el.style.left=(step/700*100)+'%';
      el.className=isCheck?'watch':step===flag?'hit':'';
      el.setAttribute('role','img');
      el.setAttribute('aria-label',isCheck?(step===flag?'Stall detected':'Motion check'):(step===flag?'Query and reset':'Query'));
      return el;
    });
    get('checks-lane').replaceChildren(...markers(checks,true));
    get('action-lane').replaceChildren(...markers(slots,false));
    get('timing-copy').textContent=flag>600?
      'The robot keeps moving. The supervisor uses its last query at the final eligible check and leaves the policy in control.':
      flag<=300?'The gripper stalls early. The controller resets the arm and returns control to the policy.':
      'The gripper stalls after the early checks. The remaining query lets the controller reset the arm.';
  };
  get('flag').addEventListener('input',showFlag);
  showFlag();
  const add=(target,mainRow)=>{
    const tr=document.createElement('tr');
    mainRow.forEach((v,i)=>{
      const td=document.createElement(i?'td':'th');
      if(!i)td.setAttribute('scope','row');
      if(i===5&&v>0)td.className='pos';
      const decorated='';
      td.textContent=decorated+(typeof v==='number'?v.toLocaleString('en-US').replace('-','−'):v);
      tr.append(td);
    });target.append(tr);
  };
  const render=(id)=>{
    press('cond',id);
    const n=id==='all'?200:100,values=data.table[id];
    get('task-sub').textContent=n+' starts per task. The first stall on the uninterrupted run determines the group.';
    get('task-rows').replaceChildren();get('task-total').replaceChildren();
    const sums=[0,0,0,0,0];
    for(const row of values){
      add(get('task-rows'),row);
      row.slice(2).forEach((x,i)=>{sums[i]+=x;});
    }
    add(get('task-total'),['Total','',...sums]);
  };
  document.querySelectorAll('[data-cond]').forEach(b=>b.onclick=()=>render(b.dataset.cond));
  render('all');
})();
(() => {
  const byId=id=>document.getElementById(id);
  const all=s=>[...document.querySelectorAll(s)];
  const clips=JSON.parse(byId('counts').textContent).videos;
  const bench={lp:'LIBERO-PRO',rc:'RoboCasa365',rt:'RoboTwin 2.0'};
  const models={lp:'π₀.₅',rc:'Xiaomi-Robotics-1',rt:'LingBot-VLA'};
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches||navigator.connection?.saveData;
  const viewer=byId('viewer'), focus=byId('focus');
  const label=(b)=>b==null?'Approach':b?'Succeeded':'Time limit';
  const press=(key,v)=>all('[data-'+key+']').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset[key]===v)));
  const get=id=>clips.find(c=>c.id===id);
  const filename=(clip,run,cam)=>'https://modaxiansheng.github.io/Interject-Project/media/'+clip.id+'/'+(run?run+'-':'')+cam;
  const loadFile=(v,file)=>{
    v.pause();
    v.muted=true;
    v.poster=file+'.jpg';
    v.src=file+'.mp4';
    v.load();
  };
  const el=(tag,cls,text)=>{
    const node=document.createElement(tag);
    if(cls)node.className=cls;
    if(text)node.textContent=text;
    return node;
  };

  // Both branches start at a common state. Hold the last frame of whichever ends first.
  const pair=[byId('continue'),byId('pregrasp')];
  const story={
    stove:'The arm stays near the stove dial. Moving the gripper above the pot gives the policy a path to the handle.',
    pots:'The gripper is already near the handle. The extra approach costs enough time to miss the deadline.',
    cabinet:'The bowl sits high on the cabinet. Moving above the bowl gives the gripper a clear approach.'
  };
  let current='stove',angle='front',want=!reduced,screen=true,ready=false,master=0,version=0,position=0;
  const scrub=byId('scrub'),speed=byId('speed'),play=byId('play');
  const canRun=()=>screen&&!document.hidden&&!viewer.open;
  const buttons=()=>{
    play.classList.toggle('running',want);
    play.setAttribute('aria-label',want?'Pause both videos':'Play both videos');
    play.title=play.getAttribute('aria-label');
  };
  function drive(){
    buttons();
    if(!ready||!want||!canRun()){pair.forEach(v=>v.pause());return;}
    const token=version;
    for(const v of pair){
      v.playbackRate=Number(speed.value);
      if(v.currentTime>=v.duration-.015||!v.paused)continue;
      v.play().catch(err=>{
        if(token!==version||err.name==='AbortError')return;
        want=false;drive();
        if(err.name!=='NotAllowedError')byId('play-error').hidden=false;
      });
    }
  }
  function seek(fraction){
    position=fraction;
    scrub.value=String(Math.round(fraction*1000));
    if(!ready)return;
    const seconds=pair[master].duration*fraction;
    for(const v of pair)v.currentTime=Math.min(v.duration,seconds);
  }
  function setPair(id,view,keep){
    const clip=get(id);
    const target=keep?position:0;
    current=id;angle=view;
    ready=false;
    version++;
    press('pair',id);press('angle',view);
    byId('pair-title').textContent=clip.task[0].toUpperCase()+clip.task.slice(1)+'.';
    byId('story').textContent=story[id];
    byId('play-error').hidden=true;
    pair.forEach((v,i)=>{
      const run=i?'vpregrasp':'cont';
      const good=clip.success[run];
      const caption=byId(i?'out-pre':'out-cont');
      caption.textContent=label(good);
      caption.className=good?'hit':'miss';
      const file=filename(clip,run,view);
      byId('play-error').querySelectorAll('a')[i].href=file+'.mp4';
      v.preload='auto';
      loadFile(v,file);
    });
    seek(target);buttons();
  }
  pair.forEach(v=>{
    v.addEventListener('error',()=>{want=false;drive();byId('play-error').hidden=false;});
    v.addEventListener('canplay',()=>{
      if(ready||!pair.every(p=>p.readyState>=3&&Number.isFinite(p.duration)))return;
      master=pair[0].duration>=pair[1].duration?0:1;
      ready=true;
      if(position)seek(position);
      drive();
    });
    v.addEventListener('ended',()=>{
      if(!ready||v!==pair[master]||!want)return;
      seek(0);drive();
    });
    v.addEventListener('timeupdate',()=>{
      if(!ready||v!==pair[master]||v.seeking||v.ended)return;
      position=v.currentTime/v.duration;
      scrub.value=String(Math.round(1000*position));
      const other=pair[1-master];
      if(!other.seeking&&Math.abs(other.currentTime-Math.min(other.duration,v.currentTime))>.16){
        other.currentTime=Math.min(other.duration,v.currentTime);
      }
    });
  });
  play.onclick=()=>{if(position>=.999)seek(0);want=!want;drive();};
  byId('restart').onclick=()=>{want=true;seek(0);drive();};
  scrub.oninput=()=>{seek(Number(scrub.value)/1000);drive();};
  speed.onchange=()=>pair.forEach(v=>v.playbackRate=Number(speed.value));
  all('[data-pair]').forEach(b=>b.onclick=()=>{if(b.dataset.pair!==current)setPair(b.dataset.pair,angle,false);});
  all('[data-angle]').forEach(b=>b.onclick=()=>{if(b.dataset.angle!==angle)setPair(current,b.dataset.angle,true);});
  new IntersectionObserver(entries=>{screen=entries[0].isIntersecting;drive();}).observe(byId('paired'));
  setPair(current,angle,false);

  // The page only fetches previews as a tile comes into view.
  const gallery=byId('gallery'),more=byId('expand'),freeze=byId('freeze');
  let list=clips,expanded=false,paused=Boolean(reduced),filter='all';
  const visible=new Set();
  function previews(){
    freeze.textContent=paused?'Play previews':'Pause previews';
    freeze.setAttribute('aria-pressed',String(paused));
    for(const v of visible){
      if(paused||viewer.open||document.hidden){v.pause();continue;}
      if(!v.hasAttribute('src'))v.src=v.dataset.file;
      v.play().catch(()=>{});
    }
  }
  const lazy=new IntersectionObserver(entries=>{
    entries.forEach(({target:v,isIntersecting})=>{
      if(isIntersecting&&v.isConnected)visible.add(v);
      else{v.pause();visible.delete(v);}
    });
    previews();
  },{threshold:.18});
  freeze.onclick=()=>{paused=!paused;previews();};
  const branchTitle={approach:'Approach',cont:'Continue',vpregrasp:'Pregrasp'};
  function populate(){
    visible.forEach(v=>v.pause());visible.clear();lazy.disconnect();
    all('#gallery video').forEach(v=>{v.removeAttribute('src');v.load();});
    gallery.replaceChildren();
    list=clips.filter(c=>filter==='all'||filter===c.bench);
    const show=expanded?list:list.slice(0,6);
    show.forEach((clip,index)=>{
      const b=el('button','tile');
      b.type='button';
      b.setAttribute('aria-label','Watch '+clip.name+' on '+bench[clip.bench]);
      const screen=el('span','tile-screen');
      const video=el('video');
      const f=filename(clip,clip.initial,clip.cams[0]);
      video.dataset.file=f+'.mp4';video.poster=f+'.jpg';
      video.preload='none';video.playsInline=true;video.loop=true;video.muted=true;
      video.setAttribute('aria-hidden','true');
      video.addEventListener('loadedmetadata',()=>{video.playbackRate=1.5;});
      const title=el('span','tile-name',clip.name);
      const tag=el('span','tile-tag',bench[clip.bench]+'  ·  '+(clip.initial?branchTitle[clip.initial]:models[clip.bench]));
      screen.append(video,el('span','open-icon','↗'));
      b.append(screen,title,tag);
      b.onclick=()=>{viewer.showModal();drive();previews();openVideo(index);};
      gallery.append(b);
      lazy.observe(video);
    });
    more.hidden=list.length<=6;
    more.setAttribute('aria-expanded',String(expanded));
    more.textContent=expanded?'Show fewer ↑':'Show all tasks ↓';
    previews();
  }
  all('[data-filter]').forEach(b=>b.onclick=()=>{
    filter=b.dataset.filter;press('filter',filter);expanded=false;populate();
  });
  more.onclick=()=>{expanded=!expanded;populate();if(!expanded)byId('films').scrollIntoView();};
  document.addEventListener('visibilitychange',()=>{drive();previews();});
  populate();

  let i=0,cam,branch;
  const camTitle={head:'Head',front:'Front',wrist:'Wrist',left:'Left',right:'Right'};
  function options(where,values,value,labels,change){
    const box=byId(where);
    box.replaceChildren();
    box.hidden=values.length===0;
    values.forEach(k=>{
      const b=el('button','',labels[k]);
      b.dataset[where]=k;
      b.setAttribute('aria-pressed',String(value===k));
      b.onclick=()=>{if(b.getAttribute('aria-pressed')!=='true')change(k);};
      box.append(b);
    });
  }
  function renderVideo(same=false){
    const c=list[i];
    const t=same?focus.currentTime:0;
    const start=same?!focus.paused:true;
    const rate=same?focus.playbackRate:1;
    press('camera',cam);press('variant',branch);
    const ok=c.success[branch];
    byId('outcome').textContent=label(ok);
    byId('outcome').className=ok===null?'':ok?'hit':'miss';
    focus.onloadedmetadata=()=>{
      if(t)focus.currentTime=Math.min(t,focus.duration);
      focus.playbackRate=rate;
      if(start&&viewer.open)focus.play().catch(()=>{});
    };
    focus.setAttribute('aria-label',c.task+' · '+camTitle[cam]+(branch?' · '+branchTitle[branch]:''));
    loadFile(focus,filename(c,branch,cam));
  }
  function openVideo(index){
    i=(index+list.length)%list.length;
    const c=list[i];
    branch=c.initial;cam=c.cams[0];
    byId('clip-bench').textContent=bench[c.bench]+'   /   '+models[c.bench];
    byId('clip-name').textContent=c.task[0].toUpperCase()+c.task.slice(1);
    options('camera',c.cams,cam,camTitle,k=>{cam=k;renderVideo(true);});
    options('variant',branch?['approach','cont','vpregrasp']:[],branch,branchTitle,k=>{branch=k;renderVideo();});
    renderVideo();
  }
  byId('back').onclick=()=>openVideo(i-1);
  byId('next').onclick=()=>openVideo(i+1);
  byId('close').onclick=()=>viewer.close();
  viewer.addEventListener('click',e=>{if(e.target===viewer){
    const r=viewer.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)viewer.close();
  }});
  viewer.addEventListener('keydown',e=>{
    if(e.target===focus)return;
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();openVideo(i+(e.key==='ArrowRight'?1:-1));}
  });
  viewer.addEventListener('close',()=>{
    focus.pause();focus.onloadedmetadata=null;focus.removeAttribute('src');focus.load();
    drive();previews();
  });
  byId('copy').onclick=async()=>{
    try{await navigator.clipboard.writeText(byId('bib').textContent);byId('copy').textContent='Copied';}
    catch{window.getSelection().selectAllChildren(byId('bib'));byId('copy').textContent='Selected';}
    setTimeout(()=>{byId('copy').textContent='Copy BibTeX';},1800);
  };
})();
