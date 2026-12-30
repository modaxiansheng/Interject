'use strict';
(() => {
  const el=id=>document.getElementById(id);
  const data=JSON.parse(el('ij-data').textContent);
  const arms=['plain','rule','lookup','clock','interject'];
  const name={plain:'VLA alone',rule:'Stall rule',lookup:'Task lookup',clock:'History gate',interject:'Visual gate'};
  let suite='lp',base='plain';
  const pct=x=>(Math.round((Math.abs(x)+1e-10)*100)/100).toFixed(2);
  const show=x=>(x>1e-8?'+':x< -1e-8?'−':'')+pct(x);
  const row=(title,vals,style='')=>'<tr class="'+style+'"><th scope="row">'+title+'</th>'+vals.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
  const header=cols=>'<thead><tr>'+cols.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead>';
  function paint(){
    const d=data[suite],v=d.groups.at(-1),ours=v.interject,k=ours[base];
    el('ij-model').textContent=d.model+' · '+ours.n+' starts';
    el('ij-rates').innerHTML=arms.map(a=>'<div class="ij-bar '+(a==='interject'?'ij-ours':'')+'"><span>'+name[a]+'</span><i aria-hidden="true" style="--rate:'+v[a].rate+'%"></i><strong>'+pct(v[a].rate)+'%</strong></div>').join('');
    el('ij-diff').textContent=show(k.delta)+' points';
    el('ij-flips').textContent=k.gains+(k.gains===1?' gain and ':' gains and ')+k.losses+(k.losses===1?' loss vs. ':' losses vs. ')+name[base]+'. Task-level 95% interval ['+show(k.lower)+', '+show(k.upper)+'].';
    el('ij-grid').innerHTML=header(['Controller',...d.labels,'Solved','Acted'])+'<tbody>'+
      arms.map(a=>row(name[a],[...d.groups.map(g=>pct(g[a].rate)+'%'),v[a].success,v[a].act],a==='interject'?'ij-ours':'')).join('')+
      row('Δ vs. '+name[base],[...d.groups.map(g=>show(g.interject[base].delta)),k.net,ours.act-v[base].act],'ij-delta')+'</tbody>';
    el('ij-info').textContent=d.explain+' All rate changes are percentage points. Solved and Acted count episodes.';
    el('ij-task-n').textContent='See all '+d.tasks.length+' tasks on '+d.title;
    el('ij-tasks').innerHTML=header(['Task','Starts',...arms.map(a=>name[a]),'Δ vs. '+name[base]])+'<tbody>'+d.tasks.map(t=>row(t.name,[t.n,...arms.map(a=>t[a]),t.interject-t[base]])).join('')+'</tbody>';
    for (const b of document.querySelectorAll('[data-suite]'))b.setAttribute('aria-pressed',String(b.dataset.suite===suite));
    for (const b of document.querySelectorAll('[data-against]'))b.setAttribute('aria-pressed',String(b.dataset.against===base));
  }
  for (const b of document.querySelectorAll('[data-suite]'))b.addEventListener('click',()=>{suite=b.dataset.suite;paint()});
  for (const b of document.querySelectorAll('[data-against]'))b.addEventListener('click',()=>{base=b.dataset.against;paint()});
  paint();
})();
