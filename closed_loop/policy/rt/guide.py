"""A before/after judgment. Only public task text and the policy's head RGB stream enter this service."""
import os,sys,json,time,re
from PIL import Image
sys.path.insert(0,os.environ['V']+'/sup_rt/vpg_rt')
import vpg_server as vis
class Guide(vis.Srv):
 def phrase(self,rgb,instr):
  q=self.q; t=time.monotonic()
  frames=[Image.fromarray(x).resize((448,336),Image.BICUBIC) for x in (rgb[:len(rgb)//2],rgb[len(rgb)//2:])]
  def prompt(text,n):
   msg=[{'role':'user','content':[{'type':'image','image':im}for im in frames]+[{'type':'text','text':text}]}]
   x=q.pr.apply_chat_template(msg,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False).to(q.dev)
   if n==3:
    # Force the response vocabulary to be exactly the two answer letters.
    tokens=[q.pr.tokenizer.encode(z,add_special_tokens=False)for z in ('A','B')]
    assert all(len(u)==1 for u in tokens)
    with q.t.inference_mode():
     y=q.m.generate(**x,max_new_tokens=1,do_sample=False,return_dict_in_generate=True,output_scores=True)
    values=y.scores[0][0,[z[0]for z in tokens]]
    assert q.t.isfinite(values).all()
    return 'AB'[int(values.argmax().item())]
   with q.t.inference_mode():y=q.m.generate(**x,max_new_tokens=n,do_sample=False)
   return q.pr.batch_decode(y[:,x['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
  stem='Earlier and current images from a robot head camera, in time order. Goal: '+json.dumps(instr)+'. '
  good='A gripper is holding, pushing or moving the required object or handle productively, or the goal is already satisfied.'
  bad='The grippers missed, dropped, obstructed or stopped short of their target without useful contact.'
  def judge(a,b):return prompt(stem+'Compare object motion and contact in the two views. Which description fits better now? A. '+a+' B. '+b+' Answer A or B only.',3)[:1]
  f=judge(good,bad);g=judge(bad,good)
  move={('A','B'):'keep',('B','A'):'reset'}.get((f,g),'uncertain')
  cue=''
  if move=='reset':
   s=prompt(stem+'Give the original complete goal in plain short words for another attempt. Preserve colors, object, side and destination. No explanation. Exactly one imperative sentence.',28)
   s=s.split('\n')[0].strip('" ')
   if 3<=len(s.split())<=18 and len(s)<=125 and not re.search(r'[{}<>:]',s):cue=s
  return None,json.dumps(dict(move=move,votes=f+g,cue=cue),ensure_ascii=False),round(time.monotonic()-t,3)
if __name__=='__main__':
 vis.Srv=Guide
 vis.main()
