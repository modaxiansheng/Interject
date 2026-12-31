"""Node-local visual gate, Qwen3.5-4B. The client supplies images from the observation and a prompt."""
import io,base64,socketserver,json,os,time
class H(socketserver.StreamRequestHandler):
 def handle(self):
  from PIL import Image
  try:
   line=self.rfile.readline(5*1024*1024)
   if not line:return
   req=json.loads(line); t=time.perf_counter()
   imgs=[Image.open(io.BytesIO(base64.b64decode(p,validate=True))).convert('RGB') for p in req['images']]
   assert 1<=len(imgs)<=3
   for im in imgs:im.thumbnail((384,384))
   msg=[{'role':'user','content':[{'type':'image','image':im} for im in imgs]+[{'type':'text','text':req['prompt']}]}]
   x=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False).to('cuda:0')
   with torch.inference_mode():out=model.generate(**x,max_new_tokens=35 if req.get("long") else 3,do_sample=False)
   text=proc.batch_decode(out[:,x['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
   r={'text':text,'choice':text[0] if text and text[0] in 'ABC' else 'invalid','seconds':round(time.perf_counter()-t,4)}
  except Exception as e:
   import traceback
   traceback.print_exc();r={'error':repr(e)}
  self.wfile.write(json.dumps(r).encode()+b'\n')
class S(socketserver.TCPServer):
 allow_reuse_address=True
 request_queue_size=64
if __name__=='__main__':
 import torch,transformers,argparse
 p=argparse.ArgumentParser()
 p.add_argument('--model',required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args()
 proc=transformers.AutoProcessor.from_pretrained(a.model)
 model=transformers.AutoModelForImageTextToText.from_pretrained(a.model,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').eval()
 with S(('127.0.0.1',a.port),H) as srv:
  print('SERVING',a.port,flush=True);srv.serve_forever()
