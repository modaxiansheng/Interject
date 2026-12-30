"""Camera-only localisation: RGB + depth + K + E (world->cam, OpenCV axes) + object name -> world xyz. No simulator state is used here."""
import json,re,time
import numpy as np
TABLE_Z=0.74   # nominal table height (RoboTwin); used only by the RGB-only estimators
PROMPT='Locate the "%s" in the image. Answer with JSON only: {"bbox_2d": [x1, y1, x2, y2]} using coordinates normalized to 0-1000. If it is not visible answer {"bbox_2d": null}.'
def backproject(u,v,d,K,E):
    u,v,d=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float),np.asarray(d,float))
    c=np.stack([(u+.5-K[0,2])/K[0,0]*d,(v+.5-K[1,2])/K[1,1]*d,d],-1); return (c-E[:3,3])@E[:3,:3]
def project(p,K,E):
    c=E[:3,:3]@np.asarray(p,float)+E[:3,3]; return K[0,0]*c[0]/c[2]+K[0,2]-.5,K[1,1]*c[1]/c[2]+K[1,2]-.5,c[2]
def ray_plane(u,v,z,K,E):
    a=backproject(u,v,0.,K,E); b=backproject(u,v,1.,K,E); r=b-a; return None if abs(r[2])<1e-6 else a+r*(z-a[2])/r[2]
def table_height(depth,K,E):   # mode of world z over the image, 2 mm bins, 0.6-0.9 m
    v,u=np.nonzero(depth>0); z=backproject(u,v,depth[v,u],K,E)[:,2]; h,e=np.histogram(z,150,(.6,.9)); i=int(h.argmax()); return float((e[i]+e[i+1])/2)
def estimate(box,depth,K,E):   # box: 0-1000 normalised
    H,W=depth.shape; x1,x2=sorted((box[0]*W/1000,box[2]*W/1000)); y1,y2=sorted((box[1]*H/1000,box[3]*H/1000))
    x1,x2=np.clip([x1,x2],0,W-1); y1,y2=np.clip([y1,y2],0,H-1); uc,vc=(x1+x2)/2-.5,(y1+y2)/2-.5; out={}
    ui,vi=int(np.clip(round(uc),0,W-1)),int(np.clip(round(vc),0,H-1)); d=float(depth[vi,ui]); out['center']=backproject(uc,vc,d,K,E) if d>0 else None
    def region(f):
        a,b=(x2-x1)*f/2,(y2-y1)*f/2; ul,uh=int(np.floor(uc-a+.5)),int(np.ceil(uc+a+.5)); vl,vh=int(np.floor(vc-b+.5)),int(np.ceil(vc+b+.5))
        ul,vl=max(ul,0),max(vl,0); s=depth[vl:max(vh,vl+1),ul:max(uh,ul+1)]; vv,uu=np.nonzero(s>0); return uu+ul,vv+vl,s[vv,uu]
    u,v,s=region(.5); out['median']=backproject(uc,vc,float(np.median(s)),K,E) if len(s) else None
    u,v,s=region(1.); p=backproject(u,v,s,K,E); tz=table_height(depth,K,E); fg=p[p[:,2]>tz+.01] if len(s) else p
    out['fg_median']=np.median(fg,0) if len(fg)>=10 else out['median']   # points >1 cm above the depth-estimated table; flat objects fall back
    out['fg_mid']=(np.percentile(fg,5,0)+np.percentile(fg,95,0))/2 if len(fg)>=10 else out['median']
    out['rgb_plane']=ray_plane(uc,vc,TABLE_Z,K,E); out['rgb_plane3']=ray_plane(uc,vc,TABLE_Z+.03,K,E)   # fixed 3 cm mid-height guess
    return {k:(None if q is None else [round(float(x),4) for x in q]) for k,q in out.items()},len(fg),tz
class QwenLoc:
    def __init__(self,path,dev='cuda:0',size=(1024,768)):
        import torch,transformers
        self.t=torch; self.size=size; self.dev=dev; self.pr=transformers.AutoProcessor.from_pretrained(path)
        self.m=transformers.AutoModelForImageTextToText.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(dev).eval()
    def box(self,rgb,name):
        from PIL import Image
        im=Image.fromarray(rgb).resize(self.size,Image.BICUBIC); msg=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':PROMPT%name}]}]; t=time.time()
        x=self.pr.apply_chat_template(msg,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False).to(self.dev)
        with self.t.no_grad(): g=self.m.generate(**x,max_new_tokens=60,do_sample=False)
        s=self.pr.batch_decode(g[:,x['input_ids'].shape[1]:],skip_special_tokens=True)[0]; k=re.search(r'\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)',s)
        return ([float(v) for v in k.groups()] if k else None),s,round(time.time()-t,3)
