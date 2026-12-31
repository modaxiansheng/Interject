"""Build a frozen inference-only bundle directly from the upstream git objects."""
from pathlib import Path as P
import json,hashlib,ast,zipfile,io,collections,pickle,subprocess as sp,base64,sys
L=P(__file__).resolve().parent;D=P(sys.argv[1]).resolve();checkout=P(sys.argv[2]).resolve()
def sha(b):return hashlib.sha256(b).hexdigest()
def read_git(tree,commit,rel):
    assert sp.check_output(['git','-C',str(tree),'rev-parse','HEAD']).decode().strip()==commit
    return sp.check_output(['git','-C',str(tree),'show',commit+':'+rel]).decode()
xpl='51f42a51f8a22f5368679798a6cb84680940c215';up='5fd14b015013c4fd0aacf5f8f48f868ca9b870a2'
v=P(sys.argv[3]).resolve()
def get(path):return read_git(v,up,'Evo_1/'+path)
files={k:get(k)for k in ('config.py','scripts/Evo1.py','model/action_head/flow_matching.py','model/internvl3/internvl3_embedder.py')}
k='model/internvl3/internvl3_embedder.py'
src=files[k]
beg=src.index('        self.model = AutoModel.from_pretrained(');end=src.index('        if hasattr(self.model.language_model',beg)
# Every retained parameter is overwritten by the final full checkpoint, including the vision encoder.
# Construct from local config before strict loading. No network-model fetch during an episode.
files[k]=src[:beg]+"""        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(model_name, local_files_only=True, trust_remote_code=True)
        self.model = AutoModel.from_config(
            c, trust_remote_code=True, torch_dtype=torch.bfloat16,
            use_flash_attn=use_flash_attn,
        ).to(self.device)

"""+src[end:]
s=read_git(checkout,xpl,'policy/Evo_1/model.py')
def part(text,name):
    n,=[v for v in ast.parse(text).body if getattr(v,'name',None)==name]
    return ast.get_source_segment(text,n)
# Keep inference primitives byte-for-byte, avoiding imports of training data and the networked server.
body='''from enum import Enum
import numpy as np, os, json, logging, cv2, torch
STATE_KEYS=("left_arm_joint_state","left_ee_joint_state","right_arm_joint_state","right_ee_joint_state")
CAMERAS=("cam_head","cam_left_wrist","cam_right_wrist")
'''
body+='\n'+part(get('dataset/lerobot_dataset_pretrain_mp.py'),'NormalizationType')+'\n'
body+='\n'+part(get('scripts/Evo1_server.py'),'Normalizer')+'\n'
body+='\n'+part(s,'smooth_actions')+'\n'
body+='\nclass LocalPolicy:\n'
for f in ('_dataset_key','_validate_stats','update_obs','get_action'):
    u,=[n for n in ast.walk(ast.parse(s))if isinstance(n,ast.FunctionDef)and n.name==f]
    body+='    '+ast.get_source_segment(s,u)+'\n'
files['local_evo.py']=body
for k in ('scripts','model','model/action_head','model/internvl3'):
    files[k+'/__init__.py']=''
for x,y in files.items():ast.parse(y)
meta=json.loads((L/'source_pins.json').read_text())
spec=meta['models']
assert spec['xpl']==xpl and spec['upstream']==up
out=json.dumps(dict(code=files,ck=spec['ck'],xpl=xpl,upstream=up),ensure_ascii=False).encode()
assert sha(out)==meta['network_sha']
(D/'network.json').write_bytes(out)
print('Exact adapter code and weight references',sha(out))
