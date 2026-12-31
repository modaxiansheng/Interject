"""Local, frozen Evo-1 loader. One-to-one comparison with every released parameter."""
from pathlib import Path as P
import os,sys,zipfile,shutil,hashlib,json,logging
Q=P(os.environ['Q'])
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def stage(root,src,meta=False):
    root=P(root);src=P(src)
    root.mkdir(parents=True,exist_ok=True)
    os.environ.update(HF_HOME=str(root/'hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_MODULES_CACHE=str(root/'hf/modules'),TOKENIZERS_PARALLELISM='false')
    for leaf in ('hub','modules'):(root/'hf'/leaf).mkdir(exist_ok=True,parents=True)
    m=json.loads((Q/'network.json').read_text())
    for name,txt in m['code'].items():
        f=root/'policy'/name
        assert root in f.resolve().parents
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_text(txt)
    packages=root/'deps';packages.mkdir(exist_ok=True)
    for r in json.load(open(Q/'pypi_ext.json')):
        p=src/'extras'/r['file']
        assert digest(p)==r['sha']
        with zipfile.ZipFile(p)as z:
            assert all(packages in (packages/f).resolve().parents for f in z.namelist())
            z.extractall(packages)
    for group,c in m['ck'].items():
        out=root/group;out.mkdir(exist_ok=True)
        for k,expected in c['files'].items():
            if meta and k.endswith('.pt'):continue
            p=src/'sources'/group/k
            shutil.copyfile(p,out/k)
            assert digest(out/k)==expected,k
    return root
def build(root,meta=False):
    sys.path[:0]=[str(root/'policy'),str(root/'deps')]
    import torch,transformers,cv2,numpy as np
    from config import EvoConfig
    from scripts.Evo1 import EVO1
    from local_evo import Normalizer,LocalPolicy
    assert transformers.__version__=='4.39.0'
    cv2.setNumThreads(1);torch.set_num_threads(1)
    cfg=json.loads((root/'evo/config.json').read_text())
    device='meta' if meta else 'cuda'
    cfg.update(vlm_name=str(root/'iv3'),device=device,finetune_vlm=False,finetune_action_head=False,enable_gradient_checkpointing=False)
    assert cfg['num_inference_timesteps']==50 and cfg['per_action_dim']==24
    assert cfg['state_dim']==24 and cfg['image_size']==448
    layout=json.load(open(Q/'layout.json'))
    if meta:
        # The 24 scalar drop-path rates are read via .item() at construction.
        # Evaluate just that schedule on CPU during this shape-only check.
        from unittest.mock import patch
        lin=torch.linspace
        def schedule(*a,**kw):
            kw.setdefault('device','cpu')
            return lin(*a,**kw)
        with patch.object(torch,'linspace',schedule),torch.device('meta'):
            model=EVO1(EvoConfig.from_dict(cfg)).eval()
    else:
        torch.cuda.set_device(0);assert torch.cuda.device_count()==1
        model=EVO1(EvoConfig.from_dict(cfg)).eval()
    actual={k:list(v.shape) for k,v in model.state_dict().items()}
    mismatch={k:(actual.get(k),layout.get(k,{}).get('shape'))for k in sorted(set(actual)|set(layout)) if actual.get(k)!=layout.get(k,{}).get('shape')}
    assert not mismatch,(len(mismatch),list(mismatch.items())[:12])
    print('EVO NORMALIZED CHECKPOINT LAYOUT',len(layout),'keys',flush=True)
    settings=LocalPolicy()
    settings.stats=json.load(open(root/'evo/norm_stats.json'))
    settings.normalizer=Normalizer(str(root/'evo/norm_stats.json'),normalization_type=cfg.get('normalization_type','bounds'))
    settings.arm_key='aloha_joint';settings.model_cfg={}
    settings.action_horizon=37;settings.smoothing_kernel=9
    settings.state_dims=(6,1,6,1);settings.action_dim=14
    assert len(settings.stats[settings.arm_key])==50
    for k in settings.stats[settings.arm_key]:
        assert k.startswith('robotwin_');settings._validate_stats(k)
    if meta:return len(actual)
    sd=torch.load(root/'evo/mp_rank_00_model_states.pt',map_location='cpu',weights_only=True)['module']
    assert set(layout)==set(sd)
    for k,v in sd.items():
        assert list(v.shape)==layout[k]['shape'] and torch.isfinite(v).all(),k
    model.load_state_dict(sd,strict=True)
    del sd
    settings.model=model.to(device).eval().requires_grad_(False)
    settings.device=next(model.parameters()).device
    settings._observation=None
    return settings
if __name__=='__main__':
    assert sys.argv[1]=='dry'
    n=build(stage(sys.argv[2],sys.argv[3],True),True)
    print('OK: metadata only, no weight allocation or inference',n)
