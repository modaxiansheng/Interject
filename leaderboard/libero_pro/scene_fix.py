"""Repair a cascading identifier substitution in the upstream single-object perturbation."""
from pathlib import Path
import hashlib,json,os,sys,re
INDEX=117
OLD='cb0fec1892ffbf50610c7bc5fa3acf432be8b8135efefd4808a99ba865c1ba35'
def sha(b):return hashlib.sha256(b).hexdigest()
def fix(raw):
    assert sha(raw)==OLD
    s=raw.decode()
    # The two source mug classes have the same configured target. Preserve the two identities.
    a='    white_porcelain_mug_1 - white_porcelain_mug\n'
    b='    white_white_porcelain_mug_1 - white_white_porcelain_mug\n'
    assert s.count(a)==s.count(b)==1
    z=s.replace(a,'    white_porcelain_mug_1 white_porcelain_mug_2 - white_porcelain_mug\n').replace(b,'')
    assert z.count('white_white_porcelain_mug_1')==3 and z.count('white_white_porcelain_mug_init_region')==2
    z=z.replace('white_white_porcelain_mug_1','white_porcelain_mug_2')
    z=z.replace('white_white_porcelain_mug_init_region','white_porcelain_mug_second_init_region')
    assert 'white_white'not in z and z.count('white_porcelain_mug_1')==z.count('white_porcelain_mug_2')==4
    assert '(And (On white_porcelain_mug_1 yellow_plate_1) (On white_porcelain_mug_2 yellow_plate_2))' in z
    assert re.findall(r'\(:language[^\n]*|\(-?[0-9].*',s)==re.findall(r'\(:language[^\n]*|\(-?[0-9].*',z)
    return z.encode()
def apply(root,modify=False):
    p=root/'stimuli.json';r=json.loads(p.read_bytes())
    x=r[INDEX];assert x['group']=='libero_10_object' and x['task'].startswith('LIVING_ROOM_SCENE5_') and x['digest']==OLD
    f=root/x['group']/(x['task']+'.bddl');raw=f.read_bytes()
    result=fix(raw)
    x['digest']=sha(result)
    if modify:
        assert not f.is_symlink() and not p.is_symlink()
        f.write_bytes(result);p.write_text(json.dumps(r,indent=1,ensure_ascii=False))
    return r
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv==[sys.argv[0],'test']
        r=apply(Path(__file__).resolve().parent/'lp_src/generated')
    else:
        path=Path(os.environ['SIM_SOURCE'])/'generated'
        assert path.resolve().parent.parent==Path(os.environ['HOST_TMP']).resolve()
        assert str(path.resolve()).startswith('/tmp/ij_lp_rank.')
        r=apply(path,True)
    print('Scene 5 collision repair:',OLD,'to',r[INDEX]['digest'],flush=True)
