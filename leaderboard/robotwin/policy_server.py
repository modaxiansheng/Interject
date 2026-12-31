"""Frozen inference in a private UNIX socket. Inputs are 3 RGB views, joints, language and a noise seed."""
from pathlib import Path as P
import sys,os,socket,socketserver,io,json,traceback,time
from backend import build,stage
root=P(os.environ['L'])/'evort'
src=P(os.environ['Q'])/'assets'
CAM=('cam_head','cam_left_wrist','cam_right_wrist')
KEY=('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')
class Local(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            self.connection.settimeout(240)
            h=json.loads(self.rfile.readline(8192))
            assert 0<h['size']<=8*2**20
            buf=self.rfile.read(h['size']);t=time.monotonic()
            with np.load(io.BytesIO(buf),allow_pickle=False)as z:
                x={k:z[k]for k in z.files}
            assert x['joints'].shape==(14,)
            state=dict(zip(KEY,np.split(x['joints'],[6,7,13])))
            obs=dict(vision={k:{'color':x[k]}for k in CAM},state=state,instruction=h['prompt'],task_name=h['task'])
            torch.manual_seed(int(h['seed']))
            policy.update_obs(obs)
            result=policy.get_action()
            actions=np.stack([np.concatenate([v[k]for k in KEY])for v in result]).astype('<f4')
            assert actions.shape==(37,14)and np.isfinite(actions).all()
            a=dict(actions=actions.tolist(),seconds=round(time.monotonic()-t,4))
        except Exception as e:
            traceback.print_exc();a=dict(error=repr(e)[:230])
        self.wfile.write(json.dumps(a,allow_nan=False,separators=(',',':')).encode()+b'\n')
class Server(socketserver.UnixStreamServer):
    request_queue_size=24
if __name__=='__main__':
    model_dir=stage(root,src,False)
    policy=build(model_dir,False)
    import torch,numpy as np
    with Server(os.environ['EVO_SOCK'],Local)as sock:
        print('EVO READY',torch.cuda.get_device_name(),torch.__version__,torch.cuda.memory_allocated(),flush=True)
        sock.serve_forever()
