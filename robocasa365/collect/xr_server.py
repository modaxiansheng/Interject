"""Server of the Xiaomi-Robotics-1 policy. Same protocol as deploy/server.py of the Xiaomi-Robotics-1 repository (4-byte length + pickle, as in deploy/client.py), with two differences:
  1) a request may hold "sup_seed" (integer): torch.manual_seed / cuda.manual_seed_all is called with it right before the forward pass, so the initial noise of the flow matching can be
     reproduced. Without sup_seed the behaviour is that of the original server (global random stream).
  2) one thread per connection; the forward passes run one after the other under a lock (seeding and forward pass are atomic), so one server can serve several simulator processes.
Listens on 127.0.0.1 only. The protocol uses pickle: do not expose the port.
Usage (policy environment; choose the GPU with CUDA_VISIBLE_DEVICES): python xr_server.py --model <Xiaomi-Robotics-1-RoboCasa365> --port 10186
"""
import argparse, os, pickle, socket, struct, threading, time, traceback

import torch
from transformers import AutoModel

LOCK = threading.Lock(); STATS = {"n": 0, "t": 0.0}


def recv_all(conn, n):
    data = b""
    while len(data) < n:
        p = conn.recv(n - len(data))
        if not p: return None
        data += p
    return data


def handle(model, conn):
    try:
        while True:
            h = recv_all(conn, 4)
            if not h: break
            raw = recv_all(conn, struct.unpack(">I", h)[0])
            if not raw: break
            req = pickle.loads(raw); seed = req.pop("sup_seed", None)
            data = {k: (v.to(device=model.device, dtype=model.dtype) if isinstance(v, torch.Tensor) and v.is_floating_point()
                        else v.to(device=model.device) if isinstance(v, torch.Tensor) else v) for k, v in req.items()}
            with LOCK:
                t0 = time.time()
                if seed is not None: torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
                with torch.no_grad(): out = model(**data)
                acts = out.actions.cpu(); STATS["n"] += 1; STATS["t"] += time.time() - t0
                if STATS["n"] % 200 == 0: print("requests %d avg_forward_ms %.1f max_mem_gib %.2f" % (STATS["n"], 1000 * STATS["t"] / STATS["n"], torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
            resp = pickle.dumps(acts); conn.sendall(struct.pack(">I", len(resp)) + resp)
    except Exception as e:  # noqa: BLE001
        print("connection error:", repr(e)[:200], flush=True); traceback.print_exc()
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--port", type=int, default=10186)
    a = ap.parse_args()
    print("Loading model...", flush=True)
    # attention: flash_attention_2 (default) or SUP_RC_XR_ATTN=sdpa if flash-attn is not installed (the model code supports it; the numbers are not bit-identical,
    # the records have the field xr_attn, and all data of one batch / both arms of one closed-loop comparison must use the same one)
    attn = os.environ.get("SUP_RC_XR_ATTN", "flash_attention_2")
    if attn == "sdpa":
        # The top class MiBoTForActionGeneration does not declare _supports_sdpa (its submodules do, and the attention functions follow config._attn_implementation),
        # so transformers refuses sdpa: set the flag on the classes of the same dynamic module that AutoModel uses, in this process only; the model files are not changed
        import json
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        import sys
        from transformers import PreTrainedModel
        cls = get_class_from_dynamic_module(json.load(open(os.path.join(a.model, "config.json")))["auto_map"]["AutoModel"], a.model)
        for v in list(vars(sys.modules[cls.__module__]).values()):   # the top class and the sub-model classes (DiT etc.)
            if isinstance(v, type) and issubclass(v, PreTrainedModel) and not getattr(v, "_supports_sdpa", False): v._supports_sdpa = True; print("sdpa flag set:", v.__name__, flush=True)
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, attn_implementation=attn, dtype=torch.bfloat16).cuda().to(torch.bfloat16).eval()
    print("Model loaded. attn=%s mem_gib %.2f" % (attn, torch.cuda.memory_allocated() / 2 ** 30), flush=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port)); srv.listen(64)
    print("SERVING 127.0.0.1:%d (seeded, threaded)" % a.port, flush=True)
    while True:
        c, _ = srv.accept(); threading.Thread(target=handle, args=(model, c), daemon=True).start()


if __name__ == "__main__":
    main()
