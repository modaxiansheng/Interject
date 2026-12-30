"""LIBERO-PRO evaluation of the plain policy (released pi0.5 weights, no supervisor). One JSON line per episode; can be resumed.
  * Episodes come from a CSV table with the columns id,suite,task,init_state,env_seed,max_steps. max_steps is the step limit of the suite.
  * The torch seed is set before each episode to policy_seed = crc32(id) and is written to the record.
  * --gpu is the physical GPU number. Rendering and inference both stay on that GPU; the program checks this and exits if it is not the case.
  * Success is the "terminated" flag returned by env.step.
Environment: RPENT_ROOT, PI05_CHECKPOINT_PATH (folder with model.safetensors and model.safetensors.sha256), LIBERO_CONFIG_PATH.
Usage: evaluate_policy.py --jobs J.csv --out O.jsonl --gpu N --shard K/M --tag smoke|full"""
import argparse, csv, hashlib, json, os, subprocess, sys, time, traceback, zlib
import numpy as np

CODE_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def own_gpu_use():
    """GPUs used by this process and its children, {gpu_index: [pid, ...]}, from nvidia-smi pmon (includes rendering processes), and an error text or None."""
    me = os.getpid(); kids = {me}
    try:
        out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=20).stdout
        rel = [tuple(map(int, l.split())) for l in out.splitlines() if l.strip()]
        grew = True
        while grew:
            grew = False
            for pid, ppid in rel:
                if ppid in kids and pid not in kids: kids.add(pid); grew = True
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], capture_output=True, text=True, timeout=30, check=True).stdout
    except Exception as e:  # noqa: BLE001
        return None, repr(e)
    use = {}
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 3 and f[0].isdigit() and f[1].isdigit() and int(f[1]) in kids: use.setdefault(int(f[0]), []).append(int(f[1]))
    return use, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--tag", required=True, choices=["smoke", "full"])
    a = ap.parse_args(); k, m = map(int, a.shard.split("/"))
    rows = list(csv.DictReader(open(a.jobs, encoding="utf-8")))[k::m]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: r = json.loads(l)
            except ValueError: continue
            if not r.get("program_error"): done.add(r["id"])
    rows = [r for r in rows if r["id"] not in done]
    print("shard %s: %d to run, %d already done" % (a.shard, len(rows), len(done)), flush=True)
    if not rows: print("WORKER_END", flush=True); return
    # Stay on one GPU. CUDA_VISIBLE_DEVICES is not used, because an assertion in robosuite does not fit the EGL/CUDA device mapping (see env_server.py in RPent).
    # MUJOCO_EGL_DEVICE_ID and torch.cuda.set_device are used instead. Exit if the mapping cannot be made.
    for v in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID"): os.environ.pop(v, None)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    sys.path.insert(0, os.environ["RPENT_ROOT"])
    from robots.libero.env_server import make_env
    from rpent.utils.egl import configure_egl_device
    configure_egl_device(a.gpu)
    if os.environ.get("MUJOCO_EGL_DEVICE_ID") is None: raise SystemExit("EGL_PIN_FAILED: rendering cannot be fixed to GPU %d; exit (model not loaded)" % a.gpu)
    print("gpu %d -> MUJOCO_EGL_DEVICE_ID=%s" % (a.gpu, os.environ["MUJOCO_EGL_DEVICE_ID"]), flush=True)
    import torch
    torch.cuda.set_device(a.gpu)
    from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS, build_model_cfg
    from rlinf.models.embodiment.openpi import get_model
    wdir = os.environ["PI05_CHECKPOINT_PATH"]; wfile = os.path.join(wdir, "model.safetensors")
    weights = {"repo": "RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT", "file": wfile, "bytes": os.path.getsize(wfile),
               "sha256": open(wfile + ".sha256").read().split()[0]}
    cfg = build_model_cfg(model_path=wdir, emb_cfg=PI05_EMBODIMENTS["libero"])
    model = get_model(cfg, torch_dtype=None).cuda().eval()
    print("model ready on cuda:%d" % torch.cuda.current_device(), flush=True)
    checked = False
    inference_checked = False
    for r in rows:
        uid, suite, task, state, seed, cap = r["id"], r["suite"], int(r["task"]), int(r["init_state"]), int(r["env_seed"]), int(r["max_steps"])
        pseed = zlib.crc32(uid.encode()); t1 = time.time()
        rec = {"id": uid, "tag": a.tag, "suite": suite, "perturbation": suite.split("_")[2], "task": task, "init_state": state, "env_seed": seed,
               "max_steps": cap, "cond": "released_no_takeover", "policy_seed": pseed, "gpu": a.gpu, "weights": weights, "code_sha256": CODE_SHA,
               "task_files": os.environ.get("LIBERO_CONFIG_PATH", ""), "time": time.strftime("%F %T")}
        env = None
        try:
            torch.manual_seed(pseed); torch.cuda.manual_seed_all(pseed); np.random.seed(pseed % (2**32))
            env = make_env(task, seed, suite_name=suite, max_episode_steps=10000)
            obs, _ = env.reset()
            if not checked:
                use, err = own_gpu_use(); checked = True
                print("gpu use by this worker:", use, err, flush=True)
                if not use or set(use) != {a.gpu}: raise SystemExit("WRONG_GPU: this process is on GPU %s but must only be on %d; exit" % (use, a.gpu))
            rec["instruction"] = str(obs["task_descriptions"][0]); steps = 0; success = False; plan = []
            while not success and steps < cap:
                if not plan:
                    o = {"main_images": np.asarray(obs["main_images"]).astype(np.uint8), "wrist_images": np.asarray(obs["wrist_images"]).astype(np.uint8),
                         "extra_view_images": None, "states": np.asarray(obs["states"], dtype=np.float32), "task_descriptions": [str(obs["task_descriptions"][0])]}
                    with torch.no_grad():
                        actions, _ = model.predict_action_batch(o, mode="eval")
                    if not inference_checked:
                        use, err = own_gpu_use()
                        print("post-inference device check",use,err,flush=True)
                        if not use or set(use) != {a.gpu}:
                            raise SystemExit("WRONG_GPU: failed post-inference device check")
                        inference_checked = True
                    plan = list(actions.detach().cpu().numpy().astype(np.float32)[0])
                obs, _, term, trunc, _ = env.step(np.asarray(plan.pop(0), dtype=np.float32)[None]); steps += 1
                if bool(np.asarray(term).any()): success = True
            rec.update(success=bool(success), steps=steps, program_error=None)
        except SystemExit: raise
        except Exception as error:  # noqa: BLE001  a program error is not a task failure; the episode is run again on resume
            print("EPISODE_ERROR", uid, repr(error)[:200],flush=True)
            rec.update(success=None, program_error=repr(error)[:300], traceback=traceback.format_exc()[-1200:])
        finally:
            try: env.env.close()
            except Exception: pass  # noqa: BLE001
        rec["wall_s"] = round(time.time() - t1, 1)
        rec["gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        with open(a.out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({x: rec.get(x) for x in ("id", "success", "steps", "wall_s", "program_error")}, ensure_ascii=False), flush=True)
    print("WORKER_END", flush=True)


if __name__ == "__main__":
    main()
