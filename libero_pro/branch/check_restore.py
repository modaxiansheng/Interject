"""Check that a snapshot can be restored exactly (a check of the method, not a benchmark result). Uses the environment and the snapshots of br_env.
For each (suite, task, init_state):
  trunk  - the frozen pi0.5 policy runs alone until success or the step limit. A snapshot (simulator, fixtures, Python state, actions not yet
           executed, number of policy calls) is taken at step 0 and then every CK steps.
  replay - restore the snapshot and continue with the same noise seeds: should reproduce the trunk step by step.
  fresh  - restore the snapshot and continue with other noise seeds: the policy simply tries again (a placebo branch).
One line per snapshot. eq_*: for task 0 of a suite, the subprocess environment of the evaluation is reset once and compared with the in-process environment.
Usage: BR_GPU=<gpu> [BR_SHARD=k/n] [BR_CK=60] [BR_DUMP=<folder for images that differ>] python check_restore.py <text file, one "suite task init_state" per line> <out.jsonl>
"""
import json, os, sys, time
import numpy as np
import br_env as BE
LIMIT = {"libero_goal": 300, "libero_spatial": 220, "libero_10": 520, "libero_object": 280}
CK = int(os.environ.get("BR_CK", "60")); SEED0 = 20261216


def main():
    gpu = int(os.environ["BR_GPU"]); k, n = map(int, os.environ.get("BR_SHARD", "0/1").split("/")); BE.setup(gpu)
    import torch
    torch.cuda.set_device(gpu)
    from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS, build_model_cfg
    from rlinf.models.embodiment.openpi import get_model
    jobs = [l.split() for l in open(sys.argv[1]) if l.strip()][k::n]; out = sys.argv[2]; done = set()
    if os.path.exists(out):
        for l in open(out):
            r = json.loads(l); done.add((r["suite"], r["task"], r["seed"]))
    model = get_model(build_model_cfg(model_path=os.environ["PI05_CHECKPOINT_PATH"], emb_cfg=PI05_EMBODIMENTS["libero"]), torch_dtype=None).cuda().eval()
    print("model ready", flush=True)
    img = lambda o: np.asarray(o["main_images"])[0].astype(np.int16)
    LOG = {"mode": None, "calls": {}, "first": None}

    def infer(obs, n_call, offset):
        o = {"main_images": np.asarray(obs["main_images"]).astype(np.uint8), "wrist_images": np.asarray(obs["wrist_images"]).astype(np.uint8),
             "extra_view_images": None, "states": np.asarray(obs["states"], dtype=np.float32), "task_descriptions": [str(obs["task_descriptions"][0])]}
        torch.manual_seed(SEED0 + offset + n_call); torch.cuda.manual_seed_all(SEED0 + offset + n_call)
        with torch.no_grad():
            actions, _ = model.predict_action_batch(o, mode="eval")
        a = actions.detach().cpu().numpy().astype(np.float32)[0]; key = (offset, n_call)
        if LOG["mode"] == "trunk": LOG["calls"][n_call] = (a.copy(), o["main_images"][0].astype(np.int16), o["wrist_images"][0].astype(np.int16), o["states"].copy())
        elif LOG["mode"] == "replay" and LOG["first"] is None and n_call in LOG["calls"]:
            ta, ti, tw, ts = LOG["calls"][n_call]; da = float(np.abs(a - ta).max())
            if da > 0: LOG["first"] = {"n_call": n_call, "action_maxdiff": da, "in_img_maxdiff": int(np.abs(o["main_images"][0].astype(np.int16) - ti).max()),
                                       "in_wrist_maxdiff": int(np.abs(o["wrist_images"][0].astype(np.int16) - tw).max()), "in_state_maxdiff": float(np.abs(o["states"] - ts).max())}
            if da > 0 and os.environ.get("BR_DUMP") and LOG["first"]["in_img_maxdiff"] > 5:
                from PIL import Image
                tag = os.path.join(os.environ["BR_DUMP"], "%s_call%d_" % (LOG.get("name", "x"), n_call))
                Image.fromarray(ti.astype(np.uint8)).save(tag + "trunk.png"); Image.fromarray(o["main_images"][0]).save(tag + "replay.png")
                Image.fromarray(tw.astype(np.uint8)).save(tag + "trunk_wrist.png"); Image.fromarray(o["wrist_images"][0]).save(tag + "replay_wrist.png")
        return list(a)

    for suite, task, seed in jobs:
        task, seed = int(task), int(seed)
        if (suite, task, seed) in done: continue
        cap = LIMIT[suite.rsplit("_", 1)[0]]; t1 = time.time(); base = {"suite": suite, "task": task, "seed": seed, "cap": cap, "tag": "pilot_branch_fidelity2"}
        try:
            env = BE.make_inproc(task, seed, suite); obs, _ = env.reset(); base["reset_s"] = round(time.time() - t1, 1)
            eef = lambda: np.array(env.current_raw_obs[0]["robot0_eef_pos"], dtype=np.float64)
            if task == 0:   # compare state and image after a reset with the subprocess environment of the evaluation
                from robots.libero.env_server import make_env
                sub = make_env(task, seed, suite_name=suite, max_episode_steps=10000); so, _ = sub.reset()
                base["eq_reset_qpos_maxdiff"] = float(np.abs(np.array(sub.env.get_sim_state()[0]) - np.array(env.env.get_sim_state()[0])).max()); base["eq_reset_img_maxdiff"] = int(np.abs(img(so) - img(obs)).max())
                try: sub.env.close()
                except Exception: pass

            def rollout(obs, step0, plan, n_call, offset, saves=None):
                steps = step0; plan = list(plan); traj = []; success = False
                while steps < cap and not success:
                    if saves is not None and steps % CK == 0:
                        t = time.time(); saves.append({"step": steps, "snap": BE.snapshot(env), "plan": [a.copy() for a in plan], "n_call": n_call, "img": img(obs)}); saves[-1]["snap_s"] = time.time() - t
                    if not plan:
                        plan = infer(obs, n_call, offset); n_call += 1
                    obs, _, term, _, _ = env.step(np.asarray(plan.pop(0), dtype=np.float32)[None]); steps += 1
                    traj.append(eef()); success = bool(np.asarray(term).any())
                return success, steps, np.array(traj)

            LOG.update(mode="trunk", calls={}, first=None, name="%s_t%d" % (suite, task)); saves = []; ok_t, steps_t, traj_t = rollout(obs, 0, [], 0, 0, saves)
            for sv in saves:
                rec = dict(base, ck_step=sv["step"], trunk_success=ok_t, trunk_steps=steps_t, snap_s=round(sv["snap_s"], 3), n_py_objects=len(sv["snap"]["py"]))
                t = time.time(); BE.restore(env, sv["snap"]); rec["restore_s"] = round(time.time() - t, 3)
                rec["restore_state_maxdiff"] = float(np.abs(BE.mj_state(env) - sv["snap"]["mj"]).max())
                LOG.update(mode="replay", first=None); o = BE.restore(env, sv["snap"]); ok_r, steps_r, traj_r = rollout(o, sv["step"], sv["plan"], sv["n_call"], 0); LOG["mode"] = None; rec["replay_first_mismatch"] = LOG["first"]
                m = min(len(traj_r), len(traj_t) - sv["step"]); dev = np.linalg.norm(traj_r[:m] - traj_t[sv["step"]:sv["step"] + m], axis=1) if m else np.zeros(1)
                far = np.nonzero(dev > 0.001)[0]
                rec.update(replay_success=ok_r, replay_steps=steps_r, replay_max_dev=float(dev.max()), replay_first_dev_gt_1mm=int(far[0]) if len(far) else None)
                o = BE.restore(env, sv["snap"]); ok_f, steps_f, _ = rollout(o, sv["step"], sv["plan"], sv["n_call"], 100000)
                rec.update(fresh_success=ok_f, fresh_steps=steps_f, wall_s=round(time.time() - t1, 1))
                with open(out, "a") as f: f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
            try: env.env.close()
            except Exception: pass
        except Exception as error:
            import traceback
            with open(out, "a") as f: f.write(json.dumps(dict(base, error=repr(error)[:300], tb=traceback.format_exc()[-900:])) + "\n")
            print("ERROR", traceback.format_exc()[-900:], flush=True)
    print("WORKER_END", flush=True)


if __name__ == "__main__":
    main()
