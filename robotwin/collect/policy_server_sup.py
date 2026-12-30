"""LingBot-VLA policy server of the supervisor experiments (a separate file: it imports XPolicyLab/setup_policy_server_shared.py and changes nothing there).

It adds one thing to the shared server (one copy of the weights, sessions and random numbers separated by evaluation_id): the policy noise can be set by a request.
  After func_name="sup_set_noise", obs={"key": <noise key>, "idx": <first index>} every get_action of this session first sets
  torch.manual_seed / np.random.seed / random.seed to rt_common.noise_seed(key, idx), then idx += 1.
  So the same state + the same (key, index) always gives the same action chunk; branches, added repeats and resumed runs are reproducible and independent of other sessions of the process.
  A session that never called sup_set_noise behaves exactly as with the shared server.
Usage as setup_policy_server.py (--config_path ... --overrides port=... ...). node.py starts it; it listens on 127.0.0.1 only.
"""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
XPL = os.environ.get("RT_XPL") or os.environ["XPOLICYLAB_ROOT"]
for p in (HERE, XPL):
    if p not in sys.path: sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import setup_policy_server_shared as SH  # noqa: E402  imported as it is
import rt_common as RC  # noqa: E402


class SupProxy(SH._ModelProxy):
    def __getattr__(self, name):
        if name == "sup_set_noise":
            sess = SH._CUR.get(); owner = object.__getattribute__(self, "_owner")
            if sess is None: raise AttributeError(name)

            def call(obs=None):
                return owner.set_noise(sess, obs or {})
            return call
        return super().__getattr__(name)


class SupServer(SH.SharedPolicyServer):
    def setup_shared(self, base_model, rng0):
        super().setup_shared(base_model, rng0)
        self.model = SupProxy(self)
        self.n_seeded = 0

    def set_noise(self, sess, obs):
        with self._tlock:
            sess.noise_key = str(obs["key"]); sess.noise_idx = int(obs.get("idx", 0))
        return {"key": sess.noise_key, "idx": sess.noise_idx}

    def run(self, sess, name, fn, args):
        if name in ("get_action", "get_action_batch", "infer") and getattr(sess, "noise_key", None) is not None:
            s = RC.noise_seed(sess.noise_key, sess.noise_idx); sess.noise_idx += 1; self.n_seeded += 1

            def seeded(*a):
                torch.manual_seed(s); np.random.seed(s % (2 ** 32)); random.seed(s)
                return fn(*a)
            return super().run(sess, name, seeded, args)
        return super().run(sess, name, fn, args)


def main(cfg):
    if str(cfg.get("host", "127.0.0.1")) not in ("127.0.0.1", "localhost"):
        raise SystemExit("REFUSE: listens on 127.0.0.1 only")
    policy_name = cfg.get("policy_name")
    model = SH.eval_function_decorator(f"XPolicyLab.policy.{policy_name}.model", "Model")(cfg)
    torch.cuda.synchronize(); rng0 = SH._get_rng()
    for a in SH._PER_SESSION_ATTRS:
        if not hasattr(model, a): raise RuntimeError(f"model has no attribute {a}")
    SH._log(f"MODEL_READY (sup noise-seeded server) policy={policy_name} pid={os.getpid()} cuda_dev={torch.cuda.current_device()}")
    server = SupServer(model, SH.PolicyServerConfig(host="127.0.0.1", port=int(cfg["port"]), ws_ping_interval_s=cfg.get("ws_ping_interval_s", 20.0),
                                                    ws_ping_timeout_s=cfg.get("ws_ping_timeout_s", 20.0)))
    server.setup_shared(model, rng0)
    try:
        SH.asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        SH._log("shutdown")


if __name__ == "__main__":
    main(SH.parse_args_and_config())
