"""Shared policy server (an added file; setup_policy_server.py, model_server.py and the policy code of XPolicyLab are not changed).

Purpose: one process loads one copy of the LingBot-VLA weights (about 9.9 GB of GPU memory) and serves several RoboTwin evaluation processes at the same time.

How it stays equal to one server per task:
  1. Sessions. The evaluation_id of each websocket frame (unique per evaluation process) selects a session.
     Each session holds a shallow copy (copy.copy) of the policy wrapper Model. Weights, processor and configuration are shared;
     observation_window, _latest_env_idx_list, task_name and default_prompt are separate.
     task_name / default_prompt come from the prepare_case metadata of the session, which the evaluation script sends in every episode.
     The effect is the same as passing task_name to a separate server (the real prompt is the instruction in the observation; default_prompt is only a fallback).
  2. Random numbers. sample_actions of LingBot draws its initial noise with torch.randn on the GPU (global CUDA stream).
     The state of all generators (python random, numpy, torch CPU, torch CUDA) is saved after the model is loaded and before the server listens.
     Every new session starts from this state; it is restored before each call of a model method and saved again after it.
     A session therefore sees the same random numbers as with a freshly started server of its own.
  3. Serial calls. All model calls run under the asyncio model lock of the original server, plus a thread lock.
     Calls of different sessions never overlap; the computation of the model is unchanged.
  4. update_obs and get_action of one session are two requests, and requests of other sessions may come between them.
     observation_window is kept per session, so get_action always reads the last observation of its own session.
Optional: if XPL_TRACE_DIR is set, the module xpl_trace is imported, which logs hashes of observations and actions. It was used for checks only and is not part of this repository; leave the variable unset.
Usage as setup_policy_server.py (--config_path ... --overrides key=value ...); task_name can be anything, for example "shared".
"""
import asyncio
import contextvars
import copy
import hashlib
import json
import os
import random
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from setup_policy_server import eval_function_decorator, parse_args_and_config  # noqa: E402  original file, used as it is
from client_server.ws.model_server import PolicyServer, PolicyServerConfig  # noqa: E402

_CUR = contextvars.ContextVar("xpl_shared_session", default=None)
_PER_SESSION_ATTRS = ("observation_window", "_latest_env_idx_list", "task_name", "default_prompt")


def _get_rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())


def _set_rng(st):
    random.setstate(st[0]); np.random.set_state(st[1]); torch.set_rng_state(st[2]); torch.cuda.set_rng_state(st[3])


def _copy_rng(st):
    return (st[0], copy.deepcopy(st[1]), st[2].clone(), st[3].clone())


def _log(msg):
    print(f"[shared {time.strftime('%F %T')}] {msg}", flush=True)


class _Session:
    def __init__(self, key, base_model, rng0):
        self.key = key
        self.view = copy.copy(base_model)          # shallow copy: weights and other large objects are shared
        self.view.observation_window = None
        self.view._latest_env_idx_list = [0]
        self.view.task_name = None
        self.view.default_prompt = None
        self.view._xpl_session_key = key      # only for the check log (xpl_trace tells sessions apart by it)
        self.rng = _copy_rng(rng0)
        self.calls = 0
        self.task = None
        self.created = time.time()
        self.last = time.time()


class _ModelProxy:
    """The model given to PolicyServer: passes a method call to the view of the session of the current frame and switches the random state around it."""

    def __init__(self, owner):
        object.__setattr__(self, "_owner", owner)

    def __getattr__(self, name):
        sess = _CUR.get()
        if sess is None:
            raise AttributeError(name)
        attr = getattr(sess.view, name)
        if not callable(attr):
            return attr
        owner = self._owner

        def call(*args):
            return owner.run(sess, name, attr, args)
        return call


class SharedPolicyServer(PolicyServer):
    def setup_shared(self, base_model, rng0):
        self._base = base_model
        self._rng0 = rng0
        self._sessions = {}
        self._tlock = threading.Lock()
        self._conn = 0
        self.model = _ModelProxy(self)

    def _session_for(self, key):
        s = self._sessions.get(key)
        if s is None:
            s = self._sessions[key] = _Session(key, self._base, self._rng0)
            _log(f"NEW_SESSION {key} sessions={len(self._sessions)}")
        return s

    def run(self, sess, name, fn, args):
        # runs in a worker thread; the caller already holds the asyncio model lock of the server, the thread lock is an additional safeguard
        with self._tlock:
            if name == "prepare_case" and args and isinstance(args[0], dict) and args[0].get("task_name"):
                t = str(args[0]["task_name"])
                if sess.task is None:
                    sess.task = t
                    sess.view.task_name = t
                    sess.view.default_prompt = t   # same as default_prompt = task_name in Model.__init__ of a separate server (deploy.yml sets no prompt)
                    _log(f"SESSION_TASK {sess.key} task={t}")
                elif sess.task != t:
                    raise RuntimeError(f"session {sess.key} task changed {sess.task} -> {t}")
            if name in ("get_action", "get_action_batch", "infer") and sess.task is None:
                raise RuntimeError(f"session {sess.key}: inference before prepare_case (task unknown)")
            _set_rng(sess.rng)
            try:
                return fn(*args)
            finally:
                sess.rng = _get_rng()
                sess.calls += 1
                sess.last = time.time()

    async def _execute_frame(self, frame):
        sess = self._session_for(str(frame.evaluation_id))
        tok = _CUR.set(sess)
        try:
            return await super()._execute_frame(frame)
        finally:
            _CUR.reset(tok)

    async def _handle_connection(self, websocket):
        self._conn += 1
        _log(f"CONN_OPEN active={self._conn}")
        try:
            await super()._handle_connection(websocket)
        finally:
            self._conn -= 1
            _log(f"CONN_CLOSE active={self._conn}")
            # free the observation buffer of sessions idle for more than 30 minutes (the session is kept, so that a client that reconnects does not get a new random stream)
            now = time.time()
            for s in self._sessions.values():
                if now - s.last > 1800:
                    s.view.observation_window = None


def main(cfg):
    if cfg.get("protocol", "ws") != "ws":
        raise ValueError("shared server only supports ws")
    if os.environ.get("XPL_TRACE_DIR"):
        import xpl_trace  # noqa: F401  for checks: only logs hashes, does not change the computation
    policy_name = cfg.get("policy_name")
    model = eval_function_decorator(f"XPolicyLab.policy.{policy_name}.model", "Model")(cfg)
    torch.cuda.synchronize()
    rng0 = _get_rng()   # random state after loading = state of a separate server at its first request
    for a in _PER_SESSION_ATTRS:
        if not hasattr(model, a):
            raise RuntimeError(f"model has no attribute {a}; shared wrapper does not know this policy")
    _log(f"MODEL_READY policy={policy_name} rng_cuda_sha={hashlib.sha256(rng0[3].numpy().tobytes()).hexdigest()[:16]} pid={os.getpid()}")
    server = SharedPolicyServer(model, PolicyServerConfig(
        host=cfg.get("host", "127.0.0.1"), port=int(cfg["port"]),
        ws_ping_interval_s=cfg.get("ws_ping_interval_s", 20.0), ws_ping_timeout_s=cfg.get("ws_ping_timeout_s", 20.0)))
    server.setup_shared(model, rng0)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        _log("shutdown")


if __name__ == "__main__":
    main(parse_args_and_config())
