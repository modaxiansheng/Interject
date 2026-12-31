import collections, copy, zlib
import numpy as np
STEP_M = 0.05
STALL_CM = 1.5
STALL_WIN = 48
CAMERA_KEYS = ('video.robot0_agentview_left', 'video.robot0_agentview_right', 'video.robot0_eye_in_hand')

def stream_seed(stream, n_call):
    return (zlib.crc32(stream.encode()) + 7919 * int(n_call)) % (2 ** 31 - 1)

class PolicyState:
    """Client state of the loop in the policy's evaluation script (entry.evaluate_task): observation history and planned actions. copy() gives a copy that can advance on its own (the arrays are never changed in place)."""

    def __init__(self, obs=None, obs_history=4, obs_interval=2, to_state=None):
        self.h, self.iv = (obs_history, obs_interval)
        self.qlen = (obs_history - 1) * obs_interval + 1
        self.to_state = to_state
        self.img = {k: collections.deque(maxlen=self.qlen) for k in CAMERA_KEYS}
        self.st = collections.deque(maxlen=self.qlen)
        self.plan = collections.deque()
        self.last = None
        if obs is not None:
            self.push(obs)

    def push(self, obs):
        for k in CAMERA_KEYS:
            self.img[k].append(np.ascontiguousarray(obs[k], dtype=np.uint8))
        self.st.append(self.to_state(obs))
        self.last = obs

    def copy(self):
        c = PolicyState.__new__(PolicyState)
        c.h, c.iv, c.qlen, c.to_state = (self.h, self.iv, self.qlen, self.to_state)
        c.img = {k: collections.deque(v, maxlen=self.qlen) for k, v in self.img.items()}
        c.st = collections.deque(self.st, maxlen=self.qlen)
        c.plan = collections.deque(self.plan)
        c.last = self.last
        return c

    def history(self, sample_history):
        return (sample_history(self.st, self.h, self.iv), {k: sample_history(q, self.h, self.iv) for k, q in self.img.items()})

def proprio(obs):
    """Proprioception (part of the policy observation): end-effector position relative to the base, gripper qpos, base position."""
    return (np.asarray(obs['state.end_effector_position_relative'], dtype=np.float64).reshape(-1)[:3], np.asarray(obs['state.gripper_qpos'], dtype=np.float64).reshape(-1), np.asarray(obs['state.base_position'], dtype=np.float64).reshape(-1)[:3])

class Tracker:
    """Progress statistics from proprioception and the policy's own gripper commands only: displacement of end effector / base, open-close switches, policy calls. Has copy()."""

    def __init__(self, obs):
        e, g, b = proprio(obs)
        self.eef = [e]
        self.base = [b]
        self.width = float(np.sum(np.abs(g)))
        self.n_calls = 0
        self.n_switch = 0
        self.gcmd = 0.0

    def copy(self):
        c = Tracker.__new__(Tracker)
        c.eef = list(self.eef)
        c.base = list(self.base)
        c.width = self.width
        c.n_calls, c.n_switch, c.gcmd = (self.n_calls, self.n_switch, self.gcmd)
        return c

    def on_step(self, act, obs, scripted=False):
        e, g, b = proprio(obs)
        self.eef.append(e)
        self.base.append(b)
        self.width = float(np.sum(np.abs(g)))
        if not scripted:
            closed = float(act[6]) >= 0.5
            if closed != (self.gcmd >= 0.5):
                self.n_switch += 1
            self.gcmd = float(act[6])
        else:
            self.gcmd = float(act[6])

    def move_cm(self, seq, k):
        if len(seq) < 2:
            return 0.0
        return round(100 * float(np.linalg.norm(seq[-1] - seq[max(0, len(seq) - 1 - k)])), 2)

    def stalled(self, steps, last_ck):
        return steps >= STALL_WIN and steps - last_ck >= STALL_WIN and (self.move_cm(self.eef, STALL_WIN) < STALL_CM) and (self.move_cm(self.base, STALL_WIN) < STALL_CM)

    def observe(self, step, cap):
        """Observation used in the prompt (no simulator state)."""
        return {'progress': {'step': int(step), 'cap': int(cap), 'n_vla_calls': self.n_calls, 'eef_move_cm_48': self.move_cm(self.eef, 48), 'eef_move_cm_96': self.move_cm(self.eef, 96), 'base_move_cm_96': self.move_cm(self.base, 96), 'n_gripper_switch': self.n_switch}, 'gripper': {'closed': bool(self.gcmd >= 0.5), 'width': round(self.width, 4)}, 'eef': [round(float(v), 4) for v in self.eef[-1]], 'base': [round(float(v), 4) for v in self.base[-1]]}
