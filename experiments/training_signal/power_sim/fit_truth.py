"""Fits the 8-class truth model once and stores it for power_cv.py: $INTERJECT_RUNS/training_signal/power/fit8.pkl (CPU, a few minutes)."""
import os, pickle
from common import *
import truth
D = load(); O, m, arm = [D[k] for k in ("O", "m", "arm")]; pk = WORK + "/power/fit8.pkl"; os.makedirs(os.path.dirname(pk), exist_ok=True)
if not os.path.exists(pk): pickle.dump(max((truth.fit(O.sum(-1), np.where(m, 2, 0), m, arm, 8, 200, s) for s in range(3)), key=lambda f: f[3]), open(pk, "wb"))
print("FIT_OK", pk)
