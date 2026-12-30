"""CPU test of the requeue logic (rfx_common.supervise) with a stub child: python test_requeue_cpu.py <scratch dir>"""
import os, sys
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import rfx_common as X
D = sys.argv[1]; os.makedirs(D, exist_ok=True); stub = os.path.join(D, "stub.py"); cnt = os.path.join(D, "count"); mk = os.path.join(D, "RENDER_FAULT_PERSISTENT.0")
open(stub, "w").write("import os, sys\nopen(os.environ['CNT'], 'a').write('x')\nk, other = int(sys.argv[2]), int(sys.argv[3])\nsys.exit(77 if int(os.environ['RFX_ATTEMPT']) < k else other)\n")
def run(k, other, retry, marker=None):
    open(cnt, "w").close(); os.environ["CNT"] = cnt; X.RETRY = retry; rc = X.supervise(stub, [str(k), str(other)], 4 if marker is None else 7, marker); return rc, len(open(cnt).read())
assert run(1, 0, 2) == (0, 2); print("PASS one render fault: shard run again once, then exit 0")
assert run(2, 0, 2) == (0, 3); print("PASS two render faults: 3 runs, exit 0")
assert run(99, 0, 2) == (4, 3); print("PASS persistent fault, closed loop: 3 runs (1 + RFX_RETRY=2), then LOUD_STOP exit 4")
assert run(99, 0, 1, mk) == (7, 2) and os.path.exists(mk); print("PASS persistent fault, generator: 2 runs (RFX_RETRY=1), marker written, exit 7")
assert run(0, 0, 2, mk) == (0, 1) and not os.path.exists(mk); print("PASS a new start of the shard removes the old marker")
assert run(0, 7, 2) == (7, 1) and run(0, 3, 2) == (3, 1) and run(0, 1, 2) == (1, 1); print("PASS other exits (7 identity mismatch, 3 server dead, 1) pass through without a rerun")
