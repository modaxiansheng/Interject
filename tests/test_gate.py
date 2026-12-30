"""The decision rule: interrupt only if the best action other than "continue" beats "continue" by more than tau.
Usage: python tests/test_gate.py   (or pytest)"""
import os, sys
LP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libero_pro")
sys.path[:0] = [os.path.join(LP, "closed_loop"), os.path.join(LP, "gate")]
import uni_gate as G, uni_gate_vpg as V
INF = float("inf")
MENU = [{"action": "continue"}, {"action": "retry"}, {"action": "pregrasp", "object": "bowl"}, {"action": "rephrase", "instruction": "y"}]


def test_margin_must_exceed_tau():
    assert V.choose(MENU, [0.0, 1.0, 3.0, 2.0], 2.9) == (2, 3.0)
    assert V.choose(MENU, [0.0, 1.0, 3.0, 2.0], 3.0) == (0, 3.0)      # equal to tau is not enough


def test_infinite_tau_is_the_plain_policy():
    for scores in ([0, 1, 9, 2], [5, 1, 9, 2], [-100, 100, 100, 100]): assert V.choose(MENU, scores, INF)[0] == 0
    assert V.choose(MENU, [5, 1, -9, 2], -INF)[0] == 3                  # tau = -inf always interrupts


def test_pregrasp_needs_the_camera_gate():
    assert G.choose(MENU, [0, 1, 9, 2], 0)[0] == 3                      # uni_gate: pregrasp may not be chosen
    assert V.choose(MENU, [0, 1, 9, 2], 0)[0] == 2                      # uni_gate_vpg: camera-based pregrasp may be chosen


def test_bad_input_is_refused():
    for acts, scores in ((MENU, [0, float("nan"), 0, 0]), (MENU[1:], [0, 0, 0]), (MENU, [0])):
        for gate in (G, V):
            try: gate.choose(acts, scores, 0)
            except ValueError: continue
            raise AssertionError("should refuse %s" % (scores,))
    try: V.strip_cands({"pregrasp": ["black bowl"]})
    except ValueError: return
    raise AssertionError("object names from the simulator should be refused")


def test_self_tests_of_the_modules(): G.selftest(); V.selftest()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
