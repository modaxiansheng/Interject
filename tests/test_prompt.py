"""The prompt of the supervisor: only whitelisted lines, no information from the simulator state, camera-based pregrasp in the menu.
Usage: python tests/test_prompt.py   (or pytest)"""
import json, os, sys
LP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libero_pro")
sys.path[:0] = [os.path.join(LP, "pairs"), os.path.join(LP, "gate"), os.path.join(LP, "sup")]
import strict_lp_vpg as P
VP = '{"action": "pregrasp", "object": "black bowl"}'
CANDS = {"rephrase": ["place the bowl on the plate"], "subgoal": ["grasp the bowl"], "vpregrasp": [VP]}
OBS = {"progress": {"step": 60, "cap": 300, "n_vla_calls": 12, "eef_move_cm_30": 0.4, "eef_move_cm_60": 5.0, "n_gripper_switch": 1}, "gripper": {"closed": True, "width": 0.02}, "eef": [0.1, 0.0, 1.0], "holding": "bowl_1",
       "objects": {"bowl_1": {"pos": [0.123, 0, 1], "rel": [0, 0, 0], "dist": 0.06, "lift": 0.1}}, "scene": {"names": {"bowl_1": "black bowl"}, "movable": ["bowl_1"]}}


def test_messages():
    m = P.messages("put the bowl on the plate", OBS, CANDS); s, u = (x["content"] for x in m); L = u.split("\n")
    assert [x["role"] for x in m] == ["system", "user"] and L[0] == 'Task instruction given to the policy: "put the bowl on the plate"' and L[-1] == "Your decision:"
    menu = [json.loads(l)["action"] for l in L if l.startswith("  {")]
    assert menu == ["continue", "retry", "rephrase", "subgoal", "pregrasp"], menu
    assert s.count("pregrasp (") == 1 and "Gripper moved 0.4 cm in the last 30 steps and 5.0 cm in the last 60 steps (looks stalled)." in L
    for word in ("Holding", "Objects", "offset", "lift", "0.123", "bowl_1"): assert word not in u, word      # object state of the simulator
    moved = dict(OBS, holding=None, objects={"cup_1": {"pos": [9, 9, 9], "rel": [1, 1, 1], "dist": 2.0, "lift": 0.0}}, scene={"names": {"cup_1": "cup"}, "movable": ["cup_1"]})
    assert P.messages("put the bowl on the plate", moved, CANDS) == m                                          # and it does not change the prompt


def test_no_camera_target_no_pregrasp():
    m = P.messages("x", OBS, dict(CANDS, vpregrasp=[])); assert '"pregrasp"' not in m[1]["content"]


def test_refusals():
    m = P.messages("x", OBS, CANDS); bad = dict(m[1], content=m[1]["content"].replace("Your decision:", "The goal is satisfied.\nYour decision:"))
    for f in (lambda: P.messages("x", OBS, dict(CANDS, pregrasp=["black bowl"])), lambda: P.messages("x", OBS, dict(CANDS, other=["y"])), lambda: P.validate([m[0], bad])):
        try: f()
        except ValueError: continue
        raise AssertionError("should refuse")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
