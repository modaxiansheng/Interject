"""Trainer / offline scorer for RoboCasa365 with the camera pregrasp. Runs libero_pro/pairs/vis_sup_lpv.py unchanged (same losses, same encoder, same scoring);
its "lpv" bench means: pregrasp rows are kept and each prompt is only checked against the whitelist module, which is replaced here by strict_rc_vpg. Images come from RCV_IMG (local folder with the unpacked tars).
usage: VIS_MODE=image|text RCV_GEN='<glob>' RCV_IMG=<dir> python vis_sup_rcv.py train <train_sup args> | score <model> <adapter> <out> <groups...> | check <model> <groups> | cover <data dir>"""
import glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.normpath(os.path.join(H, "../..")); sys.path[:0] = [os.path.join(C, "robocasa365/pairs"), os.path.join(C, "libero_pro/pairs")]
import strict_rc_vpg as SV  # noqa: E402
sys.modules["strict_lp_vpg"] = SV
import vis_sup_lpv as VS  # noqa: E402
CAMS = ("agentview_left", "agentview_right", "eye_in_hand")


def img_index(bench):
    ix = {}; root = os.environ["RCV_IMG"]
    for f in sorted(glob.glob(os.environ["RCV_GEN"])):
        for l in open(f):
            r = json.loads(l)
            for c in r.get("checkpoints") or []:
                im = [(k, os.path.join(root, v)) for k, v in sorted((c.get("imgs") or {}).items())]
                if tuple(k for k, _ in im) == CAMS and all(os.path.isfile(p) for _, p in im): ix[(r["id"], int(c["step"]))] = im
    return ix


VS.img_index = img_index
if __name__ == "__main__":
    if sys.argv[1] == "cover":
        ix = img_index(""); R = [json.loads(l) for n in ("pairs_train", "pairs_val", "groups_val") for l in open(os.path.join(sys.argv[2], n + ".jsonl"))]; bad = sum(VS.row_key(x) not in ix for x in R)
        print("IMG_COVER rows", len(R), "missing", bad, "checkpoints indexed", len(ix)); sys.exit(bool(bad) or not R)
    sys.argv.insert(2, "lpv"); VS.main()
