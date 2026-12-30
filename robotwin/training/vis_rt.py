"""Bind training and offline scoring to the exact image sources of one fold.

Run via run.sh. VIS_MODE is image or text. Both use the same supervised trainer
and the same menu and tokenization code as the server.
"""

import json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import rules as U  # noqa: E402

os.environ["VIS_P"] = U.C + "/libero_pro"
sys.path.insert(0, U.RT + "/closed_loop")
import vis_sup_rtv as V  # noqa: E402

if not os.environ.get("RTT_DATA"):
    sys.exit(
        "Missing fold input. Run bash robotwin/training/run.sh plan for the supported entry point."
    )
VEND = V.P + "/sup"
DATA = os.path.abspath(os.environ["RTT_DATA"])
V.GEN["rtv"] = json.load(open(DATA + "/stats.json"))["crossfit"]["sources"]


def cover():
    ix = V.img_index("rtv")
    n = miss = 0
    for f in ("pairs_train", "pairs_val", "groups_train", "groups_val", "states_val"):
        for l in open("%s/%s.jsonl" % (DATA, f), encoding="utf-8"):
            n += 1
            miss += [k for k, _ in ix.get(V.row_key(json.loads(l)), [])] != sorted(U.CAMS)
    print("IMG_COVER rows %d missing %d checkpoints indexed %d" % (n, miss, len(ix)))
    return bool(miss) or not n


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "score", "cover"):
        sys.exit("train | score | cover")
    if sys.argv[1] == "cover":
        sys.exit(cover())
    if sys.argv[1] == "train" and os.path.abspath(sys.argv[sys.argv.index("--data") + 1]) != DATA:
        sys.exit("--data differs from RTT_DATA")
    sys.path.insert(0, VEND)
    import train_sup

    print("trainer", train_sup.__file__, "sources", len(V.GEN["rtv"]), flush=True)
    sys.argv = [V.__file__, sys.argv[1], "rtv"] + sys.argv[2:]
    V.main()


if __name__ == "__main__":
    main()
