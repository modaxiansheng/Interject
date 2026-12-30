"""Shared by all scripts here.  P0 = the transfer experiment (read only, its modules are imported); P1 = P0 + object lines; P2 = P0 + object lines of another trunk.
Each version has its own root $INTERJECT_RUNS/object_positions/p1 or /p2 with the layout of $INTERJECT_RUNS/transfer (data/, runs/, smoke/), so lto.py runs unchanged once lto_common.H points there."""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); LTO_CODE = os.path.join(os.path.dirname(HERE), "transfer"); LP = os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(HERE)), "libero_pro"); sys.dont_write_bytecode = True
sys.path[:0] = [LTO_CODE, os.path.join(LP, "gate"), os.path.join(LP, "pairs"), os.path.join(LP, "sup")]
import lto_common as C  # noqa: E402
if C.CODE != LTO_CODE: raise SystemExit("unexpected lto_common")
LTO = C.H; OBJ = os.path.join(C.RUNS, "object_positions")      # working directories of P0 and of this experiment
VERSIONS = ("p1", "p2"); FILES = ("pairs_train", "groups_val", "states_out", "states_val")
HEADER = "Objects (offset from gripper in cm as dx, dy, dz; lift = height change since episode start):"
OBJ_LINES = [re.compile(x) for x in (r"Holding: (nothing \(by position check\)|[a-z][a-z0-9 ,'-]*)\.\Z", re.escape(HEADER) + r"\Z",
                                     r"  - [a-z][a-z0-9 ,'-]*: offset \([+-]\d+, [+-]\d+, [+-]\d+\), distance \d+ cm, lift [+-]\d+ cm\Z")]
# coordinate or length text in a candidate: finds the 39 of 1613 test states counted in the plan (12 / 4 / 12 / 11 in folds 2-5): 38 with coordinates and one ordinary length ("forward by 5-10 cm")
COORD = re.compile(r"offset|\bd[xyz]\b|[-+]?\d+(\.\d+)?\s*(cm|mm|centimet)|\([-+]?\d+\s*,", re.I)


def root(ver):
    if ver not in VERSIONS: raise SystemExit("version must be p1 or p2")
    return os.path.join(OBJ, ver)


def allow_object_lines():
    """The scorer and trainer check every prompt line against strict_lp_vpg.LINES; the three object patterns are added in this process only."""
    import strict_lp_vpg as S
    if OBJ_LINES[0] not in S.LINES: S.LINES.extend(OBJ_LINES)      # appended: validate() uses the position of the menu header


def has_coord(x): return any(COORD.search(l) for l in x["messages"][-1]["content"].split("\n") if l.startswith("  {"))
