"""obj.py <p1|p2> train --fold F --seed S --out DIR [--smoke N]     ../transfer/lto.py itself, run on the data of that version (it still refuses any recipe difference from the pilot)
obj.py <p1|p2> score lpv <model> <adapter> <out.jsonl> <states>   the unchanged scorer vis_sup_lpv.py
Only differences from P0: the data root and three more allowed prompt lines."""
import runpy, sys
import obj_common as O
ver, cmd = sys.argv[1:3]; O.C.H = O.root(ver); O.allow_object_lines()
if cmd == "train": sys.argv = ["lto.py"] + sys.argv[3:]; runpy.run_path(O.LTO_CODE + "/lto.py", run_name="__main__")
elif cmd == "score": import vis_sup_lpv; sys.argv = ["vis_sup_lpv.py"] + sys.argv[2:]; vis_sup_lpv.main()
else: raise SystemExit("train or score")
