# calibrate.py unchanged, but the camera-based pregrasp may be chosen. Same arguments; CAL_PG=0 gives exactly calibrate.py (no pregrasp).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uni_gate
if os.environ.get("CAL_PG", "1") == "1": uni_gate.ALLOWED = uni_gate.ALLOWED + ("pregrasp",)
import calibrate; calibrate.main()
