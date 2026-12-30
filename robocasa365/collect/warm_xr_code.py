# Copies the policy's modeling code into this node's transformers cache once, BEFORE the 16 servers start (they raced on the copy: "module ... has no attribute MiBoTForActionGeneration"). Loads no weights.
import json, os, sys
from transformers.dynamic_module_utils import get_class_from_dynamic_module
m = sys.argv[1]
for c in sorted(set(json.load(open(os.path.join(m, "config.json")))["auto_map"].values())): print("XR_CODE_CACHED", get_class_from_dynamic_module(c, m).__name__, flush=True)
