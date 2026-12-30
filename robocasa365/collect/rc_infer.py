"""Supervisor / candidate server for RoboCasa: runs main() of infer_sup.py with the prompts of sup_common replaced by the RoboCasa versions in this process (rc_common.patch_sup_common).
Same arguments as infer_sup.py (--model / --adapter / --port / --score / --eval-groups ...); environment: PY_SUP.
Usage (choose the GPU with CUDA_VISIBLE_DEVICES): python rc_infer.py --model <Qwen3.5-4B> --port 47821 [--adapter <folder with lora.pt>]
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc_common as RC  # noqa: E402

RC.patch_sup_common()
import infer_sup  # noqa: E402  (the version in this folder; rc_common puts it first on sys.path)

if __name__ == "__main__":
    infer_sup.main()
