"""g_any.py <script.py> args... : runs a RoboTwin worker (collect/gen_branches_vpg_c.py, controls/rule_rt.py, closed_loop/cl_vpg_rt.py) unchanged after installing rt_guard.
For the generation, supervisor and rule arms: insert this file before the script in the worker's command line."""
import os, runpy, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import rt_guard
rt_guard.install(); sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name="__main__")
