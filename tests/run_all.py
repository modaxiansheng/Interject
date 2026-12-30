"""Run the CPU tests: python tests/run_all.py [--slow]
No GPU, simulator, model or data is needed; Python 3.10 or later with numpy and Pillow, and bash.  Every test runs in its own process.
--slow adds the self-tests of the experiment analyses, and the slower benchmark tests; about 12 minutes in all."""
import glob, os, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RC = "robocasa365/tests/"
FAST = [[os.path.relpath(f, ROOT)] for f in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py")))]
FAST += [[RC + "test_requeue_cpu.py", "{tmp}"], [RC + "test_dead.py"], [RC + "test_loud.py"], [RC + "test_refuse.py"], [RC + "cpu_rc_test.py"], [RC + "cpu_timing_test.py"], ["robocasa365/pairs/strict_rc_vpg.py"],
         ["robotwin/tests/test_rules.py", "{tmp}"], ["robotwin/closed_loop/gate_vpg.py"]]
SLOW = [["experiments/transfer/analyze.py", "selftest"], ["experiments/object_positions/analyze_obj.py", "selftest"], ["experiments/training_signal/analyze.py", "selftest"], ["libero_pro/gate/final_tau.py", "selftest"],
        ["robocasa365/tests/test_rule_cpu.py"], ["robocasa365/tests/test_any_cpu.py"], ["robotwin/tests/test_launch_fake.py", "{tmp}"], ["robotwin/tests/test_node_fake.py", "{tmp}"]]


def main():
    bad = []; t0 = time.time(); jobs = FAST + (SLOW if "--slow" in sys.argv[1:] else [])
    with tempfile.TemporaryDirectory(prefix="interject_tests_") as d:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SUP_", "VIS_", "VPG_", "VCL_", "UNI_", "INTERJECT_"))}      # settings of a real run must not change the tests
        env.update(INTERJECT_ROOT=ROOT, INTERJECT_DATA=os.path.join(d, "data"), INTERJECT_RUNS=os.path.join(d, "runs"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        for i, j in enumerate(jobs):
            tmp = os.path.join(d, str(i)); os.makedirs(tmp); t = time.time()
            r = subprocess.run([sys.executable] + [x.replace("{tmp}", tmp) for x in j], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True)
            print("%-4s %6.1f s  %s" % ("ok" if r.returncode == 0 else "FAIL", time.time() - t, " ".join(j).replace(" {tmp}", "")), flush=True)
            if r.returncode: bad.append(j[0]); print(r.stdout[-3000:], flush=True)
    print("%d of %d passed in %.0f s" % (len(jobs) - len(bad), len(jobs), time.time() - t0)); sys.exit(1 if bad else 0)


if __name__ == "__main__": main()
