"""Guarded copy of SAPIEN's official "rt" camera shader (made at run time from the installed files, which are left untouched).

Defect: for a pure black surface (base colour 0,0,0 and no specular, e.g. RoboTwin's "Black" pads) camera.rchit divides 0/0 lobe probabilities, takes no lobe and returns a next
ray with direction (0,0,0). If the driver reports a hit for it, the new origin is NaN. A ray with a NaN origin passes every box test, so it walks the whole scene; enough of them
make one camera dispatch exceed the GPU time limit -> VK_ERROR_DEVICE_LOST -> the OIDN denoiser waits for ever in its CUDA synchronisation (seen with NVIDIA driver 595.71.05).
Guard: a path ray whose origin has a NaN goes to the miss shader through an empty cull mask, payload unchanged. That is what the full walk returns (a NaN ray hits no triangle):
images with and without the guard are identical wherever the original returns. Every other ray, the undefined zero-direction rays included, is traced with its original arguments."""
import hashlib, os, shutil

FN = """
bool rtNanOrigin(vec3 o) { return any(greaterThan(floatBitsToUint(o) & 0x7fffffffu, uvec3(0x7f800000u))); }   // bit test: the compiler may drop isnan()
"""
REPS = {"ray.glsl": [("struct ShadowRay {", FN + "\nstruct ShadowRay {")],
        "camera.rgen": [("      traceRayEXT(tlas,\n                  rayFlags,\n                  0xff,", "      bool bad = rtNanOrigin(ray.origin);\n      traceRayEXT(tlas,\n                  rayFlags,\n                  bad ? 0x00 : 0xff,"),
                        ("                  ray.origin,\n                  tMin,\n                  ray.direction,\n", "                  bad ? vec3(0.0) : ray.origin,\n                  tMin,\n                  bad ? vec3(0.0, 0.0, 1.0) : ray.direction,\n")]}


def dsha(d): return hashlib.sha256("".join(hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))).encode()).hexdigest()[:16]


def make(dst):
    import sapien
    src = os.path.join(os.path.dirname(sapien.__file__), "vulkan_shader"); tmp = "%s.%d" % (dst, os.getpid()); shutil.rmtree(tmp, ignore_errors=True); shutil.copytree(src, tmp)
    for f, reps in REPS.items():
        p = os.path.join(tmp, "rt", f); s = open(p).read()
        for a, b in reps:
            if s.count(a) != 1: raise SystemExit("REFUSE: %s is not the known shader (%d x %r)" % (f, s.count(a), a[:40]))
            s = s.replace(a, b)
        open(p, "w").write(s)
    h = dsha(os.path.join(tmp, "rt"))
    try: os.rename(tmp, dst)
    except OSError: shutil.rmtree(tmp)
    if dsha(os.path.join(dst, "rt")) != h: raise SystemExit("REFUSE: %s is not the expected guarded shader" % dst)
    return os.path.join(dst, "rt"), h, dsha(os.path.join(src, "rt"))


def install():
    import sapien
    orig = sapien.render.set_camera_shader_dir; path, h, h0 = make(os.environ["RT_WORK"] + "/rt_guard_nanorigin")
    def f(name):
        if name != "rt": raise SystemExit("REFUSE: unexpected shader %r" % name)
        return orig(path)
    sapien.render.set_camera_shader_dir = f; print("RT_GUARD nan-origin shader sha %s official %s" % (h, h0), flush=True); return h, h0
