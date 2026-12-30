"""Render fix + frame health check for robosuite/RoboCasa EGL rendering. No source file is changed: call install() after robosuite is importable and before gym.make.

Defect: env.reset() with renderer="mjviewer" drops the old MjSim without freeing it. The old MjRenderContext sits in a reference cycle and is collected at an arbitrary later
moment; its __del__ calls mjr_freeContext while the NEW env's GL context is current. GL names (framebuffers, textures, lists) are small integers that repeat in every context, so the
live context loses its framebuffer; from then on mjr_readPixels writes nothing and np.empty() returns old heap memory as "image" and "depth".
Fix: free a context only while that very context is current, then make the previous one current again.
Check: every read goes into a buffer with a known fill; pixels that keep two different fills were never written. Also depth in [0, 1] and the framebuffer still exists.
On a fault: rebuild the MuJoCo render context, render again (max 2 times), else RenderFault (a SystemExit with code 7, so `except Exception` cannot swallow it).
Only the renderer's own buffers are looked at, never simulator state."""
import sys
import numpy as np
STATS = {"reads": 0, "faults": 0, "rebuilt": 0, "ctx_freed": 0, "ctx_freed_while_other_current": 0}
FILL = ((171, 13, 92), (84, 242, 163)); DFILL = (-7.0, -9.0); SEEN = set()


class RenderFault(SystemExit):
    def __init__(self, what): print("RENDER_FAULT", what, flush=True); super().__init__(7)


def install_free_fix():
    import robosuite.utils.binding_utils as B
    import robosuite.renderers.context.egl_context as X
    EGL = X.EGL

    def __del__(self):
        gl = self.__dict__.get("gl_ctx"); own = getattr(gl, "_context", None)
        if not own: return
        try:
            prev = EGL.eglGetCurrentContext(); other = bool(prev) and prev.address != own.address
            EGL.eglMakeCurrent(X.EGL_DISPLAY, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, own)
            try:
                con = self.__dict__.pop("con", None)
                if con is not None: con.free(); del con
            finally:
                EGL.eglMakeCurrent(X.EGL_DISPLAY, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, prev if other else EGL.EGL_NO_CONTEXT)
            EGL.eglDestroyContext(X.EGL_DISPLAY, own); gl._context = None
            STATS["ctx_freed"] += 1; STATS["ctx_freed_while_other_current"] += int(other)
        except Exception as e: print("RENDER_FREE_ERROR", repr(e)[:200], file=sys.stderr, flush=True)  # noqa: BLE001
    B.MjRenderContext.__del__ = __del__


def raw_read(ctx, w, h, depth, k=0):
    import mujoco
    rgb = np.empty((h, w, 3), np.uint8); rgb[:] = FILL[k]; dep = np.full((h, w), DFILL[k], np.float32) if depth else None
    mujoco.mjr_readPixels(rgb=rgb, depth=dep, viewport=mujoco.MjrRect(0, 0, w, h), con=ctx.con); return rgb, dep


def drain():
    """clear pending GL errors (PyOpenGL would raise on the next call); returns the codes. 0x501 is raised by MuJoCo while building / first using some scenes and the frames are fine."""
    from OpenGL import GL, error
    out = []
    for _ in range(16):
        try: e = int(GL.glGetError())
        except error.GLError as x: e = int(x.err)
        if not e: break
        out.append(e)
        if e not in SEEN: SEEN.add(e); print("GL_ERROR_PENDING", hex(e), flush=True)
    return out


def frame_fault(ctx, w, h, rgb, dep):
    """None or a short reason. Second read only when some pixel still has the fill colour."""
    from OpenGL import GL
    drain()
    if ctx.con.offFBO and not GL.glIsFramebuffer(ctx.con.offFBO): return "framebuffer_deleted"
    same = np.all(rgb == FILL[0], axis=-1)
    if same.any():
        r2, _ = raw_read(ctx, w, h, False, 1); n = int((same & np.all(r2 == FILL[1], axis=-1)).sum())
        if n: return "unwritten_pixels:%d" % n
    if dep is not None and not bool(np.all((dep >= 0) & (dep <= 1))): return "depth_out_of_range"
    return None


def install_check(max_rebuild=2):
    import robosuite.utils.binding_utils as B
    C = B.MjRenderContext; render0, read0 = C.render, C.read_pixels

    def render(self, width, height, camera_id=None, segmentation=False):
        self._last = (width, height, camera_id, segmentation); return render0(self, width, height, camera_id, segmentation)

    def read_pixels(self, width, height, depth=False, segmentation=False):
        if segmentation: return read0(self, width, height, depth, segmentation)
        STATS["reads"] += 1
        for n in range(max_rebuild + 1):
            self.gl_ctx.make_current(); rgb, dep = raw_read(self, width, height, depth); why = frame_fault(self, width, height, rgb, dep)
            if why is None: return (rgb, dep) if depth else rgb
            STATS["faults"] += 1; print("RENDER_BAD", {"try": n, "why": why, "read": STATS["reads"], "size": (width, height)}, flush=True)
            if n < max_rebuild:
                self.con.free(); del self.con; self._set_mujoco_context_and_buffers(); STATS["rebuilt"] += 1; render0(self, *self._last)
        raise RenderFault(why)
    C.render = render; C.read_pixels = read_pixels


def install(check=True):
    install_free_fix()
    if check: install_check()
