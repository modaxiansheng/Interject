from pathlib import Path
import sys,os
def boot():
    os.environ.pop('MUJOCO_EGL_DEVICE_ID',None)
    if os.environ['RPENT_ROOT'] not in sys.path:sys.path.append(os.environ['RPENT_ROOT'])
    from rpent.utils.egl import configure_egl_device
    configure_egl_device(0)
    assert 'MUJOCO_EGL_DEVICE_ID' in os.environ
    import libero.libero.envs,robosuite,bddl,gym,numpy as np
    assert Path(os.environ['SIM_SOURCE']) in Path(libero.libero.envs.__file__).parents,libero.libero.envs.__file__
    assert Path(os.environ['AS'])/'usable' in Path(robosuite.__file__).parents
    assert Path(os.environ['AS'])/'compat' in Path(bddl.__file__).parents
    assert Path(os.environ['AS'])/'compat' in Path(gym.__file__).parents
    print('EGL pinned',os.environ['MUJOCO_EGL_DEVICE_ID'],'versions',robosuite.__version__,gym.__version__,np.__version__,flush=True)
