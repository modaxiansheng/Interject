"""One forward chunk size (menu lines per forward pass) for BOTH offline scoring (vis_sup_rtv.py score) and serving (serve_vpg_cl.py).
If they differ (once offline 4, serving 2), bf16 results depend on the batch size, so a tau calibrated offline does not apply exactly online.
4 = the value of the older offline scorer. There is no environment override on purpose."""
FWD = 4
