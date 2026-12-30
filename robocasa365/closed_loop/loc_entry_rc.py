"""collect/vserve_rc.py unchanged, but with a listen backlog of 128: that file sets request_queue_size after listen() was called, so its real backlog is 5 and a busy localiser looks dead to a port check. usage: VPG_MODEL=<dir> python loc_entry_rc.py <port>"""
import os, runpy, socketserver, sys
socketserver.TCPServer.request_queue_size = 128
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../collect/vserve_rc.py"); sys.argv[0] = F; runpy.run_path(F, run_name="__main__")
