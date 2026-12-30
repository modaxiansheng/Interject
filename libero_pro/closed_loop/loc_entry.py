"""Camera localiser server for a GPU shared with other processes: pregrasp/vserve.py (imported), plus (1) VPG_RESERVE_MIB of GPU memory taken at start and kept,
(2) a request that runs out of memory is repeated here before an error is returned.  Greedy decoding: a repeat gives the same answer.
usage: CUDA_VISIBLE_DEVICES=<one GPU> VPG_MODEL=<Qwen3.5-4B> python loc_entry.py <port>"""
import gc, os, socketserver, sys, time
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(P, "pregrasp"))
import torch  # noqa: E402
import vserve as V  # noqa: E402
NEED = int(os.environ.get("VPG_RESERVE_MIB", "0")); _locate = V.locate


def reserve():
    n = NEED * 2 ** 20 - torch.cuda.memory_reserved()
    if NEED and n > 0: t = torch.empty(n, dtype=torch.uint8, device="cuda:0"); del t


def locate(q):
    for k in range(4):
        try: return _locate(q)
        except torch.cuda.OutOfMemoryError as e:
            if k == 3: raise
            print("LOC_OOM_RETRY %d %s" % (k + 1, str(e)[:160]), flush=True)
        gc.collect(); torch.cuda.empty_cache(); reserve(); time.sleep(5)


if __name__ == "__main__":
    V.locate = locate; reserve(); port = int(sys.argv[1]); socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), V.H) as srv:
        print("vpg server ready port %d reserved_mib %d" % (port, torch.cuda.memory_reserved() // 2 ** 20), flush=True); srv.serve_forever()
