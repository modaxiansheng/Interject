"""Fingerprint the portable launch and confirm the frozen policy and schedule."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
RT = HERE.parent
WEIGHT_SHA = "12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752"


def manifest():
    paths = [p for directory in ("closed_loop", "collect", "controls", "pairs",
                                  "query_timing", "render_guard", "policy_adapter")
             for p in (RT / directory).rglob("*.py")]
    paths += [HERE / "run.sh", RT / "setup/resources.tsv", RT / "env.sh",
              RT / "collect/run_common.sh", RT / "split.json"]
    h = hashlib.sha256()
    for f in sorted(paths):
        h.update(f.relative_to(RT).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def templates(cn, rn):
    code = lambda files: {f: cn.fsha(str(RT / f))[:16] for f in files}
    if cn.policy_sha() != WEIGHT_SHA:
        raise ValueError("Unexpected LingBot-VLA checkpoint in resources.tsv")
    name = cn.E["RT_POLICY_NAME"]
    if name != "lingbot-vla-4b-posttrain-robotwin":
        raise ValueError(f"Unexpected policy {name!r}")
    plain = dict(arm="none", policy_ckpt=name, policy_sha256=WEIGHT_SHA,
                 code=code(cn.PLAIN_CODE))
    rule_code = code(tuple("controls/" + k for k in rn.RULE_CODE))
    tag, params = rn.R.parse("stall_retry:detector")
    server = dict(gate=cn.GV.VERSION, max_q=cn.GV.MAX_Q, max_i=cn.GV.MAX_I,
                  fwd_chunk=cn.FWD, score_mode="rule:" + tag, adapter=None,
                  sha={Path(k).name: v for k, v in rule_code.items()})
    active = dict(plain, arm="sup", sup_tag=tag, rule_tag=tag, rule=params,
                  code={**code(cn.SUP_CODE), **rule_code}, server=server,
                  menu="continue, retry (no language model)", base_model=None,
                  proposer_server=None)
    return plain, active
