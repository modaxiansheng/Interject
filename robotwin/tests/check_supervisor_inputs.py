"""Compare the online RoboTwin supervisor's inputs with the offline trainer's.

Run once per modality and prepared fold, as described in ../training/README.md.
This uses the real Qwen processor on CPU. A recorder replaces the scoring network.
No model forward pass, adapter training or simulator is involved.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def require(ok, label, key):
    if not ok:
        raise ValueError(f"{label} mismatch at {key!r}")


def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def checkpoints(data):
    sources = json.loads((data / "stats.json").read_text())["crossfit"]["sources"]
    result = {}
    for source in sources:
        for row in rows(source):
            if "error" in row or not row.get("branched"):
                continue
            for ck in row["checkpoints"]:
                key = (row["id"], ck["step"])
                if key in result:
                    raise ValueError(f"Duplicate checkpoint {key!r}")
                result[key] = (row["instruction"], ck)
    return result


def request(row, key, saved, common):
    instruction, ck = saved[key]
    menu = [json.loads(line) for line in row["messages"][1]["content"].split("\n")[5:-1]]
    candidates = {
        action: [a.get("instruction") or a.get("object") for a in menu if a["action"] == action]
        for action in ("rephrase", "subgoal", "pregrasp")
    }
    for action in ("rephrase", "subgoal"):
        require(candidates[action] == ck["cands"][action], action, key)
    require(candidates["pregrasp"] in ([], ck["cands"]["vpregrasp"]), "pregrasp", key)
    return {
        "mode": "score",
        "instruction": instruction,
        "obs": common.check_supervisor_obs(common.supervisor_view(ck["obs"])),
        "cands": candidates,
        "pregrasp_source": "camera",
        "imgs": [[view, path] for view, path in sorted(ck["imgs"].items())],
    }


def recording_server(module, encoder, trainer, torch, mode, capture):
    # Use the same client entry point, whitelist, menu construction and camera order.
    server = object.__new__(module.Sup)
    server.torch = torch
    server.TS = trainer
    server.dev = torch.device("cpu")
    server.tau = 0.0
    server.log = ""
    server.adapter = "recorder"
    server.score_mode = "reward"
    server.n = 0
    encoder.imgs = lambda x: [] if mode != "image" else [tuple(i) for i in x["meta"]["imgs"]]
    server.enc = encoder

    def record(messages, texts, images):
        prompt, tensors = encoder.prompt({
            "messages": messages,
            "meta": {"id": "serve", "ck": 0, "imgs": [list(i) for i in images]},
        })
        capture.update(texts=texts, prompt=prompt, extra=tensors, resp=[encoder.resp(t) for t in texts])
        return [0.0] * len(texts), len(prompt)

    server.score = record
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=["f0", "f1", "f2", "f3"])
    parser.add_argument("--mode", choices=["image", "text"], default=os.environ.get("VIS_MODE", "image"))
    args = parser.parse_args()
    mode = args.mode
    os.environ.update(VIS_MODE=mode, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    import rules

    data = Path(rules.OUT) / "pairs" / args.fold
    model = Path(os.environ.get("SUP_MODEL") or Path(rules.C) / "checkpoints" / "Qwen3.5-4B")
    if not (data / "stats.json").is_file():
        parser.error("Missing fold. Run bash robotwin/training/run.sh prepare first.")
    if not model.is_dir():
        parser.error("Set SUP_MODEL to the local directory with the Qwen3.5-4B processor.")
    os.environ["RTT_DATA"] = str(data)
    import vis_rt
    import torch
    import serve_vpg_cl as serve

    visual = vis_rt.V
    require(serve.V is visual and serve.V.MODE == mode, "visual mode", args.fold)
    sys.path.insert(0, vis_rt.VEND)
    import train_sup

    offline = visual.Enc(str(model), "rtv")
    make_example = visual.patch(train_sup, offline, stable_scoring=False)
    capture = {}
    online = recording_server(serve, visual.Enc(str(model), "rtv"), train_sup, torch, mode, capture)
    saved = checkpoints(data)
    validation = list(rows(data / "states_val.jsonl"))
    training = list(rows(data / "pairs_train.jsonl"))
    if not validation or not training:
        raise ValueError("Empty validation or training table")
    n = pregrasp = longest = 0
    for row in validation + training:
        if n % 250 == 0:
            print("PROCESSOR_CHECK", mode, args.fold, n, "of", len(validation) + len(training), flush=True)
        key = visual.row_key(row)
        query = request(row, key, saved, rules.RC)
        capture.clear()
        online.decide(json.loads(json.dumps(query)))
        is_validation = n < len(validation)
        require(("actions" in row) == is_validation, "row type", key)
        texts = [a["text"] for a in row["actions"]] if is_validation else [row["chosen"], row["rejected"]]
        example = make_example(row, texts)
        prompt, extra = offline.prompt(row)
        require(prompt == example["prompt"] == capture["prompt"], "prompt tokens", key)
        require(extra.keys() == capture["extra"].keys(), "tensor keys", key)
        require(mode != "image" or "pixel_values" in extra, "pixel input", key)
        for field, tensor in extra.items():
            require(torch.equal(tensor, capture["extra"][field]), field, key)
        if is_validation:
            require(texts == capture["texts"] and example["resps"] == capture["resp"], "menu order", key)
        else:
            require(set(texts) <= set(capture["texts"]), "preference pair", key)
        n += 1
        pregrasp += bool(query["cands"]["pregrasp"])
        longest = max(longest, len(prompt) + max(map(len, example["resps"])))
    if longest > 2048:
        raise ValueError(f"Sequence length {longest} exceeds the training limit")
    print(f"PROMPT_EQUAL_OK mode {mode}: {n} rows ({len(validation)} scoring states, "
          f"{len(training)} training pairs), {pregrasp} with a pregrasp line, "
          f"longest sequence {longest} tokens")


if __name__ == "__main__":
    main()
