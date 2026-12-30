"""Tokenizer and chat format (shared by training and inference), plus a minimal LoRA without peft.
Tokenizer: transformers.AutoTokenizer if the model folder has a chat template (thinking switched off, enable_thinking=False);
           otherwise tokenizers reads tokenizer.json and the same ChatML format is written by hand (with thinking off, the assistant turn of Qwen3 starts with an empty <think></think>).
Both paths give the same prompt string (the hand-written format is the output of the official Qwen3 template with enable_thinking=False).
"""
import json, os, re

IM_END = "<|im_end|>"


class Tok:
    def __init__(self, path):
        self.hf = None; self.path = path; self.source = None
        try:
            from transformers import AutoTokenizer
            t = AutoTokenizer.from_pretrained(path)
            if getattr(t, "chat_template", None): self.hf = t; self.source = "transformers.AutoTokenizer+chat_template"
        except Exception as e:  # noqa: BLE001
            self.err = repr(e)[:200]
        if self.hf is None:
            from tokenizers import Tokenizer
            self.raw = Tokenizer.from_file(os.path.join(path, "tokenizer.json")); self.source = "tokenizers(tokenizer.json)+manual ChatML"
        self.eos_id = self.token_id(IM_END)
        self.pad_id = self.token_id("<|endoftext|>") if self.token_id("<|endoftext|>") is not None else self.eos_id

    def token_id(self, s):
        if self.hf is not None:
            i = self.hf.convert_tokens_to_ids(s); return None if i is None or i == self.hf.unk_token_id else i
        return self.raw.token_to_id(s)

    def encode(self, s):
        if self.hf is not None: return self.hf(s, add_special_tokens=False)["input_ids"]
        return self.raw.encode(s, add_special_tokens=False).ids

    def decode(self, ids):
        if self.hf is not None: return self.hf.decode(ids, skip_special_tokens=False)
        return self.raw.decode(ids, skip_special_tokens=False)

    def render(self, messages):
        """Prompt string, up to the start of the assistant answer."""
        if self.hf is not None:
            try: return self.hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: return self.hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        s = "".join("<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"]) for m in messages)
        return s + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def response_ids(self, text):
        return self.encode(text) + [self.eos_id]


def encode_example(tok, messages, responses, max_len):
    """Returns (prompt_ids, [response_ids...], truncated). A prompt that is too long is cut on the left, so the state and the candidates at its end are kept."""
    p = tok.encode(tok.render(messages)); rs = [tok.response_ids(r) for r in responses]
    room = max_len - max(len(r) for r in rs); trunc = len(p) > room
    if trunc: p = p[len(p) - room:]
    return p, rs, trunc


# ================================================================ minimal LoRA (torch only)
# Qwen3.5: q/k/v/o_proj of the full-attention layers, in_proj_qkv / in_proj_z / out_proj of the linear-attention (Gated DeltaNet) layers, gate/up/down_proj of the MLP;
# in_proj_a / in_proj_b have only as many outputs as there are heads and get no LoRA. The vision tower, the MTP head and the embeddings are not touched.
DEFAULT_TARGETS = r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)$"
DEFAULT_EXCLUDE = r"(visual|vision|lm_head|embed|mtp)"


def _torch():
    import torch, torch.nn as nn
    return torch, nn


def make_lora_cls():
    torch, nn = _torch()

    class LoRALinear(nn.Module):
        def __init__(self, base, r, alpha, dropout):
            super().__init__()
            self.base = base; self.r = r; self.scale = alpha / r; self.enabled = True
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            dev, dt = base.weight.device, base.weight.dtype
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

        def forward(self, x):
            y = self.base(x)
            if not self.enabled: return y
            z = self.drop(x).to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()
            return y + (z * self.scale).to(y.dtype)

    return LoRALinear


def apply_lora(model, r=16, alpha=32, dropout=0.05, targets=DEFAULT_TARGETS, exclude=DEFAULT_EXCLUDE):
    """Replace the matching nn.Linear modules by LoRALinear and freeze all other parameters. Returns the names of the replaced modules."""
    torch, nn = _torch(); L = make_lora_cls(); names = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and re.search(targets, name) and not re.search(exclude, name):
            names.append(name)
    for p in model.parameters(): p.requires_grad_(False)
    for name in names:
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        setattr(parent, name.rsplit(".", 1)[-1], L(model.get_submodule(name), r, alpha, dropout))
    return names


def lora_modules(model):
    return [m for m in model.modules() if type(m).__name__ == "LoRALinear"]


class lora_off:
    """Context manager that switches all LoRA layers off: gives the reference model (original weights) for DPO without a second copy."""
    def __init__(self, model): self.ms = lora_modules(model)
    def __enter__(self):
        for m in self.ms: m.enabled = False
    def __exit__(self, *a):
        for m in self.ms: m.enabled = True


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def save_lora(model, out, cfg):
    torch, _ = _torch(); os.makedirs(out, exist_ok=True)
    torch.save(lora_state(model), os.path.join(out, "lora.pt")); json.dump(cfg, open(os.path.join(out, "lora_config.json"), "w"), indent=1)


def load_lora(model, d):
    torch, _ = _torch(); cfg = json.load(open(os.path.join(d, "lora_config.json")))
    names = apply_lora(model, cfg["r"], cfg["alpha"], 0.0, cfg["targets"], cfg["exclude"])
    sd = torch.load(os.path.join(d, "lora.pt"), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    miss = [k for k in missing if ".lora_" in k]
    if miss or unexpected: raise RuntimeError("LoRA weights do not match the model: missing %s unexpected %s" % (miss[:5], list(unexpected)[:5]))
    for m in lora_modules(model): m.to(next(m.base.parameters()).device)
    return names, cfg
