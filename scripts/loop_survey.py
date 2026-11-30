"""Which small models loop? Candidate recipients for porting the loop fix (lp_port.py) beyond SmolLM2-135M.

Same prompts, test slice, greedy decoding, 256-token budget and repetition detector as loop_diagnostic.py
(200 held-out GSM8K test problems). Reports loop rate and accuracy per model. Forward passes only.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/loop_survey.py
"""
import gc
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightmap.models import default_device, empty_cache

HERE = Path(__file__).parent
OUT = HERE.parent / "results" / "loop_survey_results.json"
MODELS = ["HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M",
          "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct",
          "Qwen/Qwen2.5-3B-Instruct"]
MAX_NEW, W, N_TUNE, N_TEST, BS = 256, 16, 60, 200, 25
DEV = default_device()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prompt(q):
    return f"Question: {q}\nAnswer: Let's think step by step."


def gold(a):
    return a.split("####")[-1].strip().replace(",", "")


def answer(t):
    t = t.split("\nQuestion:")[0]
    m = re.findall(r"-?\d[\d,]*\.?\d*", t)
    return m[-1].replace(",", "").rstrip(".") if m else ""


def loop_start(ids):
    seen, rep = set(), []
    for t in range(len(ids)):
        if t + 1 < W:
            rep.append(False); continue
        w = tuple(ids[t + 1 - W:t + 1]); rep.append(w in seen); seen.add(w)
    n, suf, start = len(rep), 0, None
    for t in range(n - 1, -1, -1):
        suf += rep[t]
        if n - t >= 64 and suf / (n - t) >= 0.8:
            start = t
    return start


test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(N_TUNE, N_TUNE + N_TEST))
res = {}
for name in MODELS:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
    outs = []
    with torch.no_grad():
        for i in range(0, N_TEST, BS):
            ps = [prompt(r["question"]) for r in test.select(range(i, min(i + BS, N_TEST)))]
            enc = tok(ps, return_tensors="pt", padding=True).to(DEV)
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            del g
            empty_cache(torch.device(DEV))
    loops = [loop_start(tok(o, add_special_tokens=False).input_ids) is not None for o in outs]
    acc = [answer(o) == gold(r["answer"]) for o, r in zip(outs, test)]
    res[name] = {"loop_rate": round(sum(loops) / N_TEST, 4), "accuracy": round(sum(acc) / N_TEST, 4),
                 "n_layers": model.config.num_hidden_layers, "example_loop": next((o[-300:] for o, l in zip(outs, loops) if l), None)}
    log(name, {k: v for k, v in res[name].items() if k != "example_loop"}, f"[{time.time() - t0:.0f}s]")
    OUT.write_text(json.dumps(res, indent=1))
    del model
    gc.collect(); empty_cache(torch.device(DEV))
log("wrote", OUT)
