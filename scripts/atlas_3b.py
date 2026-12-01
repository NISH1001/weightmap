"""Model atlas with Qwen2.5-3B as the large model: the ATLAS part of scripts/atlas_recursion.py, same texts and
settings, with Qwen2.5-1.5B added as a sixth "small" model. No training: forward passes and closed-form ridge.

Original docstring of atlas_recursion.py:
Model atlas + recursion. No training anywhere: forward passes and closed-form ridge only.

ATLAS (H1, convergence): map each small model onto Qwen2.5-1.5B (L) with WeightMap and relate map
    quality to the small model's capability (bits-per-byte on the same texts, tokenizer-agnostic).
RECURSION (H5, composition): chain Qwen-1.5B -> Qwen-0.5B -> SmolLM2-360M -> SmolLM2-135M at matched
    relative depth. Does composing the step maps predict the end model as well as a direct map?

Run:  caffeinate -i env HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/atlas_3b.py
"""
import gc
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightmap import WeightMap, align, linalg
from weightmap.models import default_device, empty_cache, hidden_states

HERE = Path(__file__).parent
EXP1 = HERE.parent / "results" / "exp1"
OUT = HERE.parent / "results" / "atlas_3b_results.json"
LARGE = "Qwen/Qwen2.5-3B-Instruct"
SMALL = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-135M",
         "google/gemma-3-270m", "EleutherAI/pythia-160m"]
GRID = (1e-4, 1e-3, 1e-2, 1e-1)
DEV = default_device()
torch.manual_seed(0)
res = {"atlas": [], "recursion": {}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
    return model, tok


texts = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json")
         for r in json.loads((EXP1 / f).read_text())]
texts = [t for t in texts if len(t.strip()) > 20]
log(len(texts), "texts")


@torch.no_grad()
def bits_per_byte(model, tok, texts, bs=2, max_length=512):
    """Capability proxy: total next-token NLL in bits / total UTF-8 bytes covered (tokenizer-agnostic)."""
    nll, nbytes = 0.0, 0
    for i in range(0, len(texts), bs):
        enc, offs = align.tokenize(tok, texts[i:i + bs], max_length)
        enc = {k: v.to(DEV) for k, v in enc.items()}
        logits = model(**enc).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tgt = enc["input_ids"][:, 1:]
        m = enc["attention_mask"][:, 1:].bool() & enc["attention_mask"][:, :-1].bool()
        nll -= float(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[m].sum())
        for j, t in enumerate(texts[i:i + bs]):
            real = enc["attention_mask"][j].bool().cpu()
            o = offs[j][real]
            covered = t[int(o[1:, 0].min()):int(o[:, 1].max())] if len(o) > 1 else ""
            nbytes += len(covered.encode("utf-8"))
        del logits, lp
        empty_cache(torch.device(DEV))
    return nll / math.log(2) / max(nbytes, 1)


# ============================================================ ATLAS
L, tokL = load(LARGE)
bpb_L = bits_per_byte(L, tokL, texts[:200])
log("L bits/byte", round(bpb_L, 4))
res["large"] = {"name": LARGE, "bits_per_byte": round(bpb_L, 4)}
for name in SMALL:
    t0 = time.time()
    S, tokS = load(name)
    bpb = bits_per_byte(S, tokS, texts[:200])
    wm = WeightMap(large=(L, tokL), small=(S, tokS))
    layers = sorted({round(0.4 * wm.n_small), round(0.6 * wm.n_small)})
    wm.fit(texts, layers=layers, positions_per_text=32, batch_size=4, max_length=512, cka_texts=80,
           max_tokens=12000)
    rows = wm.report()
    entry = {"small": name, "n_layers": wm.n_small + 1, "shared_vocab": wm.shared_vocab,
             "params_M": round(sum(p.numel() for p in S.parameters()) / 1e6, 1),
             "bits_per_byte": round(bpb, 4),
             "mean_r2_L_to_S": round(sum(r["r2_large_to_small"] for r in rows) / len(rows), 4),
             "mean_r2_S_to_L": round(sum(r["r2_small_to_large"] for r in rows) / len(rows), 4),
             "layers": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]}
    res["atlas"].append(entry)
    log(f"ATLAS {name} [{time.time() - t0:.0f}s]",
        {k: entry[k] for k in ("params_M", "bits_per_byte", "mean_r2_L_to_S", "mean_r2_S_to_L", "shared_vocab")})
    del wm, S
    gc.collect(); empty_cache(torch.device(DEV))
    OUT.write_text(json.dumps(res, indent=1))

log("wrote", OUT)
