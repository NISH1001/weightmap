"""Is the L->S > S->L asymmetry containment, or just dimensionality (bigger source, smaller target)?

Same texts, positions, outlier filter, split and layer pairs as scripts/qwen_ladder.py (the trained-L best layers
found there). For each pair, both states are reduced to the same k dimensions (top-k PCs, fitted on training
rows of each model separately) and ridge maps are fitted both ways in that k-dim space. Held-out R² on the
k-dim targets. Equal widths remove the "more inputs, fewer outputs" advantage.
Baseline: an untrained (random-init) 3B of the same width, same layers. If trained L shows an asymmetry that
the random L does not, width alone is not the cause.
No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/asym_control.py
"""
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from weightmap import align, linalg
from weightmap.models import base_model, default_device, empty_cache

HERE = Path(__file__).parent
EXP1 = HERE.parent / "results" / "exp1"
OUT = HERE.parent / "results" / "asym_control_results.json"
NAMES = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
         "3B": "Qwen/Qwen2.5-3B-Instruct"}
# (L, S, S layer, L hidden-state index) from qwen_ladder_results.json
PAIRS = [("1.5B", "0.5B", 9, 10), ("1.5B", "0.5B", 14, 18), ("3B", "0.5B", 9, 16), ("3B", "0.5B", 14, 26),
         ("3B", "1.5B", 11, 16), ("3B", "1.5B", 16, 24)]
KS = [64, 256, 512, 896]
GRID = (1e-3, 1e-2, 1e-1, 1.0)
K, BS, MAXLEN, CAP = 32, 4, 512, 12000
DEV = default_device()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


texts = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json")
         for r in json.loads((EXP1 / f).read_text())]
texts = [t for t in texts if len(t.strip()) > 20]
tok = AutoTokenizer.from_pretrained(NAMES["0.5B"])
batches, groups = [], []
for i in range(0, len(texts), BS):
    chunk = texts[i:i + BS]
    enc, off = align.tokenize(tok, chunk, MAXLEN)
    pos = []
    for j in range(len(chunk)):
        m = enc["attention_mask"][j].bool()
        pairs = align.boundary_pairs(off[j], m, off[j], m)
        if len(pairs) > K:
            g = torch.Generator().manual_seed(i + j)
            pairs = [pairs[t] for t in torch.randperm(len(pairs), generator=g)[:K].sort().values.tolist()]
        pos.append(torch.tensor([p[0] for p in pairs]))
        groups.append(torch.full((len(pairs),), i + j))
    batches.append((enc, pos))
groups = torch.cat(groups)
n_layers = {k: AutoConfig.from_pretrained(v).num_hidden_layers for k, v in NAMES.items()}


def need(key):
    idx = {n_layers[key] // 2}
    for L, S, s, l in PAIRS:
        if key == L:
            idx.add(l)
        if key == S:
            idx.add(s + 1)
    return sorted(idx)


@torch.no_grad()
def collect(key, idx, random_init=False):
    name = NAMES[key]
    if random_init:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    model = model.to(DEV).eval()
    store = {i: [] for i in idx}
    for enc, pos in batches:
        hs = base_model(model)(**{k: v.to(DEV) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        for j, p in enumerate(pos):
            for i in store:
                store[i].append(hs[i][j, p.to(DEV)].half().cpu())
        del hs
        empty_cache(torch.device(DEV))
    del model
    gc.collect(); empty_cache(torch.device(DEV))
    log("collected", key, "(random)" if random_init else "")
    return {i: torch.cat(v) for i, v in store.items()}


H = {k: collect(k, need(k)) for k in NAMES}
R3 = collect("3B", [l for L, _, _, l in PAIRS if L == "3B"], random_init=True)
keep = torch.ones(len(groups), dtype=torch.bool)
for k in NAMES:
    nm = H[k][n_layers[k] // 2].float().norm(dim=1)
    keep &= nm < 5 * nm.median()
keep = keep.nonzero().squeeze(-1)
keep = keep[torch.randperm(len(keep), generator=torch.Generator().manual_seed(0))][:CAP]
for D in (*H.values(), R3):
    for i in D:
        D[i] = D[i][keep]
groups = groups[keep]
tr, te = linalg.split(len(groups), 0.2, 0, groups)
tr_in, va_in = (tr[t] for t in linalg.split(len(tr), 0.2, 1, groups[tr]))


def r2(X, Y):
    X, Y = X.float(), Y.float()
    lam = max(GRID, key=lambda l_: linalg.heldout_r2(X, Y, l_, tr_in, va_in))
    return round(linalg.heldout_r2(X, Y, lam, tr, te), 4)


def pca(X, k):
    """top-k PC scores, basis fitted on training rows"""
    X = X.double()
    mu = X[tr].mean(0)
    V = torch.linalg.svd(X[tr] - mu, full_matrices=False)[2][:k].T
    return ((X - mu) @ V).float()


res = {"setup": {"models": NAMES, "pairs": PAIRS, "ks": KS, "n_tokens": len(groups)}, "rows": []}
for L, S, s, l in PAIRS:
    XL, XS = H[L][l], H[S][s + 1]
    row = {"L": L, "S": S, "s_layer": s, "l_index": l,
           "full": {"L_to_S": r2(XL, XS), "S_to_L": r2(XS, XL)}, "matched": {}}
    if L == "3B":
        XR = R3[l]
        row["random_L_full"] = {"L_to_S": r2(XR, XS), "S_to_L": r2(XS, XR)}
        row["random_L_matched"] = {}
    for k in [k for k in KS if k <= min(XL.shape[1], XS.shape[1])]:
        pL, pS = pca(XL, k), pca(XS, k)
        a, b = r2(pL, pS), r2(pS, pL)
        row["matched"][k] = {"L_to_S": a, "S_to_L": b, "gap": round(a - b, 4)}
        if L == "3B":
            pR = pca(XR, k)
            a, b = r2(pR, pS), r2(pS, pR)
            row["random_L_matched"][k] = {"L_to_S": a, "S_to_L": b, "gap": round(a - b, 4)}
    res["rows"].append(row)
    log(json.dumps(row))
    OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT)
