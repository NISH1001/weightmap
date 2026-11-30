"""Five-model chain: Qwen2.5-3B -> 1.5B -> 0.5B -> SmolLM2-360M -> SmolLM2-135M.

Extends the RECURSION part of scripts/atlas_recursion.py (1.5B -> 0.5B -> 360M -> 135M) one step up, on the
same texts, the same layer rule (relative depth 0.45) and the same ridge fit (lambda chosen on an inner text
split). Positions are the character boundaries shared by the Qwen and SmolLM2 tokenizers, so all five models
read the same text prefix at every row. Models are loaded one at a time.
For every pair two or more steps apart: the direct map vs the chain of one-step maps composed. No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/chain5.py
"""
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightmap import align, linalg
from weightmap.models import default_device, empty_cache, hidden_states

HERE = Path(__file__).parent
EXP1 = HERE.parent / "results" / "exp1"
OUT = HERE.parent / "results" / "chain5_results.json"
CHAIN = ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
         "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-135M"]
QWEN = set(CHAIN[:3])
GRID = (1e-4, 1e-3, 1e-2, 1e-1)
K, BS, CAP = 32, 4, 15000
DEV = default_device()
torch.manual_seed(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


texts = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json")
         for r in json.loads((EXP1 / f).read_text())]
texts = [t for t in texts if len(t.strip()) > 20]
tokQ = AutoTokenizer.from_pretrained(CHAIN[0])
tokM = AutoTokenizer.from_pretrained(CHAIN[3])
batches, groups = [], []
for i in range(0, len(texts), BS):
    chunk = texts[i:i + BS]
    encQ, offQ = align.tokenize(tokQ, chunk, 512)
    encM, offM = align.tokenize(tokM, chunk, 512)
    picks = []
    for j in range(len(chunk)):
        pairs = align.boundary_pairs(offQ[j], encQ["attention_mask"][j].bool(), offM[j], encM["attention_mask"][j].bool())
        if len(pairs) > K:
            g = torch.Generator().manual_seed(i + j)
            pairs = [pairs[t] for t in torch.randperm(len(pairs), generator=g)[:K].sort().values.tolist()]
        picks.append(pairs)
        groups.append(torch.full((len(pairs),), i + j, dtype=torch.long))
    batches.append((encQ, encM, picks))
groups = torch.cat(groups)


@torch.no_grad()
def collect(name):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
    layer = round(0.45 * (model.config.num_hidden_layers - 1))
    out = []
    for encQ, encM, picks in batches:
        enc, side = (encQ, 0) if name in QWEN else (encM, 1)
        hs = hidden_states(model, {k: v.to(DEV) for k, v in enc.items()})[layer]
        for j, pairs in enumerate(picks):
            out.append(hs[j, torch.tensor([p[side] for p in pairs], device=DEV)].float().cpu())
        del hs
        empty_cache(torch.device(DEV))
    del model
    gc.collect(); empty_cache(torch.device(DEV))
    log("collected", name, "layer", layer)
    return layer, torch.cat(out)


LAYER, X = {}, {}
for n in CHAIN:
    LAYER[n], X[n] = collect(n)
keep = torch.ones(len(groups), dtype=torch.bool)
for n in CHAIN:
    nm = X[n].norm(dim=1)
    keep &= nm < 5 * nm.median()
idx = keep.nonzero().squeeze(-1)
idx = idx[torch.randperm(len(idx))][:CAP]
X = {n: v[idx] for n, v in X.items()}
groups = groups[idx]
tr, te = linalg.split(len(idx), 0.2, 0, groups)
tr_in, va_in = (tr[t] for t in linalg.split(len(tr), 0.2, 1, groups[tr]))
log("tokens: train", len(tr), "test", len(te))


def r2(P, Y):
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def fit(Xa, Ya):
    """same ridge as atlas_recursion.py"""
    def solve(rows, lam):
        x, y = Xa[rows], Ya[rows]
        mx, my = x.mean(0), y.mean(0)
        xc, yc = x - mx, y - my
        G = (xc.T @ xc).double()
        W = torch.linalg.solve(G + lam * float(x.var(0).mean()) * len(x) * torch.eye(G.shape[0], dtype=torch.float64),
                               (xc.T @ yc).double()).float()
        return W, my - mx @ W
    lam = max(GRID, key=lambda l_: r2(Xa[va_in] @ solve(tr_in, l_)[0] + solve(tr_in, l_)[1], Ya[va_in]))
    return solve(tr, lam)


short = {n: n.split("/")[-1] for n in CHAIN}
res = {"layers": {short[n]: LAYER[n] for n in CHAIN}, "n_tokens": {"train": len(tr), "test": len(te)},
       "steps": {}, "pairs": {}}
steps = {}
for a, b in zip(CHAIN, CHAIN[1:]):
    steps[(a, b)] = W, c = fit(X[a], X[b])
    res["steps"][f"{short[a]} -> {short[b]}"] = round(r2(X[a][te] @ W + c, X[b][te]), 4)
log("steps", json.dumps(res["steps"]))
for i0 in range(len(CHAIN)):
    for j0 in range(i0 + 2, len(CHAIN)):
        a, b = CHAIN[i0], CHAIN[j0]
        Wd, cd = fit(X[a], X[b])
        direct = r2(X[a][te] @ Wd + cd, X[b][te])
        P = X[a][te]
        for u, v in zip(CHAIN[i0:j0], CHAIN[i0 + 1:j0 + 1]):
            W, c = steps[(u, v)]
            P = P @ W + c
        comp = r2(P, X[b][te])
        res["pairs"][f"{short[a]} -> {short[b]}"] = {"hops": j0 - i0, "direct": round(direct, 4),
                                                    "composed": round(comp, 4), "kept": round(comp / direct, 3)}
        log(f"{short[a]} -> {short[b]}", json.dumps(res["pairs"][f"{short[a]} -> {short[b]}"]))
OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT)
