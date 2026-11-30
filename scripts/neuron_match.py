"""Do individual neurons line up between models, or is the shared information spread across many neurons?

At aligned tokens (shared character boundaries) of the exp1 texts, for each unit j of L (MLP neuron = down_proj
input, or residual dimension) at about 60% depth:
  single  = held-out |corr| with its best single S unit (best chosen on training texts, scored on held-out texts)
  mutual  = whether that S unit's best L unit is j again (a one-to-one match)
  dense   = held-out R^2 of j from all S units together (closed-form ridge, lambda on an inner split)
One-to-one neurons: single^2 close to dense, many mutual pairs. Spread-out information: dense >> single^2.
Pairs: Qwen2.5-1.5B-Instruct vs Qwen2.5-0.5B-Instruct (same family and tokenizer), vs SmolLM2-135M (other
family), vs random-init Qwen2.5-0.5B (floor: token identity only). No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/neuron_match.py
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
OUT = HERE.parent / "results" / "neuron_match_results.json"
L_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SMALL = {"qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "smol135m": "HuggingFaceTB/SmolLM2-135M",
         "qwen0.5b_random": "Qwen/Qwen2.5-0.5B-Instruct"}
DEPTH, K, BS, CAP, GRID = 0.6, 16, 4, 12000, (1e-3, 1e-2, 1e-1, 1.0)
DEV = default_device()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


texts = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json")
         for r in json.loads((EXP1 / f).read_text())]
texts = [t for t in texts if len(t.strip()) > 20]
tokQ = AutoTokenizer.from_pretrained(L_NAME)
tokM = AutoTokenizer.from_pretrained(SMALL["smol135m"])
# positions shared by both tokenizers, so every model is read at the same rows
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
        groups.append(torch.full((len(pairs),), i + j))
    batches.append((encQ, encM, picks))
groups = torch.cat(groups)


@torch.no_grad()
def collect(name, random_init=False):
    cfg = AutoConfig.from_pretrained(name)
    if random_init:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    model = model.to(DEV).eval()
    layer = round(DEPTH * (cfg.num_hidden_layers - 1))
    side = 1 if "SmolLM" in name else 0
    cap = {}
    hd = base_model(model).layers[layer].mlp.down_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("a", a[0]))
    mlp, res = [], []
    for encQ, encM, picks in batches:
        enc = encM if side else encQ
        hs = base_model(model)(**{k: v.to(DEV) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        for j, pairs in enumerate(picks):
            p = torch.tensor([q[side] for q in pairs], device=DEV)
            mlp.append(cap["a"][j, p].half().cpu())
            res.append(hs[layer + 1][j, p].half().cpu())
        del hs
        empty_cache(torch.device(DEV))
    hd.remove()
    del model
    gc.collect(); empty_cache(torch.device(DEV))
    log("collected", name, "(random)" if random_init else "", "layer", layer)
    return {"mlp": torch.cat(mlp), "residual": torch.cat(res), "layer": layer}


A = {"L": collect(L_NAME)}
for k, n in SMALL.items():
    A[k] = collect(n, random_init=k.endswith("random"))
keep = torch.ones(len(groups), dtype=torch.bool)
for k in A:
    nm = A[k]["residual"].float().norm(dim=1)
    keep &= nm < 5 * nm.median()
idx = keep.nonzero().squeeze(-1)
idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))][:CAP]
g = groups[idx]
tr, te = linalg.split(len(idx), 0.2, 0, g)
tr_in, va_in = (tr[t] for t in linalg.split(len(tr), 0.2, 1, g[tr]))
log("rows", len(idx), "train", len(tr), "test", len(te))


def zs(X, rows):
    mu, sd = X[rows].mean(0), X[rows].std(0)
    return (X - mu) / (sd + 1e-6), sd > 1e-4


def analyse(XL, XS):
    XL, XS = XL[idx].float(), XS[idx].float()
    ZL_tr, okL = zs(XL, tr)
    ZS_tr, okS = zs(XS, tr)
    ZL_tr, ZS_tr = ZL_tr[:, okL], ZS_tr[:, okS]
    C = ZL_tr[tr].T @ ZS_tr[tr] / len(tr)                 # [nL, nS] train correlations
    best_s = C.abs().argmax(1)                             # best S unit per L unit
    best_l = C.abs().argmax(0)                             # best L unit per S unit
    mutual = best_l[best_s] == torch.arange(len(best_s))
    ZL_te, _ = zs(XL, te)
    ZS_te, _ = zs(XS, te)
    ZL_te, ZS_te = ZL_te[:, okL], ZS_te[:, okS]
    single = (ZL_te[te] * ZS_te[te][:, best_s]).mean(0).abs()   # held-out corr of the chosen pair
    # dense: ridge from all S units to a random subset of 512 L units (all units would be slow for MLP widths)
    sub = torch.randperm(len(best_s), generator=torch.Generator().manual_seed(0))[:512]
    Y = XL[:, okL][:, sub]
    lam = max(GRID, key=lambda l_: linalg.heldout_r2(XS[:, okS], Y, l_, tr_in, va_in))
    f = linalg.fit_ridge(XS[:, okS][tr], Y[tr], lam)
    P, Yt = f(XS[:, okS][te]).float(), Y[te]
    dense = 1 - ((Yt - P) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)
    s2 = single[sub] ** 2

    def q(x):
        return {"median": round(float(x.median()), 4), "p90": round(float(x.quantile(0.9)), 4)}
    return {"n_L_units": int(okL.sum()), "n_S_units": int(okS.sum()),
            "single_best_abs_corr": q(single), "share_single_gt_0.5": round(float((single > 0.5).float().mean()), 4),
            "share_single_gt_0.7": round(float((single > 0.7).float().mean()), 4),
            "share_mutual_best": round(float(mutual.float().mean()), 4),
            "share_mutual_and_gt_0.5": round(float((mutual & (single > 0.5)).float().mean()), 4),
            "subset512_single_r2": q(s2), "subset512_dense_r2": q(dense),
            "subset512_dense_over_single_r2_median": round(float(dense.median() / max(float(s2.median()), 1e-6)), 2)}


res = {"setup": {"L": L_NAME, "small": SMALL, "depth": DEPTH, "layers": {k: v["layer"] for k, v in A.items()},
                 "n_rows": len(idx)}, "results": {}}
for k in SMALL:
    for unit in ("mlp", "residual"):
        r = analyse(A["L"][unit], A[k][unit])
        res["results"][f"{k}|{unit}"] = r
        log(k, unit, json.dumps(r))
        OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT)
