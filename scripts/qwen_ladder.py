"""Qwen2.5 ladder: 0.5B, 1.5B, 3B (Instruct, one shared tokenizer). Does the map hold one size up, does the
part that L computes (beyond token identity) grow with L, and does 3B -> 1.5B -> 0.5B keep the direct map?

Pairs (L -> S): 1.5B->0.5B (the earlier pair, recomputed on the same rows), 3B->0.5B, 3B->1.5B.
Per pair and S layer (40% and 60% depth), as in scripts/rotation_vs_ridge.py:
  trained L, best layer (picked by ridge on an inner split) | L's embedding only | random-init L, best layer
  | S -> L reverse; each with ridge and rotation (Procrustes + scale).
Chain: 3B[l3] -> 1.5B[m] -> 0.5B[s], where m is 1.5B's best layer for s and l3 is 3B's best layer for m.
Both stages are fitted on the training texts only. Compared with the direct 3B -> 0.5B map.

Models are loaded one at a time (the tokenizer is shared, so token positions are identical across models).
L candidate layers are every second hidden state, to keep RAM low. No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/qwen_ladder.py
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
OUT = HERE.parent / "results" / "qwen_ladder_results.json"
NAMES = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
         "3B": "Qwen/Qwen2.5-3B-Instruct"}
PAIRS = [("1.5B", "0.5B"), ("3B", "0.5B"), ("3B", "1.5B")]
GRID = (1e-3, 1e-2, 1e-1, 1.0)
K, BS, MAXLEN, CAP = 32, 4, 512, 12000
DEV = default_device()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


texts = [r["out"] for f in ("gen_L_math_train.json", "gen_L_nq_train.json")
         for r in json.loads((EXP1 / f).read_text())]
texts = [t for t in texts if len(t.strip()) > 20]

tok = AutoTokenizer.from_pretrained(NAMES["0.5B"])
for n in NAMES.values():  # the chain test relies on identical tokenization
    assert AutoTokenizer.from_pretrained(n).get_vocab() == tok.get_vocab(), n

# token positions, fixed once for all models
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
s_targets = {k: sorted({round(0.4 * (n_layers[k] - 1)), round(0.6 * (n_layers[k] - 1))}) for k in ("0.5B", "1.5B")}


@torch.no_grad()
def collect(key, random_init=False):
    """hidden_states[idx] at the fixed positions, for L candidates (even idx < n) and S targets (a+1)."""
    name = NAMES[key]
    if random_init:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    model = model.to(DEV).eval()
    n = n_layers[key]
    idx = set(range(0, n, 2))
    if not random_init:
        idx |= {a + 1 for a in s_targets.get(key, [])} | {n // 2}
    store = {i: [] for i in sorted(idx)}
    t0 = time.time()
    for enc, pos in batches:
        hs = base_model(model)(**{k: v.to(DEV) for k, v in enc.items()}, output_hidden_states=True).hidden_states
        for j, p in enumerate(pos):
            for i in store:
                store[i].append(hs[i][j, p.to(DEV)].half().cpu())
        del hs
        empty_cache(torch.device(DEV))
    del model
    gc.collect(); empty_cache(torch.device(DEV))
    log(f"collected {key}{' (random)' if random_init else ''}: {len(store)} states [{time.time() - t0:.0f}s]")
    return {i: torch.cat(v) for i, v in store.items()}


H = {k: collect(k) for k in NAMES}
R = {k: collect(k, random_init=True) for k in ("1.5B", "3B")}

# outlier filter on every trained model's middle state, then cap
keep = torch.ones(len(groups), dtype=torch.bool)
for k in NAMES:
    nm = H[k][n_layers[k] // 2].float().norm(dim=1)
    keep &= nm < 5 * nm.median()
keep = keep.nonzero().squeeze(-1)
keep = keep[torch.randperm(len(keep), generator=torch.Generator().manual_seed(0))][:CAP]
for D in (*H.values(), *R.values()):
    for i in D:
        D[i] = D[i][keep]
groups = groups[keep]
tr, te = linalg.split(len(groups), 0.2, 0, groups)
tr_in, va_in = (tr[t] for t in linalg.split(len(tr), 0.2, 1, groups[tr]))
sp = (tr_in, va_in, tr, te)


def procrustes(X, Y):
    X, Y = X.double(), Y.double()
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, Sv, Vt = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Rm = U @ Vt
    s = float(Sv.sum() / ((Xc @ Rm) ** 2).sum())
    return lambda Z: my + s * ((Z.double() - mx) @ Rm)


def r2_of(pred, Y):
    Y = Y.double()
    return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def best_lam(X, Y):
    return max(GRID, key=lambda l_: linalg.heldout_r2(X, Y, l_, tr_in, va_in))


def both(X, Y):
    X, Y = X.float(), Y.float()
    return {"ridge": round(linalg.heldout_r2(X, Y, best_lam(X, Y), tr, te), 4),
            "rotation": round(r2_of(procrustes(X[tr], Y[tr])(X[te]), Y[te]), 4)}


def pick(D, Y, n):
    """best L candidate index (even, < n) for target Y, by inner-split ridge R²"""
    Y = Y.float()
    cands = [i for i in D if i % 2 == 0 and i < n]
    return max(cands, key=lambda i: max(linalg.heldout_r2(D[i].float(), Y, l_, tr_in, va_in) for l_ in GRID))


res = {"setup": {"models": NAMES, "k": K, "cap_tokens": CAP, "n_tokens": len(groups), "grid": GRID,
                 "s_layers": s_targets}, "pairs": [], "chain": []}
best = {}
for Lk, Sk in PAIRS:
    entry = {"large": Lk, "small": Sk, "layers": []}
    for s in s_targets[Sk]:
        Y = H[Sk][s + 1]
        lt, lr = pick(H[Lk], Y, n_layers[Lk]), pick(R[Lk], Y, n_layers[Lk])
        best[(Lk, Sk, s)] = lt
        row = {"small_layer": s, "trained_layer": lt, "random_layer": lr,
               "trained_best": both(H[Lk][lt], Y), "L_embedding": both(H[Lk][0], Y),
               "random_best": both(R[Lk][lr], Y), "S_to_L_trained": both(Y, H[Lk][lt])}
        for m in ("ridge", "rotation"):
            row[f"shared_part_{m}"] = round(row["trained_best"][m] - row["L_embedding"][m], 4)
        entry["layers"].append(row)
        log(f"{Lk}->{Sk}", json.dumps(row))
    res["pairs"].append(entry)
    OUT.write_text(json.dumps(res, indent=1))

for s in s_targets["0.5B"]:
    Y = H["0.5B"][s + 1].float()
    m = best[("1.5B", "0.5B", s)]
    M = H["1.5B"][m].float()
    l3 = pick(H["3B"], M, n_layers["3B"])
    X3 = H["3B"][l3].float()
    W1 = linalg.fit_ridge(X3[tr], M[tr], best_lam(X3, M))
    W2 = linalg.fit_ridge(M[tr], Y[tr], best_lam(M, Y))
    chained = r2_of(W2(W1(X3[te].double()).float().double()), Y[te])
    direct_best = both(H["3B"][best[("3B", "0.5B", s)]], Y)["ridge"]
    direct_same = both(X3, Y)["ridge"]
    row = {"small_layer": s, "mid_layer_1.5B": m, "src_layer_3B": l3,
           "stage1_3B_to_1.5B": round(linalg.heldout_r2(X3, M, best_lam(X3, M), tr, te), 4),
           "stage2_1.5B_to_0.5B": round(linalg.heldout_r2(M, Y, best_lam(M, Y), tr, te), 4),
           "chained": round(chained, 4), "direct_same_src": direct_same, "direct_best": direct_best,
           "kept_vs_direct_best": round(chained / direct_best, 3)}
    res["chain"].append(row)
    log("chain", json.dumps(row))
OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT)
